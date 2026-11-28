from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, List, Tuple

from rdkit import Chem

from retrosynthesis.branch import (
    branch_root_smiles,
    branch_tree_signature,
    extract_branch,
)
from retrosynthesis.branch_library import (
    make_branch_uid,
)
from retrosynthesis.route import (
    SynthesisRoute,
)
from retrosynthesis.route_extension import (
    extend_route_with_branch,
)
from retrosynthesis.route_removal import (
    remove_at_node,
)
from retrosynthesis.route_replacement import (
    replace_subtree_with_branch,
)

from .atom_identity import (
    TRAJ_ATOM_ID,
    reapply_known_trajectory_identity,
    root_route_ink_to_traj_atom_id,
    validate_trajectory_state,
)
from .types import (
    TrajectoryOperation,
    TrajectoryState,
    TrajectoryTransition,
)


@dataclass(frozen=True)
class ChemicalInverseCandidate:
    """
    One executable chemistry-level inverse candidate.

    Supported chemistry-level inverses:
        forward ATTACH -> inverse DETACH
        forward SWAP   -> inverse SWAP
        forward DETACH -> inverse ATTACH

    The returned route/state is produced by the actual route operation, not by
    restoring a saved parent snapshot.
    """

    state: TrajectoryState

    inverse_operation: TrajectoryOperation

    target_node_id: str

    metadata: Dict[str, object]


def _canonical_root_smiles(
    state: TrajectoryState,
) -> str:

    return Chem.MolToSmiles(
        state
        .route
        .get_root_mol(),
        canonical=True,
        isomericSmiles=True,
    )


def _trajectory_mapped_root_smiles(
    state: TrajectoryState,
) -> str:
    """
    Canonical root identity with atom-map numbers set from TRAJ_ATOM_ID.

    ROUTE_INK is route-local and can legitimately change after inverse grafting.
    TRAJ_ATOM_ID is the cross-edit identity that must be recovered.
    """

    mol = Chem.Mol(
        state
        .route
        .get_root_mol()
    )

    for atom in mol.GetAtoms():

        if not atom.HasProp(
            TRAJ_ATOM_ID
        ):
            raise ValueError(
                "Root atom is missing TRAJ_ATOM_ID while building "
                "trajectory identity signature: "
                f"atom_idx={atom.GetIdx()}."
            )

        atom.SetAtomMapNum(
            int(
                atom.GetProp(
                    TRAJ_ATOM_ID
                )
            )
        )

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )


def _route_semantic_signature(
    state: TrajectoryState,
) -> Tuple[
    str,
    str,
]:
    """
    Chemistry/tree semantic signature independent of route node numbering.
    """

    return (
        _canonical_root_smiles(
            state
        ),
        branch_tree_signature(
            state.route
        ),
    )


# ---------------------------------------------------------------------------
# Comparison-only signatures.  Do not alter reaction products, stored routes,
# existing strict signatures, or trajectory atom identities.
# ---------------------------------------------------------------------------
def _match_mol_smiles_ignore_stereo(
    source_mol,
    *,
    map_trajectory_atoms: bool = False,
) -> str:
    # A route tree contains MolNode wrappers, not RDKit ROMol objects.
    # Their GetAtoms() delegates to the underlying RDKit molecule. Obtain
    # the *owning* RDKit molecule from one atom to retain per-atom lineage
    # properties such as TRAJ_ATOM_ID; do not reconstruct from SMILES.
    if isinstance(source_mol, Chem.Mol):
        rdkit_mol = source_mol
    else:
        atoms = list(source_mol.GetAtoms())
        if not atoms:
            raise ValueError("Cannot match a molecule node with zero atoms.")
        rdkit_mol = atoms[0].GetOwningMol()

    mol = Chem.Mol(rdkit_mol)
    # This local copy is ONLY for matching.  In particular, the original
    # R/S and E/Z assignments remain untouched in route / reaction data.
    Chem.RemoveStereochemistry(mol)

    for atom in mol.GetAtoms():
        # Existing atom-map labels are not meaningful for chemistry-only
        # comparisons, or for route-tree semantics.
        atom.SetAtomMapNum(0)
        if map_trajectory_atoms:
            if not atom.HasProp(TRAJ_ATOM_ID):
                raise ValueError(
                    "Root atom is missing TRAJ_ATOM_ID while matching "
                    f"inverse candidate: atom_idx={atom.GetIdx()}."
                )
            atom.SetAtomMapNum(int(atom.GetProp(TRAJ_ATOM_ID)))

    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=False,
    )


def _match_tree_signature_ignore_stereo(route: SynthesisRoute):
    """Topology + molecular connectivity + reaction-template equivalence.

    Reconstruct a tree signature from the *existing* route, using a temporary
    achiral SMILES for every MolNode.  Original nodes/SMILES are not modified.
    Children are order-independent, as in synthesis-tree semantic comparisons.
    ROUTE_INK / node numbering are deliberately ignored.
    """
    def visit(node_id):
        node = route.get_node_by_id(node_id)
        if node.is_mol:
            label = (
                "mol",
                _match_mol_smiles_ignore_stereo(node),
            )
        elif node.is_rxn:
            # The reaction SMARTS/template is a part of synthesis semantics;
            # unlike the molecules, it is not edited or regenerated here.
            label = ("rxn", str(node.tpl))
        else:
            raise ValueError(f"Unknown synthesis-route node type: {node_id}")

        children = tuple(sorted(
            (visit(child_id) for child_id in route.get_children_ids(node_id)),
            key=repr,
        ))
        return label, children

    return visit(route.get_root_id())


def _match_route_semantic_signature_ignore_stereo(state: TrajectoryState):
    return (
        _match_mol_smiles_ignore_stereo(state.route.get_root_mol()),
        _match_tree_signature_ignore_stereo(state.route),
    )


def _match_trajectory_mapped_root_ignore_stereo(state: TrajectoryState) -> str:
    return _match_mol_smiles_ignore_stereo(
        state.route.get_root_mol(),
        map_trajectory_atoms=True,
    )


def _node_traj_atom_ids(
    node,
) -> set[int]:
    """
    TRAJ_ATOM_ID values carried by one MolNode.

    Nodes can contain precursor-only atoms without TRAJ_ATOM_ID; those atoms
    are deliberately ignored here.
    """

    values = set()

    for atom in node.GetAtoms():

        if not atom.HasProp(
            TRAJ_ATOM_ID
        ):
            continue

        values.add(
            int(
                atom.GetProp(
                    TRAJ_ATOM_ID
                )
            )
        )

    return values


def _branch_uid_from_node(
    route: SynthesisRoute,
    node_id: str,
) -> str:
    """
    Compute the deterministic branch-library identity of one route subtree.

    This signature is independent of route node numbering and ROUTE_INK.
    """

    branch = extract_branch(
        route,
        str(
            node_id
        ),
    )

    return make_branch_uid(
        branch_root_smiles(
            branch
        ),
        branch_tree_signature(
            branch
        ),
    )


def _resolve_branch_target_node_id(
    current_state: TrajectoryState,
    *,
    preferred_node_id: str | None,
    branch_uid: str | None,
    required_traj_atom_ids=(),
    context: str,
) -> str:
    """
    Resolve an inverse target on the CURRENT reconstructed route.

    Why this exists
    ---------------
    `inverse_*_node_id` values are exact only for the route instance in which
    the forward action was recorded.  During a full reverse chain, a previous
    inverse action can reconstruct the same synthesis-route semantics with new
    local node IDs.

    Therefore node ID is only a fast-path hint.  The persistent target identity
    is recovered from:

        branch_uid
            chemistry/tree identity, independent of node numbering

        required_traj_atom_ids
            persistent atom identity, used to disambiguate repeated identical
            branches in one synthesis route.

    Existing serialized trajectories already contain both pieces for ATTACH
    and SWAP actions, so this fix does not require regenerating them.
    """

    route = (
        current_state.route
    )

    required = set(
        int(x)
        for x in (
            required_traj_atom_ids
            or ()
        )
    )

    node_ids = {
        node.get_id()
        for node in (
            route.nodes
        )
    }

    root_id = (
        route.get_root_id()
    )

    def evaluate(
        node_id: str,
    ):
        if node_id not in node_ids:
            return None

        if node_id == root_id:
            return None

        node = route.get_node_by_id(
            node_id
        )

        if not node.is_mol:
            return None

        observed_traj = (
            _node_traj_atom_ids(
                node
            )
        )

        if (
            required
            and not required.issubset(
                observed_traj
            )
        ):
            return None

        observed_uid = None

        if branch_uid is not None:

            try:
                observed_uid = (
                    _branch_uid_from_node(
                        route,
                        node_id,
                    )
                )
            except Exception:
                return None

            if (
                observed_uid
                != branch_uid
            ):
                return None

        # Prefer a node whose trajectory-identity footprint is the tightest
        # match to the recorded action.  This separates an inserted branch root
        # from higher ancestor products which may contain the same added atoms.
        extra_traj = (
            len(
                observed_traj
                - required
            )
            if required
            else len(
                observed_traj
            )
        )

        return (
            int(
                extra_traj
            ),
            str(
                node_id
            ),
        )

    # Exact local node ID remains the cheapest valid path when executing the
    # inverse directly on the original serialized child state.
    if preferred_node_id is not None:

        preferred_node_id = str(
            preferred_node_id
        )

        score = evaluate(
            preferred_node_id
        )

        if score is not None:
            return preferred_node_id

    matches = []

    for node in route.iter_mol_nodes():

        node_id = str(
            node.get_id()
        )

        score = evaluate(
            node_id
        )

        if score is None:
            continue

        matches.append(
            (
                score,
                node_id,
            )
        )

    if not matches:
        raise ValueError(
            f"{context}: could not relocate inverse branch target on the "
            "current reconstructed route. "
            f"preferred_node_id={preferred_node_id!r}, "
            f"branch_uid={branch_uid!r}, "
            f"required_TRAJ_ATOM_IDs={sorted(required)}."
        )

    matches.sort(
        key=lambda item: (
            item[0][0],
            item[0][1],
        )
    )

    best_extra = (
        matches[0][0][0]
    )

    best = [
        node_id
        for score, node_id in matches
        if score[0] == best_extra
    ]

    if len(best) != 1:
        raise ValueError(
            f"{context}: inverse target remains ambiguous after persistent "
            "branch/atom matching. "
            f"branch_uid={branch_uid!r}, "
            f"required_TRAJ_ATOM_IDs={sorted(required)}, "
            f"candidate_node_ids={best}."
        )

    return str(
        best[0]
    )


def execute_attach_inverse_candidates(
    current_state: TrajectoryState,
    transition: TrajectoryTransition,
    *,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[
    ChemicalInverseCandidate
]:
    """
    Execute the chemistry-level inverse of one forward ATTACH transition.

    The forward EXTENSION operation records the copied added-branch root node in
    the child route.  The inverse DETACH removes that exact branch root with the
    normal route-removal engine.  For a root-level extension this promotes the
    original source route subtree back to the final ligand root.

    No parent snapshot is used to generate these candidates.
    """

    if (
        current_state.state_id
        != transition.child_state_id
    ):
        raise ValueError(
            "Current state does not match transition child."
        )

    if (
        transition
        .action
        .operation
        != TrajectoryOperation.ATTACH
    ):
        raise ValueError(
            "execute_attach_inverse_candidates requires a forward ATTACH."
        )

    if (
        transition
        .inverse_action
        .policy_operation
        != TrajectoryOperation.DETACH
    ):
        raise ValueError(
            "Recorded inverse policy is not DETACH."
        )

    metadata = (
        transition
        .action
        .operation_metadata
    )

    preferred_target_node_id = metadata.get(
        "inverse_detach_node_id"
    )

    if not preferred_target_node_id:
        raise ValueError(
            "ATTACH transition is missing inverse_detach_node_id."
        )

    branch_uid = (
        transition
        .action
        .selected_branch_uid
        or (
            None
            if transition.action.added_branch is None
            else transition.action.added_branch.branch_uid
        )
    )

    target_node_id = (
        _resolve_branch_target_node_id(
            current_state,
            preferred_node_id=(
                str(
                    preferred_target_node_id
                )
            ),
            branch_uid=(
                branch_uid
            ),
            required_traj_atom_ids=(
                transition
                .inverse_action
                .site_traj_atom_ids
            ),
            context=(
                "ATTACH -> DETACH inverse"
            ),
        )
    )

    raw_results = (
        remove_at_node(
            current_state.route,
            target_node_id,
            max_products_per_reaction=(
                max_products_per_reaction
            ),
            max_variants=(
                max_variants
            ),
        )
    )

    candidates = []

    for candidate_index, raw in enumerate(
        raw_results
    ):

        route = deepcopy(
            raw.route
        )

        # remove_at_node copies the surviving subtree from the child route.
        # Re-propagate trajectory/original identity explicitly so inverse
        # outputs remain valid inputs for subsequent 3D trajectory steps.
        reapply_known_trajectory_identity(
            route,
            extra_traj_to_orig={
                int(k): int(v)
                for k, v in (
                    metadata.get(
                        "inverse_parent_traj_to_orig",
                        {}
                    )
                    .items()
                )
            },
            require_complete_root=True,
        )

        candidate_state = (
            TrajectoryState(
                state_id=(
                    f"{transition.parent_state_id}"
                    f"__inverse_candidate_{candidate_index:03d}"
                ),
                step_index=max(
                    0,
                    int(
                        current_state
                        .step_index
                    )
                    - 1,
                ),
                route=route,

                # Do not reuse deleted trajectory atom IDs.  The exact parent
                # snapshot may have had a smaller allocator counter; the
                # chemistry-level inverse deliberately keeps the monotonic
                # allocation frontier from the current trajectory.
                next_traj_atom_id=int(
                    current_state
                    .next_traj_atom_id
                ),

                parent_transition_id=None,

                ligand_sdf=None,
                coordinate_file=None,

                activity={},
                noise_level=None,

                metadata={
                    "generated_by":
                        "chemical_inverse",
                    "inverse_of_transition":
                        transition
                        .transition_id,
                },
            )
        )

        validate_trajectory_state(
            candidate_state
        )

        candidates.append(
            ChemicalInverseCandidate(
                state=(
                    candidate_state
                ),
                inverse_operation=(
                    TrajectoryOperation
                    .DETACH
                ),
                target_node_id=(
                    target_node_id
                ),
                metadata={
                    "candidate_index":
                        int(
                            candidate_index
                        ),
                    "removed_node_id":
                        raw.removed_node_id,
                    "removed_reaction_node_id":
                        raw.removed_reaction_node_id,
                    "replaced_product_node_id":
                        raw.replaced_product_node_id,
                    "promoted_sibling_node_id":
                        raw.promoted_sibling_node_id,
                },
            )
        )

    return candidates



def _root_route_inks_for_traj_atom_ids(
    route: SynthesisRoute,
    traj_atom_ids,
) -> Tuple[int, ...]:
    """
    Resolve persistent TRAJ_ATOM_ID site identity to the route-local ROUTE_INK
    namespace of a standalone/extracted route.
    """

    wanted = tuple(
        dict.fromkeys(
            int(x)
            for x in traj_atom_ids
        )
    )

    if not wanted:
        raise ValueError(
            "At least one trajectory attachment atom is required."
        )

    observed = {}

    for atom in (
        route
        .get_root_mol()
        .GetAtoms()
    ):

        if not atom.HasProp(
            TRAJ_ATOM_ID
        ):
            continue

        traj_id = int(
            atom.GetProp(
                TRAJ_ATOM_ID
            )
        )

        if traj_id not in wanted:
            continue

        if not atom.HasProp(
            "ROUTE_INK"
        ):
            raise ValueError(
                "Target root atom has TRAJ_ATOM_ID but no ROUTE_INK."
            )

        observed[
            traj_id
        ] = int(
            atom.GetProp(
                "ROUTE_INK"
            )
        )

    missing = [
        traj_id
        for traj_id in wanted
        if traj_id not in observed
    ]

    if missing:
        raise ValueError(
            "Inverse ATTACH site TRAJ_ATOM_ID(s) are absent from the "
            f"target subtree root: {missing}"
        )

    return tuple(
        observed[
            traj_id
        ]
        for traj_id in wanted
    )


def execute_swap_inverse_candidates(
    current_state: TrajectoryState,
    transition: TrajectoryTransition,
    *,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[
    ChemicalInverseCandidate
]:
    """
    Execute the chemistry-level inverse of one forward SWAP.

    The inserted child branch may have depth > 0, so the inverse replaces the
    complete inserted branch subtree with the exact parent branch snapshot
    recorded in the transition, then replays ancestor reactions to the root.

    Parent state is NOT used to construct candidates.
    """

    if (
        current_state.state_id
        != transition.child_state_id
    ):
        raise ValueError(
            "Current state does not match transition child."
        )

    if (
        transition
        .action
        .operation
        != TrajectoryOperation.SWAP
    ):
        raise ValueError(
            "execute_swap_inverse_candidates requires a forward SWAP."
        )

    if (
        transition
        .inverse_action
        .policy_operation
        != TrajectoryOperation.SWAP
    ):
        raise ValueError(
            "Recorded inverse policy is not SWAP."
        )

    metadata = (
        transition
        .action
        .operation_metadata
    )

    preferred_target_node_id = metadata.get(
        "inverse_swap_target_node_id"
    )

    branch_payload = metadata.get(
        "inverse_restore_branch_route"
    )

    if not preferred_target_node_id:
        raise ValueError(
            "SWAP transition is missing inverse_swap_target_node_id."
        )

    if not branch_payload:
        raise ValueError(
            "SWAP transition is missing inverse_restore_branch_route."
        )

    restore_branch = (
        SynthesisRoute.from_dict(
            branch_payload
        )
    )

    restore_branch.validate_topology(
        validate_atom_map=True
    )

    restore_uid = metadata.get(
        "inverse_restore_branch_uid"
    )

    inserted_branch_uid = (
        transition
        .action
        .selected_branch_uid
        or (
            None
            if transition.action.added_branch is None
            else transition.action.added_branch.branch_uid
        )
    )

    target_node_id = (
        _resolve_branch_target_node_id(
            current_state,
            preferred_node_id=(
                str(
                    preferred_target_node_id
                )
            ),
            branch_uid=(
                inserted_branch_uid
            ),
            required_traj_atom_ids=(
                transition
                .inverse_action
                .site_traj_atom_ids
            ),
            context=(
                "SWAP -> SWAP inverse"
            ),
        )
    )

    parent_orig_payload = (
        metadata.get(
            "inverse_parent_traj_to_orig"
        )
        or metadata.get(
            "inverse_restore_traj_to_orig",
            {}
        )
    )

    extra_traj_to_orig = {
        int(k): int(v)
        for k, v in (
            parent_orig_payload
            .items()
        )
    }

    raw_results = (
        replace_subtree_with_branch(
            current_state.route,
            str(
                target_node_id
            ),
            restore_branch,
            branch_uid=(
                None
                if restore_uid is None
                else str(
                    restore_uid
                )
            ),
            max_products_per_reaction=(
                max_products_per_reaction
            ),
            max_variants=(
                max_variants
            ),
        )
    )

    candidates = []

    for candidate_index, raw in enumerate(
        raw_results
    ):

        route = deepcopy(
            raw.route
        )

        # Reaction replay may produce multiple candidates with distinct atom
        # provenance. A candidate lacking a recoverable trajectory lineage
        # must be rejected individually, without terminating enumeration.
        try:
            reapply_known_trajectory_identity(
                route,
                extra_traj_to_orig=(
                    extra_traj_to_orig
                ),
                require_complete_root=True,
            )
        except ValueError as exc:
            if (
                "Root atom is missing TRAJ_ATOM_ID" in str(exc)
                or "Incomplete TRAJ_ATOM_ID coverage on route root" in str(exc)
            ):
                continue
            raise

        candidate_state = (
            TrajectoryState(
                state_id=(
                    f"{transition.parent_state_id}"
                    f"__inverse_swap_candidate_{candidate_index:03d}"
                ),
                step_index=max(
                    0,
                    int(
                        current_state
                        .step_index
                    )
                    - 1,
                ),
                route=(
                    route
                ),
                next_traj_atom_id=int(
                    current_state
                    .next_traj_atom_id
                ),
                parent_transition_id=None,
                ligand_sdf=None,
                coordinate_file=None,
                activity={},
                noise_level=None,
                metadata={
                    "generated_by":
                        "chemical_inverse",
                    "inverse_of_transition":
                        transition
                        .transition_id,
                },
            )
        )

        validate_trajectory_state(
            candidate_state
        )

        candidates.append(
            ChemicalInverseCandidate(
                state=(
                    candidate_state
                ),
                inverse_operation=(
                    TrajectoryOperation
                    .SWAP
                ),
                target_node_id=str(
                    target_node_id
                ),
                metadata={
                    "candidate_index":
                        int(
                            candidate_index
                        ),
                    "replaced_subtree_root":
                        str(
                            target_node_id
                        ),
                    "restored_branch_uid":
                        restore_uid,
                    "result_replaced_node_id":
                        raw
                        .replaced_leaf_node_id,
                },
            )
        )

    return candidates



def execute_detach_inverse_candidates(
    current_state: TrajectoryState,
    transition: TrajectoryTransition,
    *,
    max_products: int = 16,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[
    ChemicalInverseCandidate
]:
    """
    Execute the chemistry-level inverse of one forward DETACH transition.

    Forward REMOVAL:
        product
           |
          rxn
         /   \
      removed sibling

    promotes `sibling` and replays any ancestor reactions.

    Reverse ATTACH therefore:
      1. extracts the promoted-sibling subtree from the CHILD route;
      2. executes the original removed reaction between that subtree and the
         persisted removed branch using the normal EXTENSION chemistry engine;
      3. if the removal occurred below the route root, grafts the reconstructed
         product subtree back into the child route and replays ancestors;
      4. restores TRAJ_ATOM_ID / ORIG_ATOM_IDX from persistent lineage.

    The parent state is NOT used to construct candidates.
    """

    if (
        current_state.state_id
        != transition.child_state_id
    ):
        raise ValueError(
            "Current state does not match transition child."
        )

    if (
        transition
        .action
        .operation
        != TrajectoryOperation.DETACH
    ):
        raise ValueError(
            "execute_detach_inverse_candidates requires a forward DETACH."
        )

    if (
        transition
        .inverse_action
        .policy_operation
        != TrajectoryOperation.ATTACH
    ):
        raise ValueError(
            "Recorded inverse policy is not ATTACH."
        )

    metadata = (
        transition
        .action
        .operation_metadata
    )

    target_node_id = metadata.get(
        "inverse_attach_target_node_id"
    )

    removed_branch_payload = metadata.get(
        "inverse_restore_branch_route"
    )

    forward_template = metadata.get(
        "inverse_attach_template"
    )

    site_traj_ids = metadata.get(
        "inverse_attach_site_traj_atom_ids"
    )

    if not target_node_id:
        raise ValueError(
            "DETACH transition is missing inverse_attach_target_node_id."
        )

    if not removed_branch_payload:
        raise ValueError(
            "DETACH transition is missing inverse_restore_branch_route."
        )

    if not forward_template:
        raise ValueError(
            "DETACH transition is missing inverse_attach_template."
        )

    if not site_traj_ids:
        raise ValueError(
            "DETACH transition is missing inverse_attach_site_traj_atom_ids."
        )

    target_node_id = str(
        target_node_id
    )

    target_subroute = (
        extract_branch(
            current_state.route,
            target_node_id,
        )
    )

    selected_target_route_inks = (
        _root_route_inks_for_traj_atom_ids(
            target_subroute,
            site_traj_ids,
        )
    )

    removed_branch = (
        SynthesisRoute.from_dict(
            removed_branch_payload
        )
    )

    removed_branch.validate_topology(
        validate_atom_map=True
    )

    restore_uid = metadata.get(
        "inverse_restore_branch_uid"
    )

    # First execute the original removed reaction on the promoted subtree.
    attached_results = (
        extend_route_with_branch(
            target_subroute,
            selected_target_route_inks,
            removed_branch,
            str(
                forward_template
            ),
            branch_uid=(
                None
                if restore_uid is None
                else str(
                    restore_uid
                )
            ),
            max_products=(
                max_products
            ),
        )
    )

    if not attached_results:
        return []

    full_parent_traj_to_orig = {
        int(k): int(v)
        for k, v in (
            metadata.get(
                "inverse_parent_traj_to_orig",
                {}
            )
            .items()
        )
    }

    candidates = []
    candidate_index = 0

    for attached in (
        attached_results
    ):

        # ----------------------------------------------------
        # Root-level removal: reconstructed attached subtree IS
        # the full route already.
        # ----------------------------------------------------

        if (
            target_node_id
            == current_state
            .route
            .get_root_id()
        ):
            reconstructed_routes = [
                attached.route
            ]

        # ----------------------------------------------------
        # Internal removal: graft reconstructed subtree into the
        # child and replay ancestor reactions toward the root.
        # ----------------------------------------------------

        else:
            replaced = (
                replace_subtree_with_branch(
                    current_state.route,
                    target_node_id,
                    attached.route,
                    branch_uid=(
                        None
                        if restore_uid is None
                        else str(
                            restore_uid
                        )
                    ),
                    max_products_per_reaction=(
                        max_products_per_reaction
                    ),
                    max_variants=(
                        max_variants
                    ),
                )
            )

            reconstructed_routes = [
                item.route
                for item in replaced
            ]

        for route in (
            reconstructed_routes
        ):

            route = deepcopy(
                route
            )

            # Lower route nodes carry TRAJ_ATOM_ID, while replayed products
            # carry ROUTE_INK. Reconstruct the trajectory identity on every
            # route occurrence and restore original-PDBBind identity.
            # One forward reaction may produce multiple chemically identical
            # products with different atom provenance.  Only some of them
            # recover the original ligand's persistent trajectory identities.
            # A precursor-only atom must NOT acquire a made-up TRAJ_ATOM_ID;
            # reject just this invalid inverse candidate and try the rest.
            try:
                reapply_known_trajectory_identity(
                    route,
                    extra_traj_to_orig=(
                        full_parent_traj_to_orig
                    ),
                    require_complete_root=True,
                )
            except ValueError as exc:
                if (
                    "Root atom is missing TRAJ_ATOM_ID" in str(exc)
                    or "Incomplete TRAJ_ATOM_ID coverage on route root" in str(exc)
                ):
                    continue
                raise

            candidate_state = (
                TrajectoryState(
                    state_id=(
                        f"{transition.parent_state_id}"
                        f"__inverse_attach_candidate_{candidate_index:03d}"
                    ),
                    step_index=max(
                        0,
                        int(
                            current_state
                            .step_index
                        )
                        - 1,
                    ),
                    route=(
                        route
                    ),
                    next_traj_atom_id=int(
                        current_state
                        .next_traj_atom_id
                    ),
                    parent_transition_id=None,
                    ligand_sdf=None,
                    coordinate_file=None,
                    activity={},
                    noise_level=None,
                    metadata={
                        "generated_by":
                            "chemical_inverse",
                        "inverse_of_transition":
                            transition
                            .transition_id,
                    },
                )
            )

            validate_trajectory_state(
                candidate_state
            )

            candidates.append(
                ChemicalInverseCandidate(
                    state=(
                        candidate_state
                    ),
                    inverse_operation=(
                        TrajectoryOperation
                        .ATTACH
                    ),
                    target_node_id=(
                        target_node_id
                    ),
                    metadata={
                        "candidate_index":
                            int(
                                candidate_index
                            ),
                        "restored_branch_uid":
                            restore_uid,
                        "attachment_site_traj_atom_ids":
                            [
                                int(x)
                                for x in (
                                    site_traj_ids
                                )
                            ],
                        "forward_template":
                            str(
                                forward_template
                            ),
                    },
                )
            )

            candidate_index += 1

    return candidates


def execute_policy_inverse_candidates(
    current_state: TrajectoryState,
    transition: TrajectoryTransition,
    **kwargs,
) -> List[
    ChemicalInverseCandidate
]:
    """
    Dispatch one recorded trajectory transition to its executable chemistry
    inverse.

    The dispatch is based on the FORWARD action so the inverse semantics are
    unambiguous:

        ATTACH -> DETACH
        SWAP   -> SWAP
        DETACH -> ATTACH
    """

    operation = (
        transition
        .action
        .operation
    )

    if (
        operation
        == TrajectoryOperation.ATTACH
    ):
        allowed = {
            "max_products_per_reaction",
            "max_variants",
        }

        return (
            execute_attach_inverse_candidates(
                current_state,
                transition,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in allowed
                },
            )
        )

    if (
        operation
        == TrajectoryOperation.SWAP
    ):
        allowed = {
            "max_products_per_reaction",
            "max_variants",
        }

        return (
            execute_swap_inverse_candidates(
                current_state,
                transition,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in allowed
                },
            )
        )

    if (
        operation
        == TrajectoryOperation.DETACH
    ):
        allowed = {
            "max_products",
            "max_products_per_reaction",
            "max_variants",
        }

        return (
            execute_detach_inverse_candidates(
                current_state,
                transition,
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in allowed
                },
            )
        )

    raise ValueError(
        "Unsupported trajectory operation for inverse dispatch: "
        f"{operation}"
    )


def candidate_recovers_parent(
    candidate: ChemicalInverseCandidate,
    parent_state: TrajectoryState,
) -> bool:
    """Match chemistry, synthesis tree and trajectory identities, ignoring stereo.

    R/S and E/Z are *not* used to reject an otherwise identical inverse.
    Atom connectivity, bond order, element, charge, full synthesis-tree
    structure, reaction templates and TRAJ_ATOM_ID mappings remain required.
    The stored route and original stereochemistry are never modified.
    """
    state = candidate.state
    return (
        _match_route_semantic_signature_ignore_stereo(state)
        == _match_route_semantic_signature_ignore_stereo(parent_state)
        and _match_trajectory_mapped_root_ignore_stereo(state)
        == _match_trajectory_mapped_root_ignore_stereo(parent_state)
    )


def select_parent_recovering_candidate(
    candidates: List[ChemicalInverseCandidate],
    parent_state: TrajectoryState,
) -> ChemicalInverseCandidate:
    """Select an inverse that recovers the parent, comparing without stereo.

    If multiple candidates match only because their stereochemistry differs,
    prefer an exact-stereo match when present; otherwise choose the first
    matching candidate deterministically.  They are equivalent under the
    requested achiral criterion.
    """
    matches = [
        candidate
        for candidate in candidates
        if candidate_recovers_parent(candidate, parent_state)
    ]
    if not matches:
        raise ValueError(
            "No chemically executed inverse candidate recovers the parent "
            "state semantics (stereochemistry ignored)."
        )

    if len(matches) == 1:
        return matches[0]

    parent_strict_semantics = _route_semantic_signature(parent_state)
    parent_strict_identity = _trajectory_mapped_root_smiles(parent_state)
    for candidate in matches:
        if (
            _route_semantic_signature(candidate.state) == parent_strict_semantics
            and _trajectory_mapped_root_smiles(candidate.state) == parent_strict_identity
        ):
            return candidate
    return matches[0]


__all__ = [
    "ChemicalInverseCandidate",
    "execute_attach_inverse_candidates",
    "execute_swap_inverse_candidates",
    "execute_detach_inverse_candidates",
    "execute_policy_inverse_candidates",
    "candidate_recovers_parent",
    "select_parent_recovering_candidate",
]
