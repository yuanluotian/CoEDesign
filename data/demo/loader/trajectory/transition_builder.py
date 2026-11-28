from __future__ import annotations

from typing import Tuple

from retrosynthesis.branch import (
    branch_root_smiles,
    branch_tree_signature,
    extract_branch,
)
from retrosynthesis.branch_library import (
    make_branch_uid,
)
from retrosynthesis.edit_result import (
    UnifiedEditResult,
)
from retrosynthesis.route_edit import (
    EditDirection,
)

from .atom_identity import (
    TRAJ_ATOM_ID,
    propagate_trajectory_identity,
    route_route_ink_to_traj_atom_id,
    traj_atom_id_to_orig_atom_idx,
)
from .types import (
    AtomTransition,
    BranchReference,
    InverseAction,
    TrajectoryAction,
    TrajectoryOperation,
    TrajectoryState,
    TrajectoryTransition,
)


def _branch_reference_from_source_node(
    source_state: TrajectoryState,
    node_id: str | None,
) -> BranchReference | None:

    if not node_id:
        return None

    branch = extract_branch(
        source_state.route,
        str(
            node_id
        ),
    )

    uid = make_branch_uid(
        branch_root_smiles(
            branch
        ),
        branch_tree_signature(
            branch
        ),
    )

    return BranchReference(
        branch_uid=uid,
        source_node_id=str(
            node_id
        ),
        root_smiles=str(
            branch.get_root_smi()
        ),
    )


def _reaction_template_for_edit(
    source_state: TrajectoryState,
    edit_result: UnifiedEditResult,
) -> str | None:

    direction = (
        edit_result.direction
    )

    metadata = (
        edit_result
        .operation_metadata
    )

    if (
        direction
        == EditDirection.EXTENSION
    ):
        value = metadata.get(
            "extension_template"
        )

        return (
            None
            if value is None
            else str(
                value
            )
        )

    if (
        direction
        == EditDirection.REMOVAL
    ):
        rxn_id = metadata.get(
            "removed_reaction_node_id"
        )

        if not rxn_id:
            return None

        node = (
            source_state
            .route
            .get_node_by_id(
                str(
                    rxn_id
                )
            )
        )

        return str(
            node.tpl
        )

    if (
        direction
        == EditDirection.REPLACEMENT
    ):
        leaf_id = metadata.get(
            "replaced_leaf_node_id"
        )

        if not leaf_id:
            return None

        rxn_id = (
            source_state
            .route
            .get_parent_id(
                str(
                    leaf_id
                )
            )
        )

        if rxn_id is None:
            return None

        node = (
            source_state
            .route
            .get_node_by_id(
                rxn_id
            )
        )

        return str(
            node.tpl
        )

    return None


def _source_site_traj_ids(
    source_state: TrajectoryState,
    edit_result: UnifiedEditResult,
) -> Tuple[int, ...]:

    root = (
        source_state
        .route
        .get_root_mol()
    )

    values = []

    for atom_idx in (
        edit_result
        .site
        .root_atom_indices
    ):

        atom = root.GetAtomWithIdx(
            int(
                atom_idx
            )
        )

        if not atom.HasProp(
            TRAJ_ATOM_ID
        ):
            raise ValueError(
                "Selected source site atom is missing TRAJ_ATOM_ID: "
                f"atom_idx={atom_idx}."
            )

        traj_id = int(
            atom.GetProp(
                TRAJ_ATOM_ID
            )
        )

        if traj_id not in values:
            values.append(
                traj_id
            )

    return tuple(
        values
    )



def _subtree_route_inks(
    route,
    root_node_id: str,
) -> set[int]:
    """
    Collect ROUTE_INK values from every MolNode in one route subtree.
    """

    values = set()

    stack = [
        str(
            root_node_id
        )
    ]

    visited = set()

    while stack:

        node_id = stack.pop()

        if node_id in visited:
            continue

        visited.add(
            node_id
        )

        node = route.get_node_by_id(
            node_id
        )

        if node.is_mol:

            for atom in node.GetAtoms():

                if not atom.HasProp(
                    "ROUTE_INK"
                ):
                    raise ValueError(
                        f"{node_id} atom {atom.GetIdx()} "
                        "missing ROUTE_INK."
                    )

                values.add(
                    int(
                        atom.GetProp(
                            "ROUTE_INK"
                        )
                    )
                )

        for child_id in (
            route.get_children_ids(
                node_id
            )
        ):
            stack.append(
                child_id
            )

    return values


def _removal_inverse_attachment_site_traj_ids(
    source_state: TrajectoryState,
    *,
    removed_reaction_node_id: str,
    removed_node_id: str,
    promoted_sibling_node_id: str,
) -> Tuple[int, ...]:
    """
    Recover the promoted-sibling side of the removed reaction's cross-component
    broken bond, expressed in persistent TRAJ_ATOM_ID space.

    Current curated routes store one binary cross-component bond as
    RxnNode.broken_bond.  Exactly one endpoint must belong to the promoted
    sibling subtree and the other to the removed subtree.
    """

    route = (
        source_state.route
    )

    rxn = route.get_node_by_id(
        str(
            removed_reaction_node_id
        )
    )

    if not rxn.is_rxn:
        raise ValueError(
            "removed_reaction_node_id does not identify an RxnNode."
        )

    if rxn.broken_bond is None:
        raise ValueError(
            "Removed reaction is missing broken_bond metadata."
        )

    try:
        (
            _product_pair,
            child_pair,
        ) = rxn.broken_bond

        child_pair = tuple(
            int(x)
            for x in child_pair
        )

    except Exception as exc:
        raise ValueError(
            "Malformed broken_bond metadata on removed reaction: "
            f"{rxn.broken_bond}"
        ) from exc

    if len(
        child_pair
    ) != 2:
        raise ValueError(
            "Removed reaction broken_bond child pair must have length 2."
        )

    promoted_inks = (
        _subtree_route_inks(
            route,
            str(
                promoted_sibling_node_id
            ),
        )
    )

    removed_inks = (
        _subtree_route_inks(
            route,
            str(
                removed_node_id
            ),
        )
    )

    promoted_endpoints = [
        route_ink
        for route_ink in child_pair
        if (
            route_ink
            in promoted_inks
            and route_ink
            not in removed_inks
        )
    ]

    removed_endpoints = [
        route_ink
        for route_ink in child_pair
        if (
            route_ink
            in removed_inks
            and route_ink
            not in promoted_inks
        )
    ]

    if (
        len(
            promoted_endpoints
        )
        != 1
        or len(
            removed_endpoints
        )
        != 1
    ):
        raise ValueError(
            "Could not identify one promoted-side and one removed-side "
            "broken-bond endpoint for inverse ATTACH. "
            f"child_pair={child_pair}, "
            f"promoted_matches={promoted_endpoints}, "
            f"removed_matches={removed_endpoints}."
        )

    route_to_traj = (
        route_route_ink_to_traj_atom_id(
            route
        )
    )

    promoted_route_ink = int(
        promoted_endpoints[0]
    )

    traj_id = (
        route_to_traj.get(
            promoted_route_ink
        )
    )

    if traj_id is None:
        raise ValueError(
            "Promoted-side inverse attachment atom has no TRAJ_ATOM_ID: "
            f"ROUTE_INK={promoted_route_ink}."
        )

    return (
        int(
            traj_id
        ),
    )


def _build_action_pair(
    source_state: TrajectoryState,
    edit_result: UnifiedEditResult,
    atom_transition: AtomTransition,
) -> Tuple[
    TrajectoryAction,
    InverseAction,
]:

    direction = (
        edit_result.direction
    )

    metadata = dict(
        edit_result
        .operation_metadata
    )

    # Persist route-structural provenance needed to execute inverse actions
    # from the CHILD state without consulting an in-memory UnifiedEditResult.
    source_to_new_node_ids = dict(
        getattr(
            edit_result,
            "source_to_new_node_ids",
            {},
        )
        or {}
    )

    branch_to_new_node_ids = dict(
        getattr(
            edit_result,
            "branch_to_new_node_ids",
            {},
        )
        or {}
    )

    branch_route_ink_map = dict(
        getattr(
            edit_result,
            "branch_route_ink_map",
            {},
        )
        or {}
    )

    metadata[
        "source_to_new_node_ids"
    ] = {
        str(k): str(v)
        for k, v in (
            source_to_new_node_ids
            .items()
        )
    }

    metadata[
        "branch_to_new_node_ids"
    ] = {
        str(k): str(v)
        for k, v in (
            branch_to_new_node_ids
            .items()
        )
    }

    metadata[
        "branch_route_ink_map"
    ] = {
        str(k): int(v)
        for k, v in (
            branch_route_ink_map
            .items()
        )
    }

    # Full parent-state original-coordinate identity is small relative to the
    # route payload and makes every chemistry-level inverse self-contained.
    metadata[
        "inverse_parent_traj_to_orig"
    ] = {
        str(k): int(v)
        for k, v in (
            traj_atom_id_to_orig_atom_idx(
                source_state.route
            )
            .items()
        )
    }

    site_traj_ids = (
        _source_site_traj_ids(
            source_state,
            edit_result,
        )
    )

    reaction_template = (
        _reaction_template_for_edit(
            source_state,
            edit_result,
        )
    )

    removed_branch = None
    added_branch = None

    selected_branch_uid = (
        edit_result.branch_uid
    )

    if (
        direction
        == EditDirection.REMOVAL
    ):
        removed_node_id = (
            metadata.get(
                "removed_node_id"
            )
        )

        removed_reaction_node_id = (
            metadata.get(
                "removed_reaction_node_id"
            )
        )

        promoted_sibling_node_id = (
            metadata.get(
                "promoted_sibling_node_id"
            )
        )

        removed_branch = (
            _branch_reference_from_source_node(
                source_state,
                removed_node_id,
            )
        )

        if (
            selected_branch_uid
            is None
            and removed_branch
            is not None
        ):
            selected_branch_uid = (
                removed_branch
                .branch_uid
            )

        operation = (
            TrajectoryOperation
            .DETACH
        )

        inverse_operation = (
            TrajectoryOperation
            .ATTACH
        )

        inverse_selected_uid = (
            None
            if removed_branch is None
            else removed_branch.branch_uid
        )

        inverse_removed = None
        inverse_added = (
            removed_branch
        )

        inverse_site_ids = tuple(
            traj_id
            for traj_id in site_traj_ids
            if traj_id in (
                atom_transition
                .surviving_traj_atom_ids
            )
        )

        # ----------------------------------------------------
        # Persist executable DETACH -> ATTACH inverse payload.
        # ----------------------------------------------------

        if (
            removed_node_id is not None
            and removed_reaction_node_id is not None
            and promoted_sibling_node_id is not None
        ):

            removed_branch_route = (
                extract_branch(
                    source_state.route,
                    str(
                        removed_node_id
                    ),
                )
            )

            metadata[
                "inverse_restore_branch_route"
            ] = (
                removed_branch_route
                .to_dict()
            )

            metadata[
                "inverse_restore_branch_uid"
            ] = (
                None
                if removed_branch is None
                else removed_branch.branch_uid
            )

            # Forward REMOVAL records source -> child node mapping.  The
            # promoted sibling is the exact child subtree onto which the
            # removed branch must be re-attached.
            promoted_child_node_id = (
                source_to_new_node_ids.get(
                    str(
                        promoted_sibling_node_id
                    )
                )
            )

            promoted_branch_ref = (
                _branch_reference_from_source_node(
                    source_state,
                    str(
                        promoted_sibling_node_id
                    ),
                )
            )

            if promoted_branch_ref is not None:
                metadata[
                    "inverse_attach_target_branch_uid"
                ] = (
                    promoted_branch_ref
                    .branch_uid
                )

            if promoted_child_node_id is not None:

                metadata[
                    "inverse_attach_target_node_id"
                ] = str(
                    promoted_child_node_id
                )

                attachment_traj_ids = (
                    _removal_inverse_attachment_site_traj_ids(
                        source_state,
                        removed_reaction_node_id=str(
                            removed_reaction_node_id
                        ),
                        removed_node_id=str(
                            removed_node_id
                        ),
                        promoted_sibling_node_id=str(
                            promoted_sibling_node_id
                        ),
                    )
                )

                metadata[
                    "inverse_attach_site_traj_atom_ids"
                ] = [
                    int(x)
                    for x in (
                        attachment_traj_ids
                    )
                ]

                inverse_site_ids = (
                    attachment_traj_ids
                )

                if reaction_template is not None:
                    metadata[
                        "inverse_attach_template"
                    ] = str(
                        reaction_template
                    )

    elif (
        direction
        == EditDirection.REPLACEMENT
    ):
        replaced_node_id = (
            metadata.get(
                "replaced_leaf_node_id"
            )
        )

        removed_branch = (
            _branch_reference_from_source_node(
                source_state,
                replaced_node_id,
            )
        )

        added_branch = (
            BranchReference(
                branch_uid=(
                    edit_result
                    .branch_uid
                ),
            )
        )

        operation = (
            TrajectoryOperation
            .SWAP
        )

        inverse_operation = (
            TrajectoryOperation
            .SWAP
        )

        inverse_selected_uid = (
            None
            if removed_branch is None
            else removed_branch.branch_uid
        )

        inverse_removed = (
            added_branch
        )

        inverse_added = (
            removed_branch
        )

        inverse_site_ids = tuple(
            atom_transition
            .added_traj_atom_ids
        )

        # Persist the exact removed branch as the denoising payload. This is
        # needed because the old branch no longer exists in the child route.
        if replaced_node_id is not None:

            removed_branch_route = (
                extract_branch(
                    source_state.route,
                    str(
                        replaced_node_id
                    ),
                )
            )

            metadata[
                "inverse_restore_branch_route"
            ] = (
                removed_branch_route
                .to_dict()
            )

            metadata[
                "inverse_restore_branch_uid"
            ] = (
                None
                if removed_branch is None
                else removed_branch.branch_uid
            )

            metadata[
                "inverse_restore_traj_to_orig"
            ] = {
                str(k): int(v)
                for k, v in (
                    traj_atom_id_to_orig_atom_idx(
                        removed_branch_route
                    )
                    .items()
                )
            }

        # The inserted branch can itself have a synthesis subtree. Therefore
        # reverse SWAP targets its copied ROOT MolNode, not necessarily a leaf.
        added_branch_root_after = (
            branch_to_new_node_ids.get(
                "MOL_0"
            )
        )

        if added_branch_root_after is not None:
            metadata[
                "inverse_swap_target_node_id"
            ] = str(
                added_branch_root_after
            )

    elif (
        direction
        == EditDirection.EXTENSION
    ):
        added_branch = (
            BranchReference(
                branch_uid=(
                    edit_result
                    .branch_uid
                ),
            )
        )

        operation = (
            TrajectoryOperation
            .ATTACH
        )

        inverse_operation = (
            TrajectoryOperation
            .DETACH
        )

        inverse_selected_uid = (
            edit_result
            .branch_uid
        )

        inverse_removed = (
            added_branch
        )

        inverse_added = None

        inverse_site_ids = tuple(
            atom_transition
            .added_traj_atom_ids
        )

        # Standalone branches are normalized with root MOL_0.  EXTENSION
        # copies that branch beneath the new extension RxnNode; recording the
        # copied root node makes ATTACH -> DETACH executable from the child
        # route directly.
        added_branch_root_after = (
            branch_to_new_node_ids.get(
                "MOL_0"
            )
        )

        # Real UnifiedEditResult objects carry this mapping and therefore make
        # the chemistry-level inverse executable.  Step8A's lightweight
        # synthetic SimpleNamespace deliberately lacks route-structural
        # provenance; keep it valid as a metadata/identity test instead of
        # failing the older regression.
        if added_branch_root_after is not None:
            metadata[
                "inverse_detach_node_id"
            ] = str(
                added_branch_root_after
            )

    else:
        raise ValueError(
            "Unsupported route edit direction: "
            f"{direction}"
        )

    action = TrajectoryAction(
        operation=(
            operation
        ),
        route_edit_direction=(
            direction.value
        ),
        site_traj_atom_ids=(
            site_traj_ids
        ),
        site_route_inks_before=tuple(
            int(x)
            for x in (
                edit_result
                .site
                .route_inks
            )
        ),
        selected_branch_uid=(
            selected_branch_uid
        ),
        removed_branch=(
            removed_branch
        ),
        added_branch=(
            added_branch
        ),
        reaction_template=(
            reaction_template
        ),
        operation_metadata=(
            metadata
        ),
    )

    inverse_action = (
        InverseAction(
            exact_restore_state_id=(
                source_state
                .state_id
            ),
            policy_operation=(
                inverse_operation
            ),
            site_traj_atom_ids=(
                inverse_site_ids
            ),
            selected_branch_uid=(
                inverse_selected_uid
            ),
            removed_branch=(
                inverse_removed
            ),
            added_branch=(
                inverse_added
            ),
            reaction_template=(
                reaction_template
            ),
            policy_executable=bool(
                (
                    (
                        inverse_operation
                        == TrajectoryOperation.DETACH
                    )
                    and metadata.get(
                        "inverse_detach_node_id"
                    )
                )
                or
                (
                    (
                        inverse_operation
                        == TrajectoryOperation.SWAP
                    )
                    and metadata.get(
                        "inverse_swap_target_node_id"
                    )
                    and metadata.get(
                        "inverse_restore_branch_route"
                    )
                )
                or
                (
                    (
                        inverse_operation
                        == TrajectoryOperation.ATTACH
                    )
                    and metadata.get(
                        "inverse_attach_target_node_id"
                    )
                    and metadata.get(
                        "inverse_restore_branch_route"
                    )
                    and metadata.get(
                        "inverse_attach_template"
                    )
                    and metadata.get(
                        "inverse_attach_site_traj_atom_ids"
                    )
                )
            ),
            metadata={
                "note": (
                    "Step 8A records the chemistry-level inverse. "
                    "Exact execution currently uses parent-state restore; "
                    "general chemical inverse execution is Step 8B."
                )
            },
        )
    )

    return (
        action,
        inverse_action,
    )


def build_trajectory_transition(
    source_state: TrajectoryState,
    edit_result: UnifiedEditResult,
    *,
    transition_id: str,
    child_state_id: str,
    child_ligand_sdf: str | None = None,
    child_coordinate_file: str | None = None,
    child_activity: dict | None = None,
    child_noise_level: float | None = None,
    score_before: float | None = None,
    score_after: float | None = None,
) -> Tuple[
    TrajectoryState,
    TrajectoryTransition,
]:
    """
    Convert one UnifiedEditResult into one trajectory state transition.
    """

    child_state, atom_transition = (
        propagate_trajectory_identity(
            source_state,
            edit_result.route,
            edit_result.correspondence,
            child_state_id=(
                child_state_id
            ),
            parent_transition_id=(
                transition_id
            ),
            ligand_sdf=(
                child_ligand_sdf
            ),
            coordinate_file=(
                child_coordinate_file
            ),
            activity=(
                child_activity
            ),
            noise_level=(
                child_noise_level
            ),
        )
    )

    action, inverse_action = (
        _build_action_pair(
            source_state,
            edit_result,
            atom_transition,
        )
    )

    transition = (
        TrajectoryTransition(
            transition_id=str(
                transition_id
            ),
            parent_state_id=(
                source_state
                .state_id
            ),
            child_state_id=(
                child_state
                .state_id
            ),
            action=(
                action
            ),
            inverse_action=(
                inverse_action
            ),
            atom_transition=(
                atom_transition
            ),
            score_before=(
                score_before
            ),
            score_after=(
                score_after
            ),
        )
    )

    return (
        child_state,
        transition,
    )


__all__ = [
    "build_trajectory_transition",
]
