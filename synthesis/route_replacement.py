from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .chemical_identity import without_stereochemistry

from rdkit import Chem

from .edit_identity import (
    AtomLineageError,
    propagate_product_identity,
)
from .reaction_ops import (
    ForwardReactionOutcome,
    run_forward_reaction,
)
from .route import (
    ROUTE_INK,
    RxnNode,
    SynthesisRoute,
    get_atom_int_prop,
)
from .route_graft import (
    remap_route_identity_namespace,
)


@dataclass
class ReplacementEditResult:
    """
    One successful route-aware REPLACEMENT edit.

    Source node ids refer to the source ligand route.
    Branch node ids refer to the standalone branch before grafting.
    """

    route: SynthesisRoute

    replaced_leaf_node_id: str

    source_to_new_node_ids: Dict[
        str,
        str,
    ]

    branch_to_new_node_ids: Dict[
        str,
        str,
    ]

    branch_route_ink_map: Dict[
        int,
        int,
    ]

    branch_uid: str | None = None


def _all_route_inks(
    route: SynthesisRoute,
) -> Tuple[int, ...]:
    values = []

    for node in route.iter_mol_nodes():
        for atom in node.GetAtoms():
            route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} "
                    "is missing ROUTE_INK."
                )

            route_ink = int(
                route_ink
            )

            if route_ink not in values:
                values.append(
                    route_ink
                )

    return tuple(
        values
    )


def _identity_smiles(
    mol: Chem.Mol,
) -> str:
    """
    Canonical mapped SMILES using ROUTE_INK.
    """

    tmp = Chem.Mol(
        mol
    )

    for atom in tmp.GetAtoms():
        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if route_ink is None:
            raise ValueError(
                "Cannot build identity signature: "
                "atom missing ROUTE_INK."
            )

        atom.SetAtomMapNum(
            int(
                route_ink
            )
        )

    Chem.RemoveStereochemistry(tmp)
    return Chem.MolToSmiles(
        tmp,
        canonical=True,
        isomericSmiles=True,
    )


def _validate_replacement_target(
    route: SynthesisRoute,
    leaf_node_id: str,
) -> None:
    node = route.get_node_by_id(
        leaf_node_id
    )

    if not node.is_mol:
        raise ValueError(
            "REPLACEMENT target must "
            f"be a MolNode: {leaf_node_id}."
        )

    if not node.is_leaf:
        raise ValueError(
            "REPLACEMENT currently targets "
            "leaf MolNodes only: "
            f"{leaf_node_id}."
        )

    if leaf_node_id == (
        route.get_root_id()
    ):
        raise ValueError(
            "Depth-0 route root has no "
            "ancestor reaction to replay; "
            "leaf replacement of the entire "
            "ligand is not treated as a "
            "route edit here."
        )


def _ancestor_reaction_ids_from_leaf(
    route: SynthesisRoute,
    leaf_node_id: str,
) -> Tuple[str, ...]:
    """
    Return affected reactions nearest-to-farthest from the replaced leaf.

    Unlike REMOVAL, the leaf's own parent reaction remains and must be
    replayed first.
    """

    reaction_ids = []
    current_mol_id = (
        leaf_node_id
    )

    while True:
        parent_rxn_id = (
            route.get_parent_id(
                current_mol_id
            )
        )

        if parent_rxn_id is None:
            break

        parent_rxn = (
            route.get_node_by_id(
                parent_rxn_id
            )
        )

        if not parent_rxn.is_rxn:
            raise ValueError(
                "Expected RxnNode above "
                f"{current_mol_id}, "
                f"found {parent_rxn_id}."
            )

        reaction_ids.append(
            parent_rxn_id
        )

        parent_mol_id = (
            route.get_parent_id(
                parent_rxn_id
            )
        )

        if parent_mol_id is None:
            raise ValueError(
                f"{parent_rxn_id} has no "
                "parent MolNode."
            )

        current_mol_id = (
            parent_mol_id
        )

    return tuple(
        reaction_ids
    )


def _splice_branch_at_leaf(
    source_route: SynthesisRoute,
    leaf_node_id: str,
    branch: SynthesisRoute,
) -> Tuple[
    SynthesisRoute,
    Dict[str, str],
    Dict[str, str],
]:
    """
    Replace one source leaf MolNode with an entire standalone branch route.

    Both source and branch nodes are reindexed densely in the combined route.
    """

    new_route = (
        SynthesisRoute()
    )

    new_nodes = []
    new_p2c = {}
    new_c2p = {}

    source_to_new = {}
    branch_to_new = {}

    # item:
    # (
    #   origin_kind,
    #   old_node_id,
    #   new_parent_id,
    # )
    stack = [
        (
            "source",
            source_route.get_root_id(),
            None,
        )
    ]

    while stack:
        (
            origin_kind,
            old_node_id,
            new_parent_id,
        ) = stack.pop()

        if (
            origin_kind
            == "source"
            and old_node_id
            == leaf_node_id
        ):
            origin_kind = (
                "branch"
            )
            old_node_id = (
                branch.get_root_id()
            )

        old_route = (
            source_route
            if origin_kind
            == "source"
            else branch
        )

        old_node = (
            old_route.get_node_by_id(
                old_node_id
            )
        )

        new_node = old_node.copy(
            len(
                new_nodes
            )
        )

        new_id = (
            new_node.get_id()
        )

        new_nodes.append(
            new_node
        )

        new_p2c[
            new_id
        ] = []

        new_c2p[
            new_id
        ] = (
            new_parent_id
        )

        if new_parent_id is not None:
            new_p2c[
                new_parent_id
            ].append(
                new_id
            )

        if (
            origin_kind
            == "source"
        ):
            source_to_new[
                old_node_id
            ] = (
                new_id
            )

        else:
            branch_to_new[
                old_node_id
            ] = (
                new_id
            )

        child_ids = (
            old_route.get_children_ids(
                old_node_id
            )
        )

        for child_id in reversed(
            child_ids
        ):
            stack.append(
                (
                    origin_kind,
                    child_id,
                    new_id,
                )
            )

    new_route.nodes = (
        new_nodes
    )

    new_route.root_index = 0

    new_route.p2c = (
        new_p2c
    )

    new_route.c2p = (
        new_c2p
    )

    new_route.processed_smiles = (
        source_route.processed_smiles
    )

    new_route.refresh_metadata()

    new_route.validate_topology(
        validate_atom_map=True
    )

    return (
        new_route,
        source_to_new,
        branch_to_new,
    )


def _infer_cross_reactant_broken_bond(
    outcome: ForwardReactionOutcome,
    product: Chem.Mol,
    *,
    required_route_inks: Sequence[int] = (),
) -> Tuple[
    Tuple[int, int],
    Tuple[int, int],
] | None:
    """
    Infer the single bond formed between distinct input reactants.

    The current curated route format assumes binary reactions with one
    unambiguous cross-component bond.  When that assumption is not satisfied,
    return None and reject that reaction outcome for route construction.
    """

    cross_pairs = []

    for bond in product.GetBonds():
        begin_idx = (
            bond.GetBeginAtomIdx()
        )
        end_idx = (
            bond.GetEndAtomIdx()
        )

        begin_origin = (
            outcome.atom_origins.get(
                begin_idx
            )
        )

        end_origin = (
            outcome.atom_origins.get(
                end_idx
            )
        )

        if (
            begin_origin is None
            or end_origin is None
        ):
            continue

        if (
            int(begin_origin[0])
            == int(end_origin[0])
        ):
            continue

        begin_route_ink = (
            get_atom_int_prop(
                product.GetAtomWithIdx(
                    begin_idx
                ),
                ROUTE_INK,
            )
        )

        end_route_ink = (
            get_atom_int_prop(
                product.GetAtomWithIdx(
                    end_idx
                ),
                ROUTE_INK,
            )
        )

        if (
            begin_route_ink is None
            or end_route_ink is None
        ):
            continue

        pair = tuple(
            sorted(
                (
                    int(
                        begin_route_ink
                    ),
                    int(
                        end_route_ink
                    ),
                )
            )
        )

        if pair not in cross_pairs:
            cross_pairs.append(
                pair
            )

    required = {
        int(x)
        for x in required_route_inks
    }

    if required:
        cross_pairs = [
            pair
            for pair in cross_pairs
            if required.issubset(
                set(pair)
            )
        ]

    if len(cross_pairs) != 1:
        return None

    pair = (
        cross_pairs[0]
    )

    return (
        pair,
        pair,
    )



def _surviving_source_reaction_anchors(
    source_rxn_node: RxnNode,
    reactant_mols: Sequence[Chem.Mol],
) -> Tuple[int, ...]:
    """
    Return source broken-bond ROUTE_INKs that still exist in the current
    reactants.

    For the first reaction above a replaced leaf, the old leaf-side reaction
    center usually disappears while the unchanged sibling-side atom survives.
    Requiring the new cross-reactant bond to contain that surviving lineage
    anchors the replay to the original reaction site.

    At higher ancestor reactions both old reaction-center atoms often survive;
    in that case both are required and the replay stays at exactly the
    original route reaction center.
    """

    if source_rxn_node.broken_bond is None:
        return ()

    try:
        child_pair = (
            source_rxn_node
            .broken_bond[1]
        )

        source_center = {
            int(child_pair[0]),
            int(child_pair[1]),
        }

    except Exception:
        return ()

    present = set()

    for mol in reactant_mols:
        for atom in mol.GetAtoms():
            route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if route_ink is not None:
                present.add(
                    int(route_ink)
                )

    return tuple(
        sorted(
            source_center
            & present
        )
    )

def _replace_product_mol(
    route: SynthesisRoute,
    product_node_id: str,
    product_mol: Chem.Mol,
    product_smiles: str,
) -> None:
    node = route.get_node_by_id(
        product_node_id
    )

    if not node.is_mol:
        raise ValueError(
            "Reaction parent is not "
            f"a MolNode: {product_node_id}."
        )

    node.mol = Chem.Mol(
        product_mol
    )

    node.smi = str(
        product_smiles
    )


def _replay_replacement_path(
    source_route: SynthesisRoute,
    combined_route: SynthesisRoute,
    source_to_new_node_ids: Dict[
        str,
        str,
    ],
    ancestor_reaction_ids: Sequence[
        str
    ],
    *,
    max_products_per_reaction: int,
    max_variants: int,
) -> List[
    SynthesisRoute
]:
    """
    Replay the retained source reactions from the replacement point to root.
    """

    variants = [
        combined_route
    ]

    original_reserved = set(
        _all_route_inks(
            source_route
        )
    )

    for source_rxn_id in (
        ancestor_reaction_ids
    ):
        new_rxn_id = (
            source_to_new_node_ids.get(
                source_rxn_id
            )
        )

        if new_rxn_id is None:
            raise ValueError(
                "Ancestor reaction disappeared "
                "during branch graft: "
                f"{source_rxn_id}."
            )

        next_variants = []
        seen = set()

        for variant in variants:
            rxn_node = (
                variant.get_node_by_id(
                    new_rxn_id
                )
            )

            if not rxn_node.is_rxn:
                raise ValueError(
                    f"{new_rxn_id} is not "
                    "an RxnNode."
                )

            child_ids = (
                variant.get_children_ids(
                    new_rxn_id
                )
            )

            if len(child_ids) != 2:
                # Keep current pipeline aligned with the curated route grammar.
                continue

            reactant_mols = []

            for child_id in (
                child_ids
            ):
                child = (
                    variant.get_node_by_id(
                        child_id
                    )
                )

                if not child.is_mol:
                    raise ValueError(
                        "Reaction child must "
                        "be MolNode: "
                        f"{new_rxn_id} -> "
                        f"{child_id}."
                    )

                reactant_mols.append(
                    child.mol
                )

            outcomes = (
                run_forward_reaction(
                    rxn_node.tpl,
                    reactant_mols,
                    try_all_orders=True,
                    sanitize_products=True,
                    deduplicate=True,
                    max_products=None,
                )
            )

            parent_product_id = (
                variant.get_parent_id(
                    new_rxn_id
                )
            )

            if (
                parent_product_id
                is None
            ):
                raise ValueError(
                    f"{new_rxn_id} has no "
                    "parent product MolNode."
                )

            source_rxn_node = (
                source_route.get_node_by_id(
                    source_rxn_id
                )
            )

            required_anchors = (
                _surviving_source_reaction_anchors(
                    source_rxn_node,
                    reactant_mols,
                )
            )

            n_accepted_products = 0

            for outcome in outcomes:
                reserved = set(
                    original_reserved
                )

                reserved.update(
                    _all_route_inks(
                        variant
                    )
                )

                try:
                    identity = (
                        propagate_product_identity(
                            outcome,
                            reactant_mols,
                            used_route_inks=(
                                reserved
                            ),
                        )
                    )
                except AtomLineageError:
                    # Reject provenance-invalid products without discarding
                    # other valid reaction outcomes for this branch.
                    continue

                broken_bond = (
                    _infer_cross_reactant_broken_bond(
                        outcome,
                        identity.product,
                        required_route_inks=(
                            required_anchors
                        ),
                    )
                )

                if broken_bond is None:
                    continue

                candidate = (
                    SynthesisRoute.from_dict(
                        variant.to_dict()
                    )
                )

                candidate_rxn = (
                    candidate.get_node_by_id(
                        new_rxn_id
                    )
                )

                candidate_rxn.broken_bond = (
                    broken_bond
                )

                _replace_product_mol(
                    candidate,
                    parent_product_id,
                    identity.product,
                    outcome.product_smiles,
                )

                candidate.refresh_metadata()

                signature = (
                    parent_product_id,
                    _identity_smiles(
                        candidate
                        .get_node_by_id(
                            parent_product_id
                        )
                        .mol
                    ),
                )

                if signature in seen:
                    continue

                seen.add(
                    signature
                )

                next_variants.append(
                    candidate
                )

                n_accepted_products += 1

                if (
                    n_accepted_products
                    >= max_products_per_reaction
                ):
                    break

                if (
                    len(next_variants)
                    >= max_variants
                ):
                    break

            if (
                len(next_variants)
                >= max_variants
            ):
                break

        variants = (
            next_variants
        )

        if not variants:
            break

    return variants


def replace_leaf_with_branch(
    route: SynthesisRoute,
    leaf_node_id: str,
    replacement_branch: SynthesisRoute,
    *,
    branch_uid: str | None = None,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[
    ReplacementEditResult
]:
    """
    Replace one source-route leaf MolNode with a standalone synthesis branch.

    The replacement branch may be depth 0, 1, 2, ... .  Its root molecule is
    grafted into the old leaf position while its complete synthesis history is
    retained underneath.

    The source reactions above the replaced leaf are then replayed toward the
    final ligand root.

    Zero outputs are chemically valid: the replacement branch root may not be
    accepted by the retained source reaction template.
    """

    if max_products_per_reaction < 1:
        raise ValueError(
            "max_products_per_reaction "
            "must be >= 1."
        )

    if max_variants < 1:
        raise ValueError(
            "max_variants must be >= 1."
        )

    route.validate_topology(
        validate_atom_map=True
    )

    replacement_branch.validate_topology(
        validate_atom_map=True
    )

    _validate_replacement_target(
        route,
        leaf_node_id,
    )

    ancestor_reaction_ids = (
        _ancestor_reaction_ids_from_leaf(
            route,
            leaf_node_id,
        )
    )

    if not ancestor_reaction_ids:
        raise ValueError(
            "Replacement target has no "
            "ancestor reaction."
        )

    (
        remapped_branch,
        branch_route_ink_map,
    ) = (
        remap_route_identity_namespace(
            replacement_branch,
            used_route_inks=(
                _all_route_inks(
                    route
                )
            ),
        )
    )

    (
        combined,
        source_to_new,
        branch_to_new,
    ) = (
        _splice_branch_at_leaf(
            route,
            leaf_node_id,
            remapped_branch,
        )
    )

    variants = (
        _replay_replacement_path(
            source_route=route,
            combined_route=combined,
            source_to_new_node_ids=(
                source_to_new
            ),
            ancestor_reaction_ids=(
                ancestor_reaction_ids
            ),
            max_products_per_reaction=(
                max_products_per_reaction
            ),
            max_variants=max_variants,
        )
    )

    results = []
    seen_roots = set()

    for variant in variants:
        variant.processed_smiles = (
            variant.get_root_smi()
        )

        variant.refresh_metadata()

        variant.validate_topology(
            validate_atom_map=True
        )

        root_signature = (
            _identity_smiles(
                variant.get_root_mol()
            )
        )

        if root_signature in (
            seen_roots
        ):
            continue

        seen_roots.add(
            root_signature
        )

        results.append(
            ReplacementEditResult(
                route=variant,
                replaced_leaf_node_id=(
                    leaf_node_id
                ),
                source_to_new_node_ids=dict(
                    source_to_new
                ),
                branch_to_new_node_ids=dict(
                    branch_to_new
                ),
                branch_route_ink_map=dict(
                    branch_route_ink_map
                ),
                branch_uid=branch_uid,
            )
        )

    return results


def replace_subtree_with_branch(
    route: SynthesisRoute,
    target_node_id: str,
    replacement_branch: SynthesisRoute,
    *,
    branch_uid: str | None = None,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[
    ReplacementEditResult
]:
    """
    Replace an arbitrary non-root MolNode subtree with a standalone branch.

    This is the generalized REPLACEMENT needed for reversible trajectory
    SWAP actions. The normal forward dataset operation can continue to use
    `replace_leaf_with_branch`; this function additionally permits a non-leaf
    branch root to be replaced as one complete subtree.
    """

    if max_products_per_reaction < 1:
        raise ValueError(
            "max_products_per_reaction must be >= 1."
        )

    if max_variants < 1:
        raise ValueError(
            "max_variants must be >= 1."
        )

    route.validate_topology(
        validate_atom_map=True
    )

    replacement_branch.validate_topology(
        validate_atom_map=True
    )

    target = route.get_node_by_id(
        str(
            target_node_id
        )
    )

    if not target.is_mol:
        raise ValueError(
            "Subtree replacement target must be a MolNode: "
            f"{target_node_id}."
        )

    if (
        str(
            target_node_id
        )
        == route.get_root_id()
    ):
        raise ValueError(
            "Route root cannot be replaced by subtree replacement."
        )

    ancestor_reaction_ids = (
        _ancestor_reaction_ids_from_leaf(
            route,
            str(
                target_node_id
            ),
        )
    )

    if not ancestor_reaction_ids:
        raise ValueError(
            "Subtree replacement target has no ancestor reaction."
        )

    (
        remapped_branch,
        branch_route_ink_map,
    ) = (
        remap_route_identity_namespace(
            replacement_branch,
            used_route_inks=(
                _all_route_inks(
                    route
                )
            ),
        )
    )

    (
        combined,
        source_to_new,
        branch_to_new,
    ) = (
        _splice_branch_at_leaf(
            route,
            str(
                target_node_id
            ),
            remapped_branch,
        )
    )

    variants = (
        _replay_replacement_path(
            source_route=route,
            combined_route=combined,
            source_to_new_node_ids=(
                source_to_new
            ),
            ancestor_reaction_ids=(
                ancestor_reaction_ids
            ),
            max_products_per_reaction=(
                max_products_per_reaction
            ),
            max_variants=(
                max_variants
            ),
        )
    )

    results = []
    seen_roots = set()

    for variant in variants:

        variant.processed_smiles = (
            variant.get_root_smi()
        )

        variant.refresh_metadata()

        variant.validate_topology(
            validate_atom_map=True
        )

        root_signature = (
            _identity_smiles(
                variant.get_root_mol()
            )
        )

        if root_signature in seen_roots:
            continue

        seen_roots.add(
            root_signature
        )

        results.append(
            ReplacementEditResult(
                route=(
                    variant
                ),
                replaced_leaf_node_id=(
                    str(
                        target_node_id
                    )
                ),
                source_to_new_node_ids=dict(
                    source_to_new
                ),
                branch_to_new_node_ids=dict(
                    branch_to_new
                ),
                branch_route_ink_map=dict(
                    branch_route_ink_map
                ),
                branch_uid=(
                    branch_uid
                ),
            )
        )

    return results


__all__ = [
    "ReplacementEditResult",
    "replace_leaf_with_branch",
    "replace_subtree_with_branch",
]
