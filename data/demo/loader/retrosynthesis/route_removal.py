from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

from rdkit import Chem

from .edit_identity import AtomLineageError, propagate_product_identity
from .reaction_ops import run_forward_reaction
from .stereo_transfer import restore_conserved_tetrahedral_stereo
from .route import (
    ROUTE_INK,
    MolNode,
    RxnNode,
    SynthesisRoute,
    get_atom_int_prop,
)


@dataclass
class RemovalEditResult:
    """
    One successful REMOVAL edit.

    Node ids in the provenance fields refer to the SOURCE route.
    `source_to_new_node_ids` records ids that survive into the new route.
    """

    route: SynthesisRoute

    removed_node_id: str
    removed_reaction_node_id: str
    replaced_product_node_id: str
    promoted_sibling_node_id: str

    source_to_new_node_ids: Dict[str, str]


def _all_route_inks(
    route: SynthesisRoute,
) -> Tuple[int, ...]:
    values = []

    for node in route.iter_mol_nodes():
        for atom in node.GetAtoms():
            route_ink = get_atom_int_prop(
                atom,
                ROUTE_INK,
            )

            if route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom {atom.GetIdx()} "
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
    Canonical mapped SMILES using ROUTE_INK only for deterministic
    identity-aware deduplication of reaction outcomes.
    """

    tmp = Chem.Mol(
        mol
    )

    for atom in tmp.GetAtoms():
        route_ink = get_atom_int_prop(
            atom,
            ROUTE_INK,
        )

        if route_ink is None:
            raise ValueError(
                "Cannot build identity signature: "
                "atom is missing ROUTE_INK."
            )

        atom.SetAtomMapNum(
            int(route_ink)
        )

    return Chem.MolToSmiles(
        tmp,
        canonical=True,
        isomericSmiles=True,
    )


def _ancestor_reaction_ids_above_product(
    route: SynthesisRoute,
    product_node_id: str,
) -> Tuple[str, ...]:
    """
    Return ancestor RxnNodes from nearest-to-farthest (toward the root).

    `product_node_id` itself is a MolNode whose own child reaction is the
    reaction being removed. Only reactions ABOVE that product need to be
    replayed.
    """

    product_node = route.get_node_by_id(
        product_node_id
    )

    if not product_node.is_mol:
        raise ValueError(
            "product_node_id must identify a MolNode: "
            f"{product_node_id}."
        )

    reaction_ids = []
    current_mol_id = (
        product_node_id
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
                "Expected an RxnNode above MolNode "
                f"{current_mol_id}, found {parent_rxn_id}."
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
                f"Reaction {parent_rxn_id} has no parent MolNode."
            )

        parent_mol = (
            route.get_node_by_id(
                parent_mol_id
            )
        )

        if not parent_mol.is_mol:
            raise ValueError(
                "Expected MolNode above reaction "
                f"{parent_rxn_id}, found {parent_mol_id}."
            )

        current_mol_id = (
            parent_mol_id
        )

    return tuple(
        reaction_ids
    )


def _validate_removal_site(
    route: SynthesisRoute,
    removal_node_id: str,
) -> Tuple[str, str, str]:
    """
    Validate one removal MolNode and return:

        removed_reaction_id,
        replaced_product_id,
        promoted_sibling_id
    """

    node = route.get_node_by_id(
        removal_node_id
    )

    if not node.is_mol:
        raise ValueError(
            "REMOVAL target must be a MolNode: "
            f"{removal_node_id}."
        )

    if removal_node_id == route.get_root_id():
        raise ValueError(
            "Route root cannot be removed."
        )

    removed_reaction_id = (
        route.get_parent_id(
            removal_node_id
        )
    )

    if removed_reaction_id is None:
        raise ValueError(
            f"{removal_node_id} has no parent reaction."
        )

    removed_reaction = (
        route.get_node_by_id(
            removed_reaction_id
        )
    )

    if not removed_reaction.is_rxn:
        raise ValueError(
            "REMOVAL target parent must be an RxnNode: "
            f"{removed_reaction_id}."
        )

    reactant_ids = (
        route.get_children_ids(
            removed_reaction_id
        )
    )

    # Current curated retrosynthesis routes are binary.
    if len(reactant_ids) != 2:
        raise ValueError(
            "REMOVAL currently requires a binary reaction; "
            f"{removed_reaction_id} has {len(reactant_ids)} children."
        )

    sibling_ids = [
        child_id
        for child_id in reactant_ids
        if child_id != removal_node_id
    ]

    if len(sibling_ids) != 1:
        raise ValueError(
            "Could not identify exactly one sibling for "
            f"{removal_node_id}."
        )

    promoted_sibling_id = (
        sibling_ids[0]
    )

    sibling = route.get_node_by_id(
        promoted_sibling_id
    )

    if not sibling.is_mol:
        raise ValueError(
            "REMOVAL sibling must be a MolNode: "
            f"{promoted_sibling_id}."
        )

    replaced_product_id = (
        route.get_parent_id(
            removed_reaction_id
        )
    )

    if replaced_product_id is None:
        raise ValueError(
            f"{removed_reaction_id} has no parent product MolNode."
        )

    product_node = (
        route.get_node_by_id(
            replaced_product_id
        )
    )

    if not product_node.is_mol:
        raise ValueError(
            "Reaction parent must be a MolNode: "
            f"{replaced_product_id}."
        )

    return (
        removed_reaction_id,
        replaced_product_id,
        promoted_sibling_id,
    )


def _splice_promoted_subtree(
    source_route: SynthesisRoute,
    replaced_product_node_id: str,
    promoted_sibling_node_id: str,
) -> Tuple[
    SynthesisRoute,
    Dict[str, str],
]:
    """
    Copy a source route while replacing one product-rooted subtree with the
    sibling subtree that survives REMOVAL.

    Atom ROUTE_INK values are preserved. Nodes are reindexed densely so the
    SynthesisRoute node-id/index invariant remains valid.
    """

    new_route = SynthesisRoute()

    new_nodes = []
    new_p2c = {}
    new_c2p = {}

    source_to_new = {}

    # DFS preorder.  When traversal reaches the product that should disappear,
    # jump directly to the promoted sibling subtree.
    stack = [
        (
            source_route.get_root_id(),
            None,
        )
    ]

    while stack:
        (
            requested_source_id,
            new_parent_id,
        ) = stack.pop()

        actual_source_id = (
            promoted_sibling_node_id
            if (
                requested_source_id
                == replaced_product_node_id
            )
            else requested_source_id
        )

        source_node = (
            source_route.get_node_by_id(
                actual_source_id
            )
        )

        new_node = source_node.copy(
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

        source_to_new[
            actual_source_id
        ] = (
            new_id
        )

        if new_parent_id is not None:
            new_p2c[
                new_parent_id
            ].append(
                new_id
            )

        child_ids = (
            source_route.get_children_ids(
                actual_source_id
            )
        )

        # reverse for deterministic DFS preorder
        for child_id in reversed(
            child_ids
        ):
            stack.append(
                (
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
    )


def _broken_bond_is_compatible(
    rxn_node: RxnNode,
    product_mol: Chem.Mol,
    reactant_mols: Sequence[Chem.Mol],
) -> bool:
    """
    Check whether preserved ROUTE_INK-based broken_bond metadata still refers
    to atoms present after the edited reaction is replayed.

    Current curated routes store:
        ((product_a, product_b), (child_a, child_b))

    and both pairs are expressed in ROUTE_INK space.
    """

    if rxn_node.broken_bond is None:
        return True

    try:
        (
            product_pair,
            child_pair,
        ) = rxn_node.broken_bond

        if (
            len(product_pair) != 2
            or len(child_pair) != 2
        ):
            return False

        product_inks = {
            int(
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )
            for atom
            in product_mol.GetAtoms()
        }

        child_inks = set()

        for mol in reactant_mols:
            for atom in mol.GetAtoms():
                value = get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )

                if value is None:
                    return False

                child_inks.add(
                    int(value)
                )

        return (
            all(
                int(x)
                in product_inks
                for x in product_pair
            )
            and all(
                int(x)
                in child_inks
                for x in child_pair
            )
        )

    except Exception:
        return False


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
            "Reaction parent is not a MolNode: "
            f"{product_node_id}."
        )

    node.mol = Chem.Mol(
        product_mol
    )

    node.smi = str(
        product_smiles
    )


def _replay_ancestor_reactions(
    source_route: SynthesisRoute,
    spliced_route: SynthesisRoute,
    source_to_new_node_ids: Dict[str, str],
    ancestor_reaction_ids: Sequence[str],
    *,
    max_products_per_reaction: int,
    max_variants: int,
) -> List[SynthesisRoute]:
    """
    Re-run affected ancestor reactions from the splice point toward the root.

    Multiple chemically distinct reaction products are retained as separate
    route variants, subject to deterministic caps.
    """

    variants = [
        spliced_route
    ]

    # Reserve the entire original route namespace, including lineages removed
    # by this edit.  New lineages therefore never reuse an old identifier.
    source_reserved_route_inks = (
        _all_route_inks(
            source_route
        )
    )

    for source_rxn_id in (
        ancestor_reaction_ids
    ):
        if (
            source_rxn_id
            not in source_to_new_node_ids
        ):
            raise ValueError(
                "Ancestor reaction disappeared unexpectedly during splice: "
                f"{source_rxn_id}."
            )

        new_rxn_id = (
            source_to_new_node_ids[
                source_rxn_id
            ]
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
                    f"{new_rxn_id} is not an RxnNode."
                )

            child_ids = (
                variant.get_children_ids(
                    new_rxn_id
                )
            )

            reactant_mols = []

            for child_id in child_ids:
                child = (
                    variant.get_node_by_id(
                        child_id
                    )
                )

                if not child.is_mol:
                    raise ValueError(
                        "Reaction child must be a MolNode: "
                        f"{new_rxn_id} -> {child_id}."
                    )

                reactant_mols.append(
                    child.mol
                )

            outcomes = run_forward_reaction(
                rxn_node.tpl,
                reactant_mols,
                try_all_orders=True,
                sanitize_products=True,
                deduplicate=True,
                max_products=(
                    max_products_per_reaction
                ),
            )

            parent_product_id = (
                variant.get_parent_id(
                    new_rxn_id
                )
            )

            if parent_product_id is None:
                raise ValueError(
                    f"{new_rxn_id} has no parent product MolNode."
                )

            for outcome in outcomes:
                current_reserved = set(
                    source_reserved_route_inks
                )

                current_reserved.update(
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
                                current_reserved
                            ),
                        )
                    )
                except AtomLineageError:
                    # The reaction product claims that one persistent atom
                    # lineage changed chemical element.  Reject only this
                    # provenance-invalid outcome and keep testing alternatives.
                    continue

                source_parent_product_id = (
                    source_route.get_parent_id(
                        source_rxn_id
                    )
                )

                if source_parent_product_id is None:
                    raise ValueError(
                        f"{source_rxn_id} has no source parent product."
                    )

                source_parent_product = (
                    source_route.get_node_by_id(
                        source_parent_product_id
                    )
                )

                stereo = (
                    restore_conserved_tetrahedral_stereo(
                        source_parent_product.mol,
                        identity.product,
                    )
                )

                restored_product = (
                    stereo.product
                )

                restored_product_smiles = (
                    Chem.MolToSmiles(
                        restored_product,
                        canonical=True,
                        isomericSmiles=True,
                    )
                )

                if not _broken_bond_is_compatible(
                    rxn_node,
                    restored_product,
                    reactant_mols,
                ):
                    continue

                candidate = (
                    SynthesisRoute.from_dict(
                        variant.to_dict()
                    )
                )

                _replace_product_mol(
                    candidate,
                    parent_product_id,
                    restored_product,
                    restored_product_smiles,
                )

                # No graph topology changes here, but atom_map_info must match
                # the newly generated parent molecule before the next replay.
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


def remove_at_node(
    route: SynthesisRoute,
    removal_node_id: str,
    *,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
) -> List[RemovalEditResult]:
    """
    Perform one route-aware REMOVAL operation at a specific MolNode.

    Semantics
    ---------
    Suppose a reaction is:

        product
           |
          rxn
         /   \
      remove sibling

    REMOVAL deletes that reaction and the selected reactant branch, promotes
    the sibling subtree into the old product position, and then replays every
    affected ancestor reaction toward the final root.

    A removal can legitimately yield zero outputs when an ancestor reaction
    template no longer accepts the edited intermediate.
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

    (
        removed_reaction_id,
        replaced_product_id,
        promoted_sibling_id,
    ) = _validate_removal_site(
        route,
        removal_node_id,
    )

    ancestor_reaction_ids = (
        _ancestor_reaction_ids_above_product(
            route,
            replaced_product_id,
        )
    )

    (
        spliced,
        source_to_new,
    ) = _splice_promoted_subtree(
        route,
        replaced_product_id,
        promoted_sibling_id,
    )

    variants = (
        _replay_ancestor_reactions(
            source_route=route,
            spliced_route=spliced,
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

    # If the removed reaction belonged directly to the route root there are
    # no ancestor reactions to replay; the promoted sibling route is already
    # the final edited route.
    if not ancestor_reaction_ids:
        variants = [
            spliced
        ]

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
            RemovalEditResult(
                route=variant,
                removed_node_id=(
                    removal_node_id
                ),
                removed_reaction_node_id=(
                    removed_reaction_id
                ),
                replaced_product_node_id=(
                    replaced_product_id
                ),
                promoted_sibling_node_id=(
                    promoted_sibling_id
                ),
                source_to_new_node_ids=dict(
                    source_to_new
                ),
            )
        )

    return results


def remove_at_site(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    *,
    max_products_per_reaction: int = 8,
    max_variants_per_node: int = 32,
) -> List[RemovalEditResult]:
    """
    Perform REMOVAL over all route candidates associated with a root-ligand
    atom site.
    """

    candidate_ids = (
        route.locate_nodes_in_route_for_removal(
            atom_indices
        )
    )

    results = []

    for candidate_id in candidate_ids:
        results.extend(
            remove_at_node(
                route,
                candidate_id,
                max_products_per_reaction=(
                    max_products_per_reaction
                ),
                max_variants=(
                    max_variants_per_node
                ),
            )
        )

    return results


__all__ = [
    "RemovalEditResult",
    "remove_at_node",
    "remove_at_site",
]
