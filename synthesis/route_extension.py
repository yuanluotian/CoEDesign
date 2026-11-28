from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

from .chemical_identity import without_stereochemistry

from rdkit import Chem

from .edit_identity import AtomLineageError, propagate_product_identity
from .reaction_ops import ForwardReactionOutcome, run_forward_reaction
from .route import (
    ROUTE_INK,
    MolNode,
    RxnNode,
    SynthesisRoute,
    get_atom_int_prop,
)
from .route_edit import root_atom_indices_to_route_inks
from .route_graft import remap_route_identity_namespace


@dataclass
class ExtensionEditResult:
    """
    One successful route-aware EXTENSION edit.

    EXTENSION creates a NEW reaction above the current ligand root:

        new ligand
            |
        new reaction
         /        \
    old route   extension branch

    The complete source synthesis route and the complete extension branch
    are both retained underneath the new root.
    """

    route: SynthesisRoute

    selected_root_atom_indices: Tuple[int, ...]
    selected_source_route_inks: Tuple[int, ...]

    extension_template: str
    extension_broken_bond: Tuple[
        Tuple[int, int],
        Tuple[int, int],
    ]

    source_to_new_node_ids: Dict[str, str]
    branch_to_new_node_ids: Dict[str, str]
    branch_route_ink_map: Dict[int, int]

    branch_uid: str | None = None


def _all_route_inks(
    route: SynthesisRoute,
) -> Tuple[int, ...]:
    values = []

    for node in route.iter_mol_nodes():
        for atom in node.GetAtoms():
            value = get_atom_int_prop(
                atom,
                ROUTE_INK,
            )

            if value is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} "
                    "is missing ROUTE_INK."
                )

            value = int(value)

            if value not in values:
                values.append(
                    value
                )

    return tuple(values)


def _identity_smiles(
    mol: Chem.Mol,
) -> str:
    """
    Canonical SMILES with ROUTE_INK temporarily used as atom-map labels.

    This gives deterministic identity-aware deduplication of products that
    may have the same chemistry but different atom provenance.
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
                "product atom missing ROUTE_INK."
            )

        atom.SetAtomMapNum(
            int(route_ink)
        )

    Chem.RemoveStereochemistry(tmp)
    return Chem.MolToSmiles(
        tmp,
        canonical=True,
        isomericSmiles=True,
    )


def _infer_extension_broken_bond(
    outcome: ForwardReactionOutcome,
    product: Chem.Mol,
    *,
    source_route_inks: Sequence[int],
    branch_route_inks: Sequence[int],
    selected_source_route_inks: Sequence[int],
) -> Tuple[
    Tuple[int, int],
    Tuple[int, int],
] | None:
    """
    Identify the newly formed source-root <-> branch-root bond.

    A valid EXTENSION product must contain exactly one unambiguous
    cross-input bond whose SOURCE-side endpoint belongs to the selected
    root edit site.

    This is stronger than merely checking "a bond was formed between the
    two reactants": it prevents generic SMARTS templates from attaching the
    new branch at unrelated positions elsewhere on the ligand.
    """

    source_set = {
        int(x)
        for x in source_route_inks
    }

    branch_set = {
        int(x)
        for x in branch_route_inks
    }

    selected_set = {
        int(x)
        for x in selected_source_route_inks
    }

    if not selected_set:
        raise ValueError(
            "EXTENSION requires at least one selected source ROUTE_INK."
        )

    cross_pairs = []

    for bond in product.GetBonds():
        begin_atom = product.GetAtomWithIdx(
            bond.GetBeginAtomIdx()
        )

        end_atom = product.GetAtomWithIdx(
            bond.GetEndAtomIdx()
        )

        begin_ink = get_atom_int_prop(
            begin_atom,
            ROUTE_INK,
        )

        end_ink = get_atom_int_prop(
            end_atom,
            ROUTE_INK,
        )

        if (
            begin_ink is None
            or end_ink is None
        ):
            continue

        begin_ink = int(begin_ink)
        end_ink = int(end_ink)

        begin_is_source = (
            begin_ink in source_set
        )
        end_is_source = (
            end_ink in source_set
        )

        begin_is_branch = (
            begin_ink in branch_set
        )
        end_is_branch = (
            end_ink in branch_set
        )

        if (
            begin_is_source
            and end_is_branch
        ):
            source_ink = begin_ink
            branch_ink = end_ink

        elif (
            end_is_source
            and begin_is_branch
        ):
            source_ink = end_ink
            branch_ink = begin_ink

        else:
            continue

        if (
            source_ink
            not in selected_set
        ):
            continue

        pair = (
            int(source_ink),
            int(branch_ink),
        )

        if pair not in cross_pairs:
            cross_pairs.append(
                pair
            )

    if len(cross_pairs) != 1:
        return None

    pair = cross_pairs[0]

    # Current route convention stores the same route-level bond pair twice:
    # product-side and child-side.
    return (
        pair,
        pair,
    )


def _copy_subroute_into(
    *,
    source_route: SynthesisRoute,
    new_nodes: list,
    new_p2c: dict,
    new_c2p: dict,
    new_parent_id: str,
) -> Dict[str, str]:
    """
    Copy a complete SynthesisRoute underneath `new_parent_id`.

    Nodes are reindexed densely into the destination route.
    """

    old_to_new: Dict[
        str,
        str,
    ] = {}

    stack = [
        (
            source_route.get_root_id(),
            new_parent_id,
        )
    ]

    while stack:
        (
            old_node_id,
            parent_new_id,
        ) = stack.pop()

        old_node = (
            source_route.get_node_by_id(
                old_node_id
            )
        )

        new_node = old_node.copy(
            len(new_nodes)
        )

        new_node_id = (
            new_node.get_id()
        )

        new_nodes.append(
            new_node
        )

        new_p2c[
            new_node_id
        ] = []

        new_c2p[
            new_node_id
        ] = parent_new_id

        new_p2c[
            parent_new_id
        ].append(
            new_node_id
        )

        old_to_new[
            old_node_id
        ] = new_node_id

        child_ids = (
            source_route.get_children_ids(
                old_node_id
            )
        )

        for child_id in reversed(
            child_ids
        ):
            stack.append(
                (
                    child_id,
                    new_node_id,
                )
            )

    return old_to_new


def _build_extended_route(
    *,
    source_route: SynthesisRoute,
    branch: SynthesisRoute,
    product_mol: Chem.Mol,
    product_smiles: str,
    extension_template: str,
    broken_bond,
) -> Tuple[
    SynthesisRoute,
    Dict[str, str],
    Dict[str, str],
]:
    """
    Construct:

        new product root
              |
        extension RxnNode
           /       \
      source root  branch root
    """

    new_route = SynthesisRoute()

    new_nodes = []
    new_p2c = {}
    new_c2p = {}

    # New final ligand.
    new_root = MolNode.init_from(
        product_smiles,
        Chem.Mol(
            product_mol
        ),
        0,
    )

    new_nodes.append(
        new_root
    )

    new_root_id = (
        new_root.get_id()
    )

    new_p2c[
        new_root_id
    ] = []

    new_c2p[
        new_root_id
    ] = None

    # New synthetic step introduced by EXTENSION.
    extension_rxn = RxnNode.init_from(
        extension_template,
        1,
        broken_bond,
    )

    new_nodes.append(
        extension_rxn
    )

    extension_rxn_id = (
        extension_rxn.get_id()
    )

    new_p2c[
        extension_rxn_id
    ] = []

    new_c2p[
        extension_rxn_id
    ] = new_root_id

    new_p2c[
        new_root_id
    ].append(
        extension_rxn_id
    )

    source_to_new = (
        _copy_subroute_into(
            source_route=source_route,
            new_nodes=new_nodes,
            new_p2c=new_p2c,
            new_c2p=new_c2p,
            new_parent_id=extension_rxn_id,
        )
    )

    branch_to_new = (
        _copy_subroute_into(
            source_route=branch,
            new_nodes=new_nodes,
            new_p2c=new_p2c,
            new_c2p=new_c2p,
            new_parent_id=extension_rxn_id,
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
        product_smiles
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


def extend_route_with_branch(
    route: SynthesisRoute,
    selected_source_route_inks: Sequence[int],
    extension_branch: SynthesisRoute,
    forward_template: str,
    *,
    branch_uid: str | None = None,
    max_products: int = 16,
) -> List[
    ExtensionEditResult
]:
    """
    Add a standalone synthesis branch to the CURRENT final ligand root.

    Parameters
    ----------
    route
        Existing ligand synthesis route.

    selected_source_route_inks
        ROUTE_INK lineage(s) defining the desired attachment site on the
        current ligand root.

    extension_branch
        Standalone synthesis route whose ROOT molecule is the second
        precursor of the new extension reaction. Depth 0/1/2/... are all
        supported.

    forward_template
        Forward reaction SMARTS: precursors >> product(s).

    Returns
    -------
    list[ExtensionEditResult]

        Zero outputs means the proposed branch/template combination either:
          - does not react,
          - reacts only away from the selected ligand site,
          - or does not yield one unambiguous source<->branch joining bond.
    """

    if max_products < 1:
        raise ValueError(
            "max_products must be >= 1."
        )

    route.validate_topology(
        validate_atom_map=True
    )

    extension_branch.validate_topology(
        validate_atom_map=True
    )

    root_route_inks = set(
        _all_route_inks(
            route
        )
    )

    selected = tuple(
        dict.fromkeys(
            int(x)
            for x in selected_source_route_inks
        )
    )

    if not selected:
        raise ValueError(
            "At least one selected source ROUTE_INK is required."
        )

    if not set(selected).issubset(
        root_route_inks
    ):
        missing = sorted(
            set(selected)
            - root_route_inks
        )

        raise ValueError(
            "Selected EXTENSION ROUTE_INK(s) "
            f"not present in source route: {missing}"
        )

    # Independent library branches have branch-local ROUTE_INK namespaces.
    remapped_branch, branch_route_ink_map = (
        remap_route_identity_namespace(
            extension_branch,
            used_route_inks=(
                root_route_inks
            ),
        )
    )

    source_root_mol = (
        route.get_root_mol()
    )

    branch_root_mol = (
        remapped_branch
        .get_root_mol()
    )

    source_inks = set(
        int(
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )
        for atom
        in source_root_mol.GetAtoms()
    )

    branch_inks = set(
        int(
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )
        for atom
        in branch_root_mol.GetAtoms()
    )

    outcomes = run_forward_reaction(
        forward_template,
        [
            source_root_mol,
            branch_root_mol,
        ],
        try_all_orders=True,
        sanitize_products=True,
        deduplicate=True,
        max_products=None,
    )

    results = []
    seen = set()

    for outcome in outcomes:

        reserved = set(
            root_route_inks
        )

        reserved.update(
            _all_route_inks(
                remapped_branch
            )
        )

        try:
            identity = (
                propagate_product_identity(
                    outcome,
                    [
                        source_root_mol,
                        branch_root_mol,
                    ],
                    used_route_inks=(
                        reserved
                    ),
                )
            )
        except AtomLineageError:
            # Reject provenance-invalid products without discarding other
            # valid reaction outcomes for this template/branch pair.
            continue

        broken_bond = (
            _infer_extension_broken_bond(
                outcome,
                identity.product,
                source_route_inks=(
                    source_inks
                ),
                branch_route_inks=(
                    branch_inks
                ),
                selected_source_route_inks=(
                    selected
                ),
            )
        )

        if broken_bond is None:
            continue

        signature = (
            _identity_smiles(
                identity.product
            )
        )

        if signature in seen:
            continue

        seen.add(
            signature
        )

        (
            new_route,
            source_to_new,
            branch_to_new,
        ) = (
            _build_extended_route(
                source_route=route,
                branch=remapped_branch,
                product_mol=(
                    identity.product
                ),
                product_smiles=(
                    outcome.product_smiles
                ),
                extension_template=(
                    forward_template
                ),
                broken_bond=(
                    broken_bond
                ),
            )
        )

        results.append(
            ExtensionEditResult(
                route=new_route,
                selected_root_atom_indices=(),
                selected_source_route_inks=(
                    selected
                ),
                extension_template=(
                    forward_template
                ),
                extension_broken_bond=(
                    broken_bond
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

        if len(results) >= max_products:
            break

    return results


def extend_at_site(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    extension_branch: SynthesisRoute,
    forward_template: str,
    *,
    branch_uid: str | None = None,
    max_products: int = 16,
) -> List[
    ExtensionEditResult
]:
    """
    Root-atom-index wrapper for EXTENSION.
    """

    normalized_indices = tuple(
        dict.fromkeys(
            int(x)
            for x in atom_indices
        )
    )

    route_inks = (
        root_atom_indices_to_route_inks(
            route,
            normalized_indices,
        )
    )

    results = (
        extend_route_with_branch(
            route,
            route_inks,
            extension_branch,
            forward_template,
            branch_uid=branch_uid,
            max_products=max_products,
        )
    )

    for result in results:
        result.selected_root_atom_indices = (
            normalized_indices
        )

    return results


__all__ = [
    "ExtensionEditResult",
    "extend_route_with_branch",
    "extend_at_site",
]
