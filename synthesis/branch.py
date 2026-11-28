# /data/coedesign/dataset_curation/src/retrosynthesis/branch.py

from __future__ import annotations

import hashlib
from typing import Dict

from .chemical_identity import without_stereochemistry

from rdkit import Chem

from .route import (
    MOL_INK,
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
    set_atom_prop,
)


# ============================================================
# Chemical canonicalization
# ============================================================

def canonicalize_smiles(
    smiles: str,
) -> str:
    """
    Return a deterministic canonical chemical identity.

    Rules
    -----
    - remove atom-map numbers;
    - remove isotope labels used by route bookkeeping;
    - preserve formal charge;
    - ignore stereochemistry;
    - canonicalize disconnected components independently;
    - sort disconnected components deterministically.

    This representation is used for:

        - branch root grouping;
        - branch signatures;
        - branch-library deduplication.
    """

    if not smiles:
        raise ValueError(
            "SMILES cannot be empty."
        )

    mol = Chem.MolFromSmiles(
        smiles
    )

    if mol is None:
        raise ValueError(
            f"Cannot canonicalize SMILES: "
            f"{smiles}"
        )

    mol = Chem.Mol(
        mol
    )

    for atom in (
        mol.GetAtoms()
    ):

        atom.SetAtomMapNum(
            0
        )

        atom.SetIsotope(
            0
        )

    Chem.RemoveStereochemistry(mol)
    canonical = (
        Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )
    )

    # Make disconnected-component ordering explicitly deterministic.
    return ".".join(
        sorted(
            canonical.split(".")
        )
    )


def canonicalize_template_text(
    template: str | None,
) -> str:
    """
    Normalize reaction-template text for deterministic branch signatures.

    Only whitespace is removed.

    The actual chemical template semantics are NOT modified here.
    """

    if template is None:
        return ""

    return "".join(
        str(template).split()
    )


# ============================================================
# Subtree / route statistics
# ============================================================

def count_reaction_steps_from_node(
    route: SynthesisRoute,
    root_id: str,
) -> int:
    """
    Return the maximum number of RxnNodes on any path from root_id
    to a descendant leaf.

    Parameters
    ----------
    route:
        Source synthesis route.

    root_id:
        MolNode or RxnNode ID from which counting begins.
    """

    # Validate ID early.
    route.get_node_by_id(
        root_id
    )

    def rec(
        node_id: str,
        n_rxn: int,
    ) -> int:

        node = (
            route.get_node_by_id(
                node_id
            )
        )

        if node.is_rxn:
            n_rxn += 1

        children = (
            route.p2c.get(
                node_id,
                [],
            )
        )

        if not children:
            return n_rxn

        return max(
            rec(
                child_id,
                n_rxn,
            )
            for child_id
            in children
        )

    return rec(
        root_id,
        0,
    )


def count_reaction_steps(
    route: SynthesisRoute,
) -> int:
    """
    Return the maximum number of reaction steps from the route root
    to any leaf.
    """

    return (
        count_reaction_steps_from_node(
            route,
            route.get_root_id(),
        )
    )


# ============================================================
# Branch atom-identity rebuilding
# ============================================================

def rebuild_route_atom_identity(
    branch: SynthesisRoute,
) -> Dict[int, int]:
    """
    Rebuild branch-local atom identity.

    The extracted subtree initially inherits ROUTE_INK values from the
    original source route. Those identifiers are source-route-specific and
    therefore must not remain in the standalone branch.

    This function remaps:

        old source ROUTE_INK
            ->
        compact branch-local ROUTE_INK

    Important invariant
    -------------------
    If two atoms in different MolNodes shared the same old ROUTE_INK,
    they receive the same new ROUTE_INK.

    Therefore atom lineage inside the branch is preserved.

    MOL_INK
    -------
    MOL_INK is reset independently within each MolNode:

        MOL_INK = atom_idx + 1

    RxnNode.broken_bond
    -------------------
    broken_bond already uses ROUTE_INK in the current retrosynthesis
    pipeline, so the exact same old->new mapping is applied.

    Returns
    -------
    dict
        Mapping:

            old ROUTE_INK -> new branch-local ROUTE_INK
    """

    if not branch.nodes:
        raise ValueError(
            "Cannot rebuild atom identity "
            "for an empty branch."
        )

    old_to_new: Dict[
        int,
        int,
    ] = {}

    next_route_ink = 1

    # --------------------------------------------------------
    # 1. Remap atom ROUTE_INK and reset MOL_INK
    # --------------------------------------------------------

    for node in (
        branch.nodes
    ):

        if not node.is_mol:
            continue

        for atom in (
            node.GetAtoms()
        ):

            old_route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if old_route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} is missing "
                    f"{ROUTE_INK}."
                )

            if (
                old_route_ink
                not in old_to_new
            ):

                old_to_new[
                    old_route_ink
                ] = next_route_ink

                next_route_ink += 1

            new_route_ink = (
                old_to_new[
                    old_route_ink
                ]
            )

            set_atom_prop(
                atom,
                ROUTE_INK,
                new_route_ink,
            )

            set_atom_prop(
                atom,
                MOL_INK,
                atom.GetIdx() + 1,
            )

    # --------------------------------------------------------
    # 2. Remap RxnNode.broken_bond
    # --------------------------------------------------------

    for node in (
        branch.nodes
    ):

        if not node.is_rxn:
            continue

        if node.broken_bond is None:
            raise ValueError(
                f"{node.get_id()} "
                "is missing broken_bond."
            )

        try:

            (
                (a0, a1),
                (a2, a3),
            ) = node.broken_bond

        except Exception as exc:

            raise ValueError(
                f"Invalid broken_bond format "
                f"for {node.get_id()}: "
                f"{node.broken_bond}"
            ) from exc

        old_values = [
            int(a0),
            int(a1),
            int(a2),
            int(a3),
        ]

        missing = [
            route_ink
            for route_ink
            in old_values
            if route_ink
            not in old_to_new
        ]

        if missing:
            raise ValueError(
                f"{node.get_id()} broken_bond "
                "references ROUTE_INK values "
                "absent from the extracted branch: "
                f"{missing}"
            )

        node.broken_bond = (
            (
                old_to_new[
                    int(a0)
                ],
                old_to_new[
                    int(a1)
                ],
            ),
            (
                old_to_new[
                    int(a2)
                ],
                old_to_new[
                    int(a3)
                ],
            ),
        )

    # --------------------------------------------------------
    # 3. Rebuild atom_map_info
    # --------------------------------------------------------

    branch.rebuild_atom_map_info(
        require_complete=True
    )

    return old_to_new


# ============================================================
# Branch extraction
# ============================================================

def extract_branch(
    source_route: SynthesisRoute,
    source_root_id: str,
) -> SynthesisRoute:
    """
    Extract one MolNode-rooted subtree and convert it into an independent
    SynthesisRoute.

    Example
    -------

    Original route:

        MOL_0
          |
        RXN_1
        /   \\
     MOL_2  MOL_3
       |
     RXN_4
     /   \\
  MOL_5  MOL_6

    extract_branch(
        route,
        "MOL_2",
    )

    produces:

        MOL_0      <- previous MOL_2
          |
        RXN_1      <- previous RXN_4
        /   \\
     MOL_2  MOL_3  <- previous MOL_5 / MOL_6

    The resulting branch has:

        root_index = 0

        compact node indices

        branch-local ROUTE_INK

        molecule-local MOL_INK

        rebuilt atom_map_info

        remapped broken_bond

        recomputed depth / root / leaf flags
    """

    # --------------------------------------------------------
    # Validate source root
    # --------------------------------------------------------

    source_root = (
        source_route.get_node_by_id(
            source_root_id
        )
    )

    if not source_root.is_mol:
        raise ValueError(
            "Branch root must be a MolNode: "
            f"{source_root_id}"
        )

    # --------------------------------------------------------
    # Determine complete subtree
    # --------------------------------------------------------

    old_ids = (
        source_route.get_descendant_ids(
            source_root_id,
            include_self=True,
        )
    )

    if not old_ids:
        raise ValueError(
            f"No subtree found for "
            f"{source_root_id}."
        )

    subtree_ids = set(
        old_ids
    )

    # --------------------------------------------------------
    # Copy nodes and compactly reindex them
    # --------------------------------------------------------

    old_to_new_id: Dict[
        str,
        str,
    ] = {}

    new_nodes = []

    for (
        new_index,
        old_id,
    ) in enumerate(
        old_ids
    ):

        old_node = (
            source_route.get_node_by_id(
                old_id
            )
        )

        new_node = (
            old_node.copy(
                new_index
            )
        )

        new_nodes.append(
            new_node
        )

        old_to_new_id[
            old_id
        ] = (
            new_node.get_id()
        )

    # --------------------------------------------------------
    # Rebuild p2c / c2p
    # --------------------------------------------------------

    new_p2c: Dict[
        str,
        list[str],
    ] = {}

    new_c2p: Dict[
        str,
        str | None,
    ] = {}

    for old_id in (
        old_ids
    ):

        new_id = (
            old_to_new_id[
                old_id
            ]
        )

        old_children = (
            source_route.p2c.get(
                old_id,
                [],
            )
        )

        new_p2c[
            new_id
        ] = [
            old_to_new_id[
                child_id
            ]
            for child_id
            in old_children
            if child_id
            in subtree_ids
        ]

        if (
            old_id
            == source_root_id
        ):

            new_c2p[
                new_id
            ] = None

        else:

            old_parent = (
                source_route.c2p.get(
                    old_id
                )
            )

            if old_parent is None:
                raise ValueError(
                    f"{old_id} unexpectedly "
                    "has no parent."
                )

            if (
                old_parent
                not in subtree_ids
            ):
                raise ValueError(
                    f"{old_id} parent "
                    f"{old_parent} lies "
                    "outside extracted subtree."
                )

            new_c2p[
                new_id
            ] = (
                old_to_new_id[
                    old_parent
                ]
            )

    # --------------------------------------------------------
    # Construct standalone SynthesisRoute
    # --------------------------------------------------------

    branch = (
        SynthesisRoute()
    )

    branch.nodes = (
        new_nodes
    )

    # DFS traversal always places source_root_id first.
    branch.root_index = 0

    branch.p2c = (
        new_p2c
    )

    branch.c2p = (
        new_c2p
    )

    branch.atom_map_info = {}

    branch.processed_smiles = (
        branch.nodes[0].smi
    )

    # --------------------------------------------------------
    # Rebuild route-local atom identity
    # --------------------------------------------------------

    rebuild_route_atom_identity(
        branch
    )

    # --------------------------------------------------------
    # Refresh graph metadata
    # --------------------------------------------------------

    branch.refresh_metadata()

    # --------------------------------------------------------
    # Validate final branch
    # --------------------------------------------------------

    validate_branch(
        branch
    )

    return branch


# ============================================================
# Branch validation
# ============================================================

def validate_branch(
    route: SynthesisRoute,
) -> None:
    """
    Validate invariants required specifically by extracted branches.

    Generic graph / atom-map validation is delegated to:

        SynthesisRoute.validate_topology()

    Additional branch assumptions enforced here
    -------------------------------------------
    1. root_index == 0

    2. root is MolNode

    3. MolNode has at most one reaction child

    4. RxnNode has exactly two precursor MolNode children

    5. every RxnNode contains broken_bond

    6. root ROUTE_INK is exactly 1..N in root atom order

    7. branch depth is correct

    8. broken_bond references valid branch-local ROUTE_INK values
    """

    if not route.nodes:
        raise ValueError(
            "Empty branch."
        )

    # --------------------------------------------------------
    # Generic SynthesisRoute validation
    # --------------------------------------------------------

    route.validate_topology(
        validate_atom_map=True
    )

    # --------------------------------------------------------
    # Branch root convention
    # --------------------------------------------------------

    if route.root_index != 0:
        raise ValueError(
            "Branch root_index must be 0."
        )

    root = (
        route.get_root_node()
    )

    if not root.is_mol:
        raise ValueError(
            "Branch root must be MolNode."
        )

    # --------------------------------------------------------
    # Compact node indexing
    # --------------------------------------------------------

    for (
        index,
        node,
    ) in enumerate(
        route.nodes
    ):

        if node.index != index:
            raise ValueError(
                "Branch node index mismatch: "
                f"{node.get_id()}, "
                f"stored={node.index}, "
                f"expected={index}."
            )

    # --------------------------------------------------------
    # Route-specific reaction structure
    # --------------------------------------------------------

    valid_route_inks = set(
        route.atom_map_info.keys()
    )

    for node in (
        route.nodes
    ):

        node_id = (
            node.get_id()
        )

        children = (
            route.p2c.get(
                node_id,
                [],
            )
        )

        if node.is_mol:

            # Current retrosynthesis representation:
            #
            # MolNode -> zero or one RxnNode
            if len(children) > 1:
                raise ValueError(
                    f"{node_id} has more than "
                    "one reaction child."
                )

            for child_id in (
                children
            ):

                child = (
                    route.get_node_by_id(
                        child_id
                    )
                )

                if not child.is_rxn:
                    raise ValueError(
                        f"Invalid edge: "
                        f"{node_id} -> "
                        f"{child_id}; "
                        "expected Mol -> Rxn."
                    )

        elif node.is_rxn:

            # Current branch representation is restricted to binary
            # retrosynthetic disconnections.
            if len(children) != 2:
                raise ValueError(
                    f"{node_id} must have "
                    "exactly two precursor "
                    "MolNode children."
                )

            for child_id in (
                children
            ):

                child = (
                    route.get_node_by_id(
                        child_id
                    )
                )

                if not child.is_mol:
                    raise ValueError(
                        f"Invalid edge: "
                        f"{node_id} -> "
                        f"{child_id}; "
                        "expected Rxn -> Mol."
                    )

            if (
                node.broken_bond
                is None
            ):
                raise ValueError(
                    f"{node_id} is missing "
                    "broken_bond."
                )

            try:

                (
                    (a0, a1),
                    (a2, a3),
                ) = node.broken_bond

            except Exception as exc:

                raise ValueError(
                    f"{node_id} has invalid "
                    "broken_bond format: "
                    f"{node.broken_bond}"
                ) from exc

            broken_route_inks = {
                int(a0),
                int(a1),
                int(a2),
                int(a3),
            }

            unknown = (
                broken_route_inks
                - valid_route_inks
            )

            if unknown:
                raise ValueError(
                    f"{node_id} broken_bond "
                    "references unknown "
                    "ROUTE_INK values: "
                    f"{sorted(unknown)}"
                )

            # Both sides describe the same disconnected product bond,
            # just viewed from product vs precursor representations.
            if {
                int(a0),
                int(a1),
            } != {
                int(a2),
                int(a3),
            }:
                raise ValueError(
                    f"{node_id} broken_bond "
                    "product/precursor ROUTE_INK "
                    "pairs are inconsistent: "
                    f"{node.broken_bond}"
                )

        else:

            raise ValueError(
                f"Unknown route node type: "
                f"{node_id}"
            )

    # --------------------------------------------------------
    # Root ROUTE_INK convention
    # --------------------------------------------------------

    root_inks = [
        get_atom_int_prop(
            atom,
            ROUTE_INK,
        )
        for atom
        in route.get_root_mol().GetAtoms()
    ]

    expected_root_inks = list(
        range(
            1,
            route.get_root_mol()
            .GetNumAtoms()
            + 1,
        )
    )

    if (
        root_inks
        != expected_root_inks
    ):
        raise ValueError(
            "Branch root ROUTE_INK must "
            "be exactly 1..N in root "
            "atom-index order.\n"
            f"Observed: {root_inks}\n"
            f"Expected: "
            f"{expected_root_inks}"
        )

    # --------------------------------------------------------
    # Depth
    # --------------------------------------------------------

    expected_depth = (
        route.backpropagation_depth(
            route.get_root_id()
        )
    )

    if (
        route.depth
        != expected_depth
    ):
        raise ValueError(
            "Branch depth mismatch: "
            f"stored={route.depth}, "
            f"expected={expected_depth}."
        )


# Backward-compatible name used by the old extract_branch.py.
validate_route = validate_branch


# ============================================================
# Branch tree signatures
# ============================================================

def _subtree_signature_text(
    route: SynthesisRoute,
    root_id: str,
) -> str:
    """
    Build the deterministic raw tree-signature text.

    Molecule nodes:
        canonical chemical SMILES

    Reaction nodes:
        whitespace-normalized reaction template

    Child order:
        treated as unordered by sorting child signatures.

    ROUTE_INK / MOL_INK / node IDs are deliberately NOT included.

    Therefore the signature describes synthesis-tree chemistry rather than
    serialization-specific identities.
    """

    node = (
        route.get_node_by_id(
            root_id
        )
    )

    children = (
        route.p2c.get(
            root_id,
            [],
        )
    )

    if node.is_mol:

        smiles = (
            canonicalize_smiles(
                node.smi
            )
        )

        if not children:
            return (
                f"M[{smiles}]"
            )

        child_signatures = sorted(
            _subtree_signature_text(
                route,
                child_id,
            )
            for child_id
            in children
        )

        return (
            f"M[{smiles}]("
            + "|".join(
                child_signatures
            )
            + ")"
        )

    template = (
        canonicalize_template_text(
            node.tpl
        )
    )

    child_signatures = sorted(
        _subtree_signature_text(
            route,
            child_id,
        )
        for child_id
        in children
    )

    return (
        f"R[{template}]("
        + "|".join(
            child_signatures
        )
        + ")"
    )


def branch_tree_signature_from_node(
    route: SynthesisRoute,
    root_id: str,
) -> str:
    """
    Compute a deterministic SHA256 signature directly from a MolNode-rooted
    subtree in a source SynthesisRoute.

    This is intentionally equivalent to:

        branch = extract_branch(route, root_id)
        branch_tree_signature(branch)

    but avoids constructing the standalone branch.

    It is therefore useful during the first pass of global branch-library
    construction.
    """

    root = (
        route.get_node_by_id(
            root_id
        )
    )

    if not root.is_mol:
        raise ValueError(
            "Branch signature root "
            "must be MolNode."
        )

    raw = (
        _subtree_signature_text(
            route,
            root_id,
        )
    )

    return (
        hashlib.sha256(
            raw.encode(
                "utf-8"
            )
        )
        .hexdigest()
    )


def branch_tree_signature(
    route: SynthesisRoute,
) -> str:
    """
    Compute the full-tree chemistry signature for an already extracted
    standalone branch.
    """

    return (
        branch_tree_signature_from_node(
            route,
            route.get_root_id(),
        )
    )


# ============================================================
# Lightweight branch information
# ============================================================

def branch_root_smiles(
    route: SynthesisRoute,
) -> str:
    """
    Return canonical chemical identity of the branch root.
    """

    return (
        canonicalize_smiles(
            route.get_root_smi()
        )
    )


def is_leaf_only_branch(
    route: SynthesisRoute,
) -> bool:
    """
    True when the branch contains only its root MolNode and no reaction.
    """

    return (
        len(
            route.nodes
        )
        == 1
        and
        route.get_root_node()
        .is_mol
    )


# ============================================================
# Public API
# ============================================================

__all__ = [
    "canonicalize_smiles",
    "canonicalize_template_text",
    "count_reaction_steps",
    "count_reaction_steps_from_node",
    "rebuild_route_atom_identity",
    "extract_branch",
    "validate_branch",
    "validate_route",
    "branch_tree_signature",
    "branch_tree_signature_from_node",
    "branch_root_smiles",
    "is_leaf_only_branch",
]