# /data/coedesign/dataset_curation/src/retrosynthesis/materials.py

from __future__ import annotations

from typing import Any

from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski


# ============================================================
# Terminal-material thresholds
# ============================================================

# ------------------------------------------------------------
# Acyclic molecules
# ------------------------------------------------------------

ACYCLIC_MAX_CARBON_COUNT = 10
ACYCLIC_MAX_HEAVY_ATOM_COUNT = 14
ACYCLIC_MAX_MW = 220.0
ACYCLIC_MAX_ROTATABLE_BONDS = 8


# ------------------------------------------------------------
# Cyclic molecules
# ------------------------------------------------------------

CYCLIC_MAX_RING_SYSTEM_COUNT = 1
CYCLIC_MAX_RING_COUNT = 2
CYCLIC_MAX_RING_ATOM_COUNT = 10

CYCLIC_MAX_CARBON_COUNT = 10
CYCLIC_MAX_HEAVY_ATOM_COUNT = 15

CYCLIC_MAX_NON_RING_CARBON_COUNT = 5
CYCLIC_MAX_NON_RING_HEAVY_ATOM_COUNT = 6

CYCLIC_MAX_MW = 250.0
CYCLIC_MAX_ROTATABLE_BONDS = 5


# ============================================================
# Ring-system analysis
# ============================================================

def count_ring_systems(
    mol: Chem.Mol,
) -> int:
    """
    Count connected ring systems.

    Definition
    ----------
    All atoms satisfying atom.IsInRing() are collected.

    Ring atoms connected through other ring atoms belong to the same
    ring system.

    Consequently:

        fused rings
            -> one ring system

        spiro rings
            -> one ring system

        directly connected rings
            -> one ring system

        rings separated by non-ring atoms
            -> different ring systems

    This intentionally preserves the convention used by the previous
    dataset-curation implementation.
    """

    ring_atoms = {
        atom.GetIdx()
        for atom in mol.GetAtoms()
        if atom.IsInRing()
    }

    visited = set()
    ring_system_count = 0

    for start_idx in ring_atoms:

        if start_idx in visited:
            continue

        ring_system_count += 1

        stack = [
            start_idx
        ]

        visited.add(
            start_idx
        )

        while stack:

            atom_idx = (
                stack.pop()
            )

            atom = (
                mol.GetAtomWithIdx(
                    atom_idx
                )
            )

            for neighbor in (
                atom.GetNeighbors()
            ):

                neighbor_idx = (
                    neighbor.GetIdx()
                )

                if (
                    neighbor_idx in ring_atoms
                    and
                    neighbor_idx not in visited
                ):

                    visited.add(
                        neighbor_idx
                    )

                    stack.append(
                        neighbor_idx
                    )

    return ring_system_count


# ============================================================
# Molecular descriptors
# ============================================================

def get_material_features(
    smiles: str,
) -> dict[str, Any]:
    """
    Calculate descriptors used by the terminal-material rule.

    Returns
    -------
    dict containing:

        smiles
        carbon_count
        heavy_atom_count
        mw
        rotatable_bonds
        ring_count
        ring_system_count
        ring_atom_count
        non_ring_carbon_count
        non_ring_heavy_atom_count
        has_ring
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
            f"Invalid SMILES: {smiles}"
        )

    carbon_count = sum(
        atom.GetAtomicNum() == 6
        for atom in mol.GetAtoms()
    )

    heavy_atom_count = (
        mol.GetNumHeavyAtoms()
    )

    mw = (
        Descriptors.MolWt(
            mol
        )
    )

    rotatable_bonds = (
        Lipinski.NumRotatableBonds(
            mol
        )
    )

    ring_count = (
        Lipinski.RingCount(
            mol
        )
    )

    ring_system_count = (
        count_ring_systems(
            mol
        )
    )

    ring_atom_count = sum(
        atom.IsInRing()
        for atom in mol.GetAtoms()
    )

    non_ring_carbon_count = sum(
        (
            atom.GetAtomicNum() == 6
            and not atom.IsInRing()
        )
        for atom in mol.GetAtoms()
    )

    non_ring_heavy_atom_count = sum(
        (
            atom.GetAtomicNum() > 1
            and not atom.IsInRing()
        )
        for atom in mol.GetAtoms()
    )

    return {
        "smiles":
            smiles,

        "carbon_count":
            int(
                carbon_count
            ),

        "heavy_atom_count":
            int(
                heavy_atom_count
            ),

        "mw":
            float(
                mw
            ),

        "rotatable_bonds":
            int(
                rotatable_bonds
            ),

        "ring_count":
            int(
                ring_count
            ),

        "ring_system_count":
            int(
                ring_system_count
            ),

        "ring_atom_count":
            int(
                ring_atom_count
            ),

        "non_ring_carbon_count":
            int(
                non_ring_carbon_count
            ),

        "non_ring_heavy_atom_count":
            int(
                non_ring_heavy_atom_count
            ),

        "has_ring":
            bool(
                ring_atom_count > 0
            ),
    }


# ============================================================
# Single-component decision rule
# ============================================================

def _is_single_material(
    smiles: str,
) -> bool:
    """
    Decide whether ONE molecular component is considered a terminal
    retrosynthetic material.

    Acyclic molecule
    ----------------
    All conditions must hold:

        carbon_count <= 10
        heavy_atom_count <= 14
        MW <= 220
        rotatable_bonds <= 8

    Cyclic molecule
    ---------------
    All conditions must hold:

        ring_system_count <= 1
        ring_count <= 2
        ring_atom_count <= 10

        carbon_count <= 10
        heavy_atom_count <= 15

        non_ring_carbon_count <= 5
        non_ring_heavy_atom_count <= 6

        MW <= 250
        rotatable_bonds <= 5
    """

    features = (
        get_material_features(
            smiles
        )
    )

    # --------------------------------------------------------
    # Acyclic
    # --------------------------------------------------------

    if not features[
        "has_ring"
    ]:

        return (
            features[
                "carbon_count"
            ]
            <= ACYCLIC_MAX_CARBON_COUNT

            and

            features[
                "heavy_atom_count"
            ]
            <= ACYCLIC_MAX_HEAVY_ATOM_COUNT

            and

            features[
                "mw"
            ]
            <= ACYCLIC_MAX_MW

            and

            features[
                "rotatable_bonds"
            ]
            <= ACYCLIC_MAX_ROTATABLE_BONDS
        )

    # --------------------------------------------------------
    # Cyclic
    # --------------------------------------------------------

    return (
        features[
            "ring_system_count"
        ]
        <= CYCLIC_MAX_RING_SYSTEM_COUNT

        and

        features[
            "ring_count"
        ]
        <= CYCLIC_MAX_RING_COUNT

        and

        features[
            "ring_atom_count"
        ]
        <= CYCLIC_MAX_RING_ATOM_COUNT

        and

        features[
            "carbon_count"
        ]
        <= CYCLIC_MAX_CARBON_COUNT

        and

        features[
            "heavy_atom_count"
        ]
        <= CYCLIC_MAX_HEAVY_ATOM_COUNT

        and

        features[
            "non_ring_carbon_count"
        ]
        <= CYCLIC_MAX_NON_RING_CARBON_COUNT

        and

        features[
            "non_ring_heavy_atom_count"
        ]
        <= CYCLIC_MAX_NON_RING_HEAVY_ATOM_COUNT

        and

        features[
            "mw"
        ]
        <= CYCLIC_MAX_MW

        and

        features[
            "rotatable_bonds"
        ]
        <= CYCLIC_MAX_ROTATABLE_BONDS
    )


# ============================================================
# Public API
# ============================================================

def is_material(
    smiles: str,
) -> bool:
    """
    Determine whether a SMILES string consists entirely of terminal
    retrosynthetic materials.

    Multi-component SMILES
    ----------------------
    Components separated by "." are evaluated independently.

    Example:

        CCO.O=C=O

    returns True only when BOTH components satisfy the terminal-material
    rule.
    """

    if not smiles:
        raise ValueError(
            "SMILES cannot be empty."
        )

    components = [
        component.strip()
        for component
        in smiles.split(".")
        if component.strip()
    ]

    if not components:
        raise ValueError(
            "SMILES cannot be empty."
        )

    return all(
        _is_single_material(
            component
        )
        for component
        in components
    )


def is_non_material(
    smiles: str,
) -> bool:
    """
    Logical inverse of is_material().
    """

    return not is_material(
        smiles
    )


# ============================================================
# Diagnostics
# ============================================================

def explain_material(
    smiles: str,
) -> dict[str, Any]:
    """
    Return diagnostic information explaining the material decision.

    This function is useful for:
        - preprocessing audits;
        - debugging failed routes;
        - dataset statistics.

    It is not required by the core retrosynthesis search.
    """

    if not smiles:
        raise ValueError(
            "SMILES cannot be empty."
        )

    components = [
        component.strip()
        for component
        in smiles.split(".")
        if component.strip()
    ]

    if not components:
        raise ValueError(
            "SMILES cannot be empty."
        )

    component_results = []

    for component in (
        components
    ):

        features = (
            get_material_features(
                component
            )
        )

        passed = (
            _is_single_material(
                component
            )
        )

        if not features[
            "has_ring"
        ]:

            rule_type = (
                "acyclic"
            )

            checks = {
                "carbon_count <= 10":
                    features[
                        "carbon_count"
                    ]
                    <= ACYCLIC_MAX_CARBON_COUNT,

                "heavy_atom_count <= 14":
                    features[
                        "heavy_atom_count"
                    ]
                    <= ACYCLIC_MAX_HEAVY_ATOM_COUNT,

                "mw <= 220":
                    features[
                        "mw"
                    ]
                    <= ACYCLIC_MAX_MW,

                "rotatable_bonds <= 8":
                    features[
                        "rotatable_bonds"
                    ]
                    <= ACYCLIC_MAX_ROTATABLE_BONDS,
            }

        else:

            rule_type = (
                "cyclic"
            )

            checks = {
                "ring_system_count <= 1":
                    features[
                        "ring_system_count"
                    ]
                    <= CYCLIC_MAX_RING_SYSTEM_COUNT,

                "ring_count <= 2":
                    features[
                        "ring_count"
                    ]
                    <= CYCLIC_MAX_RING_COUNT,

                "ring_atom_count <= 10":
                    features[
                        "ring_atom_count"
                    ]
                    <= CYCLIC_MAX_RING_ATOM_COUNT,

                "carbon_count <= 10":
                    features[
                        "carbon_count"
                    ]
                    <= CYCLIC_MAX_CARBON_COUNT,

                "heavy_atom_count <= 15":
                    features[
                        "heavy_atom_count"
                    ]
                    <= CYCLIC_MAX_HEAVY_ATOM_COUNT,

                "non_ring_carbon_count <= 5":
                    features[
                        "non_ring_carbon_count"
                    ]
                    <= CYCLIC_MAX_NON_RING_CARBON_COUNT,

                "non_ring_heavy_atom_count <= 6":
                    features[
                        "non_ring_heavy_atom_count"
                    ]
                    <= CYCLIC_MAX_NON_RING_HEAVY_ATOM_COUNT,

                "mw <= 250":
                    features[
                        "mw"
                    ]
                    <= CYCLIC_MAX_MW,

                "rotatable_bonds <= 5":
                    features[
                        "rotatable_bonds"
                    ]
                    <= CYCLIC_MAX_ROTATABLE_BONDS,
            }

        failed_rules = [
            name
            for name, passed_check
            in checks.items()
            if not passed_check
        ]

        component_results.append(
            {
                "smiles":
                    component,

                "rule_type":
                    rule_type,

                "is_material":
                    bool(
                        passed
                    ),

                "features":
                    features,

                "checks":
                    checks,

                "failed_rules":
                    failed_rules,
            }
        )

    return {
        "smiles":
            smiles,

        "is_material":
            all(
                item[
                    "is_material"
                ]
                for item
                in component_results
            ),

        "components":
            component_results,
    }


__all__ = [
    "ACYCLIC_MAX_CARBON_COUNT",
    "ACYCLIC_MAX_HEAVY_ATOM_COUNT",
    "ACYCLIC_MAX_MW",
    "ACYCLIC_MAX_ROTATABLE_BONDS",
    "CYCLIC_MAX_RING_SYSTEM_COUNT",
    "CYCLIC_MAX_RING_COUNT",
    "CYCLIC_MAX_RING_ATOM_COUNT",
    "CYCLIC_MAX_CARBON_COUNT",
    "CYCLIC_MAX_HEAVY_ATOM_COUNT",
    "CYCLIC_MAX_NON_RING_CARBON_COUNT",
    "CYCLIC_MAX_NON_RING_HEAVY_ATOM_COUNT",
    "CYCLIC_MAX_MW",
    "CYCLIC_MAX_ROTATABLE_BONDS",
    "count_ring_systems",
    "get_material_features",
    "is_material",
    "is_non_material",
    "explain_material",
]