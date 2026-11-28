# /data/coedesign/dataset_curation/src/retrosynthesis/ligand.py

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from .route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
)


# ============================================================
# Prepared ligand representation
# ============================================================

@dataclass
class PreparedLigand:
    """
    Prepared PDBBind ligand used as the root of retrosynthesis.

    Attributes
    ----------
    ligand_id:
        Ligand / PDB identifier inferred from the input filename.

    source_path:
        Original SDF or MOL2 file.

    target_smiles:
        Canonical heavy-atom SMILES used as RetroSim input.

    root_mol:
        Heavy-atom RDKit molecule in exactly the same atom order as
        Chem.MolFromSmiles(target_smiles), while preserving the original
        PDBBind 3D coordinates.

    n_input_atoms:
        Number of atoms in the original ligand file, including explicit H.

    n_heavy_atoms:
        Number of atoms after explicit hydrogens are removed.
    """

    ligand_id: str
    source_path: str
    target_smiles: str
    root_mol: Chem.Mol
    n_input_atoms: int
    n_heavy_atoms: int


# ============================================================
# Basic helpers
# ============================================================

def ligand_id_from_path(
    path: str | Path,
) -> str:
    """
    Infer ligand identifier from a standard PDBBind ligand filename.

    Examples
    --------
    10gs_ligand.sdf  -> 10gs
    10gs_ligand.mol2 -> 10gs
    """
    path = Path(path)

    stem = path.stem

    if stem.endswith("_ligand"):
        stem = stem[:-len("_ligand")]

    return stem or path.parent.name


def load_ligand(
    path: str | Path,
) -> Chem.Mol:
    """
    Load one PDBBind ligand while preserving:

        - explicit hydrogen atoms;
        - input atom order;
        - original 3D coordinates.

    Supported formats
    -----------------
    *.sdf
    *.mol2

    No conformer generation or geometry optimization is performed.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Ligand file does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Ligand path is not a file: {path}"
        )

    suffix = path.suffix.lower()

    # --------------------------------------------------------
    # SDF
    # --------------------------------------------------------

    if suffix == ".sdf":

        supplier = Chem.SDMolSupplier(
            str(path),
            removeHs=False,
            sanitize=True,
        )

        mol = next(
            (
                candidate
                for candidate in supplier
                if candidate is not None
            ),
            None,
        )

    # --------------------------------------------------------
    # MOL2
    # --------------------------------------------------------

    elif suffix == ".mol2":

        mol = Chem.MolFromMol2File(
            str(path),
            removeHs=False,
            sanitize=True,
        )

    else:

        raise ValueError(
            f"Unsupported ligand format: {path}"
        )

    if mol is None:
        raise ValueError(
            f"Failed to load ligand: {path}"
        )

    if mol.GetNumAtoms() == 0:
        raise ValueError(
            f"Ligand contains no atoms: {path}"
        )

    if mol.GetNumConformers() == 0:
        raise ValueError(
            "Ligand has no conformer / 3D coordinates: "
            f"{path}"
        )

    return mol


# ============================================================
# Coordinate bookkeeping
# ============================================================

def _coordinate_dict_by_orig_idx(
    mol: Chem.Mol,
) -> Dict[int, np.ndarray]:
    """
    Return atom coordinates indexed by ORIG_ATOM_IDX.

    ORIG_ATOM_IDX refers to the atom index in the original PDBBind
    input file before explicit hydrogens are removed.
    """
    if mol.GetNumConformers() == 0:
        raise ValueError(
            "Molecule has no conformer."
        )

    conf = mol.GetConformer()

    coords: Dict[
        int,
        np.ndarray,
    ] = {}

    for atom in mol.GetAtoms():

        if not atom.HasProp(
            ORIG_ATOM_IDX
        ):
            raise ValueError(
                f"Atom {atom.GetIdx()} is missing "
                f"{ORIG_ATOM_IDX}."
            )

        orig_idx = int(
            atom.GetProp(
                ORIG_ATOM_IDX
            )
        )

        if orig_idx in coords:
            raise ValueError(
                "Duplicate ORIG_ATOM_IDX: "
                f"{orig_idx}"
            )

        pos = conf.GetAtomPosition(
            atom.GetIdx()
        )

        xyz = np.asarray(
            [
                pos.x,
                pos.y,
                pos.z,
            ],
            dtype=np.float64,
        )

        if not np.all(
            np.isfinite(xyz)
        ):
            raise ValueError(
                "Non-finite ligand coordinate: "
                f"ORIG_ATOM_IDX={orig_idx}, "
                f"xyz={xyz}"
            )

        coords[
            orig_idx
        ] = xyz

    return coords


def _assert_coordinates_preserved(
    reference_coords: Dict[
        int,
        np.ndarray,
    ],
    mol: Chem.Mol,
    atol: float = 1e-6,
) -> None:
    """
    Verify that processing has not moved any retained atom.

    This check is based on ORIG_ATOM_IDX rather than the current RDKit
    atom index, so it remains valid after atom renumbering.
    """
    current_coords = (
        _coordinate_dict_by_orig_idx(
            mol
        )
    )

    for (
        orig_idx,
        current_xyz,
    ) in current_coords.items():

        if (
            orig_idx
            not in reference_coords
        ):
            raise ValueError(
                "Unexpected original atom index "
                "after ligand processing: "
                f"{orig_idx}"
            )

        reference_xyz = (
            reference_coords[
                orig_idx
            ]
        )

        if not np.allclose(
            current_xyz,
            reference_xyz,
            atol=atol,
            rtol=0.0,
        ):
            raise ValueError(
                "Heavy-atom coordinates changed "
                "during ligand processing: "
                f"ORIG_ATOM_IDX={orig_idx}, "
                f"before={reference_xyz}, "
                f"after={current_xyz}"
            )


# ============================================================
# Atom-order consistency
# ============================================================

def indexed_graph_signature(
    mol: Chem.Mol,
):
    """
    Return an atom-index-sensitive molecular graph signature.

    Unlike canonical SMILES equality, this checks that atom index i in one
    molecule corresponds to atom index i in another molecule.

    This is required because RetroSim / rdchiral later reconstructs the
    target through:

        Chem.MolFromSmiles(target_smiles)

    and its atom indices must agree with the coordinate-bearing root_mol.
    """
    atom_signature = tuple(
        (
            atom.GetAtomicNum(),
            atom.GetFormalCharge(),
            bool(
                atom.GetIsAromatic()
            ),
        )
        for atom
        in mol.GetAtoms()
    )

    bond_signature = tuple(
        sorted(
            (
                min(
                    bond.GetBeginAtomIdx(),
                    bond.GetEndAtomIdx(),
                ),
                max(
                    bond.GetBeginAtomIdx(),
                    bond.GetEndAtomIdx(),
                ),
                str(
                    bond.GetBondType()
                ),
                bool(
                    bond.GetIsAromatic()
                ),
            )
            for bond
            in mol.GetBonds()
        )
    )

    return (
        atom_signature,
        bond_signature,
    )


def assert_root_index_compatible(
    root_mol: Chem.Mol,
    target_smiles: str,
) -> None:
    """
    Verify the central atom-index invariant of the retrosynthesis pipeline.

    Required invariant
    ------------------
    root_mol atom i
        ==
    Chem.MolFromSmiles(target_smiles) atom i

    The root molecule may contain coordinates and atom properties, whereas
    the reference molecule does not. Only indexed chemical graph identity
    is compared here.
    """
    reference = Chem.MolFromSmiles(
        target_smiles
    )

    if reference is None:
        raise ValueError(
            "Cannot parse target SMILES: "
            f"{target_smiles}"
        )

    if (
        root_mol.GetNumAtoms()
        != reference.GetNumAtoms()
    ):
        raise ValueError(
            "Root molecule and target SMILES have "
            "different atom counts: "
            f"{root_mol.GetNumAtoms()} vs "
            f"{reference.GetNumAtoms()}."
        )

    if (
        indexed_graph_signature(
            root_mol
        )
        != indexed_graph_signature(
            reference
        )
    ):
        raise ValueError(
            "Coordinate-bearing root_mol does not "
            "match Chem.MolFromSmiles(target_smiles) "
            "in atom-index order."
        )


def canonicalize_mol_keep_coords(
    mol: Chem.Mol,
) -> Tuple[
    str,
    Chem.Mol,
]:
    """
    Canonicalize molecular atom order without changing coordinates.

    Goal
    ----
    Produce:

        target_smiles
        root_mol

    satisfying:

        root_mol atom index i
            ==
        Chem.MolFromSmiles(target_smiles) atom index i

    while keeping the original PDBBind coordinates associated with each
    physical atom.

    No embedding or geometry optimization is performed.
    """
    work = Chem.Mol(
        mol
    )

    # --------------------------------------------------------
    # Remove mapping / isotope annotations before generating
    # the canonical RetroSim target.
    # --------------------------------------------------------

    for atom in work.GetAtoms():

        atom.SetAtomMapNum(0)
        atom.SetIsotope(0)

    # Keep behavior consistent with the previous pipeline.
    target_smiles = Chem.MolToSmiles(
        work,
        canonical=True,
        isomericSmiles=False,
    )

    # RDKit records the atom order used when writing the SMILES.
    if not work.HasProp(
        "_smilesAtomOutputOrder"
    ):
        raise RuntimeError(
            "RDKit did not provide "
            "_smilesAtomOutputOrder."
        )

    try:
        output_order = list(
            ast.literal_eval(
                work.GetProp(
                    "_smilesAtomOutputOrder"
                )
            )
        )

    except Exception as exc:
        raise RuntimeError(
            "Failed to parse "
            "_smilesAtomOutputOrder."
        ) from exc

    if (
        len(output_order)
        != work.GetNumAtoms()
    ):
        raise RuntimeError(
            "Invalid _smilesAtomOutputOrder "
            "length: "
            f"{len(output_order)} vs "
            f"{work.GetNumAtoms()}."
        )

    if (
        len(set(output_order))
        != work.GetNumAtoms()
    ):
        raise RuntimeError(
            "_smilesAtomOutputOrder is not "
            "a valid atom permutation."
        )

    # --------------------------------------------------------
    # RenumberAtoms preserves conformer coordinates and atom
    # properties while changing the RDKit atom index order.
    # --------------------------------------------------------

    canonical_mol = (
        Chem.RenumberAtoms(
            work,
            output_order,
        )
    )

    # Strong index-level validation.
    assert_root_index_compatible(
        canonical_mol,
        target_smiles,
    )

    return (
        target_smiles,
        canonical_mol,
    )


# ============================================================
# PDBBind ligand preparation
# ============================================================

def prepare_ligand(
    path: str | Path,
) -> PreparedLigand:
    """
    Prepare one PDBBind ligand for retrosynthesis.

    Pipeline
    --------
    SDF / MOL2
        |
        | load with explicit H and experimental coordinates
        v
    original RDKit molecule
        |
        | assign ORIG_ATOM_IDX
        v
    RemoveHs
        |
        | preserve experimental heavy-atom coordinates
        v
    heavy-atom molecule
        |
        | canonical atom renumbering
        v
    PreparedLigand
        |
        +-- target_smiles
        |
        +-- root_mol
              |
              +-- canonical atom order
              +-- PDBBind heavy-atom coordinates
              +-- ORIG_ATOM_IDX

    Notes
    -----
    ORIG_ATOM_IDX always refers to the atom index in the ORIGINAL input
    file, including explicit hydrogen atoms that are removed later.

    No coordinate generation, minimization, conformer optimization, or
    docking is performed here.
    """
    path = Path(path)

    # --------------------------------------------------------
    # 1. Load original coordinate-bearing ligand.
    # --------------------------------------------------------

    mol = load_ligand(
        path
    )

    n_input_atoms = (
        mol.GetNumAtoms()
    )

    # --------------------------------------------------------
    # 2. Record atom identity in the original input file.
    # --------------------------------------------------------

    for atom in mol.GetAtoms():

        atom.SetIntProp(
            ORIG_ATOM_IDX,
            atom.GetIdx(),
        )

    original_coords = (
        _coordinate_dict_by_orig_idx(
            mol
        )
    )

    # --------------------------------------------------------
    # 3. Remove explicit hydrogen atoms.
    #
    # No coordinate generation or optimization.
    # --------------------------------------------------------

    heavy_mol = Chem.RemoveHs(
        mol,
        sanitize=True,
    )

    if heavy_mol is None:
        raise ValueError(
            "Chem.RemoveHs failed: "
            f"{path}"
        )

    if (
        heavy_mol.GetNumAtoms()
        == 0
    ):
        raise ValueError(
            "Ligand contains no heavy atoms: "
            f"{path}"
        )

    if (
        heavy_mol.GetNumConformers()
        == 0
    ):
        raise ValueError(
            "Conformer disappeared after "
            f"RemoveHs: {path}"
        )

    # Confirm RemoveHs did not move retained atoms.
    _assert_coordinates_preserved(
        original_coords,
        heavy_mol,
    )

    # --------------------------------------------------------
    # 4. Put the coordinate-bearing molecule into exactly the
    #    atom order used by Chem.MolFromSmiles(target_smiles).
    # --------------------------------------------------------

    (
        target_smiles,
        root_mol,
    ) = canonicalize_mol_keep_coords(
        heavy_mol
    )

    # Confirm atom renumbering did not move atoms.
    _assert_coordinates_preserved(
        original_coords,
        root_mol,
    )

    # Final invariant check.
    assert_root_index_compatible(
        root_mol,
        target_smiles,
    )

    return PreparedLigand(
        ligand_id=ligand_id_from_path(
            path
        ),
        source_path=str(path),
        target_smiles=target_smiles,
        root_mol=root_mol,
        n_input_atoms=n_input_atoms,
        n_heavy_atoms=(
            root_mol.GetNumAtoms()
        ),
    )


# ============================================================
# Coordinate audit / export
# ============================================================

def build_coordinate_arrays(
    root_mol: Chem.Mol,
) -> Dict[
    str,
    np.ndarray,
]:
    """
    Build a compact coordinate table for one prepared ligand.

    If ROUTE_INK has already been assigned by tree_to_synthesis_route(),
    use the stored value.

    Otherwise use the deterministic root convention:

        ROUTE_INK = root_atom_idx + 1

    Returns
    -------
    Dictionary containing:

        route_ink
        root_atom_idx
        orig_atom_idx
        atomic_num
        coords

    coords has shape:

        [N_atoms, 3]
    """
    if (
        root_mol.GetNumConformers()
        == 0
    ):
        raise ValueError(
            "Root molecule has no conformer."
        )

    conf = (
        root_mol.GetConformer()
    )

    route_inks = []
    root_atom_idxs = []
    orig_atom_idxs = []
    atomic_nums = []
    coords = []

    seen_route_inks = set()

    for atom in (
        root_mol.GetAtoms()
    ):

        root_idx = (
            atom.GetIdx()
        )

        # ----------------------------------------------------
        # Before retrosynthesis:
        #     ROUTE_INK := root_idx + 1
        #
        # After tree_to_synthesis_route():
        #     use the explicitly assigned ROUTE_INK.
        # ----------------------------------------------------

        if atom.HasProp(
            ROUTE_INK
        ):

            route_ink = int(
                atom.GetProp(
                    ROUTE_INK
                )
            )

        else:

            route_ink = (
                root_idx
                + 1
            )

        if (
            route_ink
            in seen_route_inks
        ):
            raise ValueError(
                "Duplicate root ROUTE_INK: "
                f"{route_ink}"
            )

        seen_route_inks.add(
            route_ink
        )

        if not atom.HasProp(
            ORIG_ATOM_IDX
        ):
            raise ValueError(
                f"Root atom {root_idx} "
                f"is missing {ORIG_ATOM_IDX}."
            )

        orig_idx = int(
            atom.GetProp(
                ORIG_ATOM_IDX
            )
        )

        pos = (
            conf.GetAtomPosition(
                root_idx
            )
        )

        xyz = [
            float(pos.x),
            float(pos.y),
            float(pos.z),
        ]

        if not np.all(
            np.isfinite(
                np.asarray(
                    xyz,
                    dtype=np.float64,
                )
            )
        ):
            raise ValueError(
                "Non-finite root coordinate: "
                f"atom_idx={root_idx}, "
                f"xyz={xyz}"
            )

        route_inks.append(
            route_ink
        )

        root_atom_idxs.append(
            root_idx
        )

        orig_atom_idxs.append(
            orig_idx
        )

        atomic_nums.append(
            atom.GetAtomicNum()
        )

        coords.append(
            xyz
        )

    # Keep the stored coordinate table deterministic.
    order = np.argsort(
        np.asarray(
            route_inks
        )
    )

    return {
        "route_ink": np.asarray(
            route_inks,
            dtype=np.int32,
        )[order],

        "root_atom_idx": np.asarray(
            root_atom_idxs,
            dtype=np.int32,
        )[order],

        "orig_atom_idx": np.asarray(
            orig_atom_idxs,
            dtype=np.int32,
        )[order],

        "atomic_num": np.asarray(
            atomic_nums,
            dtype=np.int16,
        )[order],

        "coords": np.asarray(
            coords,
            dtype=np.float32,
        )[order],
    }


def save_coordinate_npz(
    root_mol: Chem.Mol,
    path: str | Path,
) -> None:
    """
    Save the prepared ligand coordinate table as compressed NPZ.

    This file acts as an independent coordinate audit artifact even though
    the newer SynthesisRoute serialization may also preserve conformers.
    """
    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    arrays = (
        build_coordinate_arrays(
            root_mol
        )
    )

    np.savez_compressed(
        path,
        **arrays,
    )


def restore_coordinates_from_npz(
    mol: Chem.Mol,
    path: str | Path,
) -> Chem.Mol:
    """
    Restore one molecule conformer from a saved ligand coordinate NPZ.

    Atom correspondence is determined by ROUTE_INK.

    This function is retained as an explicit coordinate-recovery utility and
    for compatibility with older route JSON files that did not serialize
    conformers.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Coordinate file does not exist: {path}"
        )

    with np.load(path) as data:

        if (
            "route_ink" not in data
            or "coords" not in data
        ):
            raise ValueError(
                "Invalid coordinate NPZ: "
                "missing route_ink or coords."
            )

        route_to_xyz = {
            int(route_ink): np.asarray(
                xyz,
                dtype=np.float64,
            )
            for (
                route_ink,
                xyz,
            ) in zip(
                data["route_ink"],
                data["coords"],
            )
        }

    restored = Chem.Mol(
        mol
    )

    conf = Chem.Conformer(
        restored.GetNumAtoms()
    )

    conf.Set3D(True)

    for atom in (
        restored.GetAtoms()
    ):

        if not atom.HasProp(
            ROUTE_INK
        ):
            raise ValueError(
                "Cannot restore coordinates: "
                f"atom {atom.GetIdx()} "
                f"is missing {ROUTE_INK}."
            )

        route_ink = int(
            atom.GetProp(
                ROUTE_INK
            )
        )

        if (
            route_ink
            not in route_to_xyz
        ):
            raise ValueError(
                "Cannot restore coordinate "
                "for root atom: "
                f"ROUTE_INK={route_ink}"
            )

        xyz = (
            route_to_xyz[
                route_ink
            ]
        )

        if xyz.shape != (3,):
            raise ValueError(
                "Invalid coordinate shape "
                f"for ROUTE_INK={route_ink}: "
                f"{xyz.shape}"
            )

        conf.SetAtomPosition(
            atom.GetIdx(),
            Point3D(
                float(xyz[0]),
                float(xyz[1]),
                float(xyz[2]),
            ),
        )

    restored.RemoveAllConformers()

    restored.AddConformer(
        conf,
        assignId=True,
    )

    return restored


def save_heavy_root_sdf(
    root_mol: Chem.Mol,
    path: str | Path,
) -> None:
    """
    Save an inspection SDF containing:

        - heavy atoms only;
        - canonical atom order;
        - original PDBBind heavy-atom coordinates.

    This is an inspection / debugging artifact rather than the primary
    route representation.
    """
    if (
        root_mol.GetNumConformers()
        == 0
    ):
        raise ValueError(
            "Cannot save ligand SDF: "
            "root molecule has no conformer."
        )

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = Chem.SDWriter(
        str(path)
    )

    try:
        writer.write(
            root_mol
        )

    finally:
        writer.close()


# ============================================================
# Public API
# ============================================================

__all__ = [
    "PreparedLigand",
    "ligand_id_from_path",
    "load_ligand",
    "indexed_graph_signature",
    "assert_root_index_compatible",
    "canonicalize_mol_keep_coords",
    "prepare_ligand",
    "build_coordinate_arrays",
    "save_coordinate_npz",
    "restore_coordinates_from_npz",
    "save_heavy_root_sdf",
]