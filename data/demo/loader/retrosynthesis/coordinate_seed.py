from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping

import numpy as np

from .route import (
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
)


@dataclass(frozen=True)
class CoordinateSeed:
    """
    Partial coordinate assignment for one SAVED edited ligand root.

    Persisted identity bridge:

        edited atom
            -> ROUTE_INK        (stored on the atom in route.json)
            -> ORIG_ATOM_IDX    (stored in edit metadata)
            -> original xyz     (stored in ligand_coords.npz)

    RDKit atom index is used only to index arrays in the currently loaded
    molecule. It is never used as a persistent cross-serialization identity.
    """

    edited_atom_idx: np.ndarray
    route_ink: np.ndarray
    atomic_num: np.ndarray
    orig_atom_idx: np.ndarray

    coords: np.ndarray
    inherited_mask: np.ndarray
    added_mask: np.ndarray

    @property
    def n_atoms(self) -> int:
        return int(
            self.edited_atom_idx.shape[0]
        )

    @property
    def n_inherited(self) -> int:
        return int(
            self.inherited_mask.sum()
        )

    @property
    def n_added(self) -> int:
        return int(
            self.added_mask.sum()
        )

    def to_npz_dict(
        self,
    ) -> Dict[str, np.ndarray]:
        return {
            "edited_atom_idx":
                self.edited_atom_idx,
            "route_ink":
                self.route_ink,
            "atomic_num":
                self.atomic_num,
            "orig_atom_idx":
                self.orig_atom_idx,
            "coords":
                self.coords,
            "inherited_mask":
                self.inherited_mask,
            "added_mask":
                self.added_mask,
        }


def _load_source_coordinates_by_orig_atom_idx(
    coordinate_npz: str | Path,
) -> Dict[int, dict]:

    coordinate_npz = Path(
        coordinate_npz
    )

    data = np.load(
        coordinate_npz,
        allow_pickle=False,
    )

    required = {
        "root_atom_idx",
        "orig_atom_idx",
        "atomic_num",
        "coords",
    }

    missing = (
        required
        - set(
            data.files
        )
    )

    if missing:
        raise ValueError(
            "Source coordinate file is missing arrays: "
            f"{sorted(missing)}"
        )

    root_atom_idx = np.asarray(
        data["root_atom_idx"]
    )

    orig_atom_idx = np.asarray(
        data["orig_atom_idx"]
    )

    atomic_num = np.asarray(
        data["atomic_num"]
    )

    coords = np.asarray(
        data["coords"],
        dtype=np.float64,
    )

    n = len(
        orig_atom_idx
    )

    if not (
        len(root_atom_idx)
        == n
        == len(atomic_num)
        == len(coords)
    ):
        raise ValueError(
            "Source coordinate arrays have inconsistent lengths."
        )

    if (
        coords.ndim != 2
        or coords.shape[1] != 3
    ):
        raise ValueError(
            "Source coords must have shape (N, 3)."
        )

    table: Dict[int, dict] = {}

    for (
        source_root_atom_idx,
        orig_idx,
        atomic_number,
        xyz,
    ) in zip(
        root_atom_idx,
        orig_atom_idx,
        atomic_num,
        coords,
    ):
        orig_idx = int(
            orig_idx
        )

        if orig_idx in table:
            raise ValueError(
                "Duplicate ORIG_ATOM_IDX in source coordinate file: "
                f"{orig_idx}"
            )

        table[
            orig_idx
        ] = {
            "source_root_atom_idx":
                int(
                    source_root_atom_idx
                ),
            "atomic_num":
                int(
                    atomic_number
                ),
            "coords":
                np.asarray(
                    xyz,
                    dtype=np.float64,
                ),
        }

    return table


def build_coordinate_seed(
    edited_route: SynthesisRoute,
    source_coordinate_npz: str | Path,
    *,
    route_ink_to_orig_atom_idx: Mapping[int, int],
    require_at_least_one_inherited: bool = True,
) -> CoordinateSeed:
    """
    Build a partial coordinate seed after route serialization/reload.

    `route_ink_to_orig_atom_idx` is the authoritative persisted mapping.
    It is intentionally keyed by ROUTE_INK rather than edited atom index.
    """

    edited_route.validate_topology(
        validate_atom_map=True
    )

    source_by_orig = (
        _load_source_coordinates_by_orig_atom_idx(
            source_coordinate_npz
        )
    )

    route_to_orig = {
        int(route_ink):
            int(orig_idx)
        for (
            route_ink,
            orig_idx,
        ) in (
            route_ink_to_orig_atom_idx.items()
        )
    }

    if (
        len(route_to_orig.values())
        != len(
            set(
                route_to_orig.values()
            )
        )
    ):
        raise ValueError(
            "route_ink_to_orig_atom_idx is not one-to-one."
        )

    edited_root = (
        edited_route.get_root_mol()
    )

    n_atoms = (
        edited_root.GetNumAtoms()
    )

    edited_atom_idx_array = np.arange(
        n_atoms,
        dtype=np.int32,
    )

    route_ink_array = np.empty(
        n_atoms,
        dtype=np.int32,
    )

    atomic_num_array = np.empty(
        n_atoms,
        dtype=np.int16,
    )

    orig_atom_idx_array = np.full(
        n_atoms,
        -1,
        dtype=np.int32,
    )

    coords = np.full(
        (
            n_atoms,
            3,
        ),
        np.nan,
        dtype=np.float32,
    )

    inherited_mask = np.zeros(
        n_atoms,
        dtype=bool,
    )

    observed_route_inks = set()

    for atom in (
        edited_root.GetAtoms()
    ):

        atom_idx = int(
            atom.GetIdx()
        )

        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if route_ink is None:
            raise ValueError(
                "Edited root atom missing ROUTE_INK: "
                f"atom_idx={atom_idx}"
            )

        route_ink = int(
            route_ink
        )

        if route_ink in observed_route_inks:
            raise ValueError(
                "Duplicate ROUTE_INK in edited root: "
                f"{route_ink}"
            )

        observed_route_inks.add(
            route_ink
        )

        atomic_num = int(
            atom.GetAtomicNum()
        )

        route_ink_array[
            atom_idx
        ] = route_ink

        atomic_num_array[
            atom_idx
        ] = atomic_num

        orig_idx = (
            route_to_orig.get(
                route_ink
            )
        )

        if orig_idx is None:
            continue

        source_record = (
            source_by_orig.get(
                orig_idx
            )
        )

        if source_record is None:
            raise ValueError(
                "ORIG_ATOM_IDX referenced by route correspondence "
                "is absent from ligand_coords.npz: "
                f"ROUTE_INK={route_ink}, "
                f"ORIG_ATOM_IDX={orig_idx}"
            )

        if (
            source_record[
                "atomic_num"
            ]
            != atomic_num
        ):
            raise ValueError(
                "Atomic number changed for inherited original atom: "
                f"edited_atom_idx={atom_idx}, "
                f"ROUTE_INK={route_ink}, "
                f"ORIG_ATOM_IDX={orig_idx}, "
                f"source={source_record['atomic_num']}, "
                f"edited={atomic_num}."
            )

        inherited_mask[
            atom_idx
        ] = True

        orig_atom_idx_array[
            atom_idx
        ] = int(
            orig_idx
        )

        coords[
            atom_idx
        ] = (
            source_record[
                "coords"
            ]
        )

    unknown_persisted_inks = (
        set(
            route_to_orig
        )
        - observed_route_inks
    )

    if unknown_persisted_inks:
        raise ValueError(
            "Persisted coordinate correspondence references ROUTE_INK(s) "
            "not present in edited root: "
            f"{sorted(unknown_persisted_inks)}"
        )

    if (
        require_at_least_one_inherited
        and not bool(
            inherited_mask.any()
        )
    ):
        raise ValueError(
            "Edited ligand has no atom that can inherit "
            "an original PDBBind coordinate."
        )

    added_mask = (
        ~inherited_mask
    )

    return CoordinateSeed(
        edited_atom_idx=(
            edited_atom_idx_array
        ),
        route_ink=(
            route_ink_array
        ),
        atomic_num=(
            atomic_num_array
        ),
        orig_atom_idx=(
            orig_atom_idx_array
        ),
        coords=coords,
        inherited_mask=(
            inherited_mask
        ),
        added_mask=(
            added_mask
        ),
    )


def save_coordinate_seed(
    seed: CoordinateSeed,
    path: str | Path,
) -> None:

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        path,
        **seed.to_npz_dict(),
    )


__all__ = [
    "CoordinateSeed",
    "build_coordinate_seed",
    "save_coordinate_seed",
]
