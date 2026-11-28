from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Geometry import Point3D

from .coordinate_seed import CoordinateSeed
from .route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
    set_atom_prop,
)


@dataclass(frozen=True)
class CompletedLigand3D:
    mol: Chem.Mol

    method: str
    embedding_strategy: str
    n_anchor_atoms: int

    force_field: str | None
    optimization_status: int | None

    n_atoms: int
    n_inherited: int
    n_added: int

    inherited_rmsd: float
    inherited_max_displacement: float

    min_heavy_atom_distance: float
    min_added_nonbonded_distance: float | None
    min_added_bond_distance: float | None
    max_added_bond_distance: float | None

    def summary_dict(self) -> Dict[str, object]:
        return {
            "method":
                self.method,
            "embedding_strategy":
                self.embedding_strategy,
            "n_anchor_atoms":
                int(
                    self.n_anchor_atoms
                ),
            "force_field":
                self.force_field,
            "optimization_status":
                self.optimization_status,
            "n_atoms":
                int(
                    self.n_atoms
                ),
            "n_inherited":
                int(
                    self.n_inherited
                ),
            "n_added":
                int(
                    self.n_added
                ),
            "inherited_rmsd":
                float(
                    self.inherited_rmsd
                ),
            "inherited_max_displacement":
                float(
                    self.inherited_max_displacement
                ),
            "min_heavy_atom_distance":
                float(
                    self.min_heavy_atom_distance
                ),
            "min_added_nonbonded_distance":
                (
                    None
                    if self.min_added_nonbonded_distance is None
                    else float(
                        self.min_added_nonbonded_distance
                    )
                ),
            "min_added_bond_distance":
                (
                    None
                    if self.min_added_bond_distance is None
                    else float(
                        self.min_added_bond_distance
                    )
                ),
            "max_added_bond_distance":
                (
                    None
                    if self.max_added_bond_distance is None
                    else float(
                        self.max_added_bond_distance
                    )
                ),
        }


def _deterministic_seed(
    seed: int,
    attempt: int,
) -> int:
    value = (
        int(seed)
        + 104729 * int(attempt)
    )

    value = (
        value
        % 2147483646
    )

    return max(
        1,
        int(value),
    )


def _set_conformer_from_coords(
    mol: Chem.Mol,
    coords: np.ndarray,
) -> Chem.Mol:

    out = Chem.Mol(
        mol
    )

    out.RemoveAllConformers()

    conf = Chem.Conformer(
        out.GetNumAtoms()
    )

    conf.Set3D(
        True
    )

    for atom_idx, xyz in enumerate(
        np.asarray(
            coords,
            dtype=np.float64,
        )
    ):
        conf.SetAtomPosition(
            int(
                atom_idx
            ),
            Point3D(
                float(
                    xyz[0]
                ),
                float(
                    xyz[1]
                ),
                float(
                    xyz[2]
                ),
            ),
        )

    out.AddConformer(
        conf,
        assignId=True,
    )

    return out


def _copy_identity_props_to_output(
    mol: Chem.Mol,
    seed: CoordinateSeed,
) -> None:

    for atom in mol.GetAtoms():

        atom_idx = int(
            atom.GetIdx()
        )

        set_atom_prop(
            atom,
            ROUTE_INK,
            int(
                seed.route_ink[
                    atom_idx
                ]
            ),
        )

        orig_idx = int(
            seed.orig_atom_idx[
                atom_idx
            ]
        )

        # `inherited_mask` means inherited from the PREVIOUS geometry state,
        # not necessarily inherited from the original PDBBind ligand.
        #
        # During a multi-step trajectory, an atom introduced at S1 can survive
        # into S2.  It must keep its S1 coordinate, but it still has no
        # ORIG_ATOM_IDX.  Therefore ORIG_ATOM_IDX is attached only when the
        # persistent original identity is genuinely available.
        if (
            bool(
                seed.inherited_mask[
                    atom_idx
                ]
            )
            and orig_idx >= 0
        ):
            set_atom_prop(
                atom,
                ORIG_ATOM_IDX,
                orig_idx,
            )

        elif atom.HasProp(
            ORIG_ATOM_IDX
        ):
            atom.ClearProp(
                ORIG_ATOM_IDX
            )


def _min_heavy_atom_distance(
    coords: np.ndarray,
) -> float:

    coords = np.asarray(
        coords,
        dtype=np.float64,
    )

    if coords.shape[0] < 2:
        return float(
            "inf"
        )

    delta = (
        coords[:, None, :]
        - coords[None, :, :]
    )

    dist = np.linalg.norm(
        delta,
        axis=-1,
    )

    mask = ~np.eye(
        coords.shape[0],
        dtype=bool,
    )

    return float(
        np.min(
            dist[
                mask
            ]
        )
    )


def _added_geometry_metrics(
    mol: Chem.Mol,
    coords: np.ndarray,
    added_mask: np.ndarray,
) -> Tuple[
    float | None,
    float | None,
    float | None,
]:
    """
    More useful than global minimum heavy-atom distance.

    Returns:
        min nonbonded heavy-atom distance involving >=1 added atom
        min bond length involving >=1 added atom
        max bond length involving >=1 added atom
    """

    coords = np.asarray(
        coords,
        dtype=np.float64,
    )

    added_mask = np.asarray(
        added_mask,
        dtype=bool,
    )

    nonbonded = []
    bonded = []

    n = mol.GetNumAtoms()

    for i in range(n):
        for j in range(
            i + 1,
            n,
        ):

            if not (
                bool(
                    added_mask[i]
                )
                or bool(
                    added_mask[j]
                )
            ):
                continue

            distance = float(
                np.linalg.norm(
                    coords[i]
                    - coords[j]
                )
            )

            if (
                mol.GetBondBetweenAtoms(
                    int(i),
                    int(j),
                )
                is None
            ):
                nonbonded.append(
                    distance
                )
            else:
                bonded.append(
                    distance
                )

    return (
        (
            min(
                nonbonded
            )
            if nonbonded
            else None
        ),
        (
            min(
                bonded
            )
            if bonded
            else None
        ),
        (
            max(
                bonded
            )
            if bonded
            else None
        ),
    )


def _build_force_field(
    mol_h: Chem.Mol,
    conf_id: int,
):
    try:
        if AllChem.MMFFHasAllMoleculeParams(
            mol_h
        ):
            props = (
                AllChem
                .MMFFGetMoleculeProperties(
                    mol_h,
                    mmffVariant=(
                        "MMFF94s"
                    ),
                )
            )

            if props is not None:
                ff = (
                    AllChem
                    .MMFFGetMoleculeForceField(
                        mol_h,
                        props,
                        confId=(
                            conf_id
                        ),
                    )
                )

                if ff is not None:
                    return (
                        ff,
                        "MMFF94s",
                    )
    except Exception:
        pass

    try:
        if AllChem.UFFHasAllMoleculeParams(
            mol_h
        ):
            ff = (
                AllChem
                .UFFGetMoleculeForceField(
                    mol_h,
                    confId=(
                        conf_id
                    ),
                )
            )

            if ff is not None:
                return (
                    ff,
                    "UFF",
                )
    except Exception:
        pass

    return (
        None,
        None,
    )


def _select_local_anchor_indices(
    mol: Chem.Mol,
    inherited_mask: np.ndarray,
    added_mask: np.ndarray,
    *,
    graph_radius: int = 2,
    min_anchors: int = 3,
    max_anchors: int = 12,
) -> Tuple[int, ...]:
    """
    Select inherited atoms close to the edit boundary.

    Full-scaffold coordMap can make distance geometry infeasible because a
    crystallographic scaffold does not need to satisfy ETKDG's global ideal
    distance bounds exactly.  Local anchors retain the experimentally observed
    attachment geometry without overconstraining the entire scaffold.
    """

    inherited_mask = np.asarray(
        inherited_mask,
        dtype=bool,
    )

    added_mask = np.asarray(
        added_mask,
        dtype=bool,
    )

    boundary = set()

    for atom in mol.GetAtoms():

        i = int(
            atom.GetIdx()
        )

        if not bool(
            added_mask[i]
        ):
            continue

        for neighbor in atom.GetNeighbors():

            j = int(
                neighbor.GetIdx()
            )

            if bool(
                inherited_mask[j]
            ):
                boundary.add(
                    j
                )

    if not boundary:
        inherited = tuple(
            int(i)
            for i in np.where(
                inherited_mask
            )[0]
        )

        return inherited[
            :max_anchors
        ]

    distance = {
        int(i): 0
        for i in boundary
    }

    frontier = set(
        boundary
    )

    for radius in range(
        1,
        max(
            graph_radius,
            1,
        )
        + 1,
    ):
        next_frontier = set()

        for i in frontier:

            atom = mol.GetAtomWithIdx(
                int(i)
            )

            for neighbor in (
                atom.GetNeighbors()
            ):

                j = int(
                    neighbor.GetIdx()
                )

                if not bool(
                    inherited_mask[j]
                ):
                    continue

                if j in distance:
                    continue

                distance[j] = (
                    radius
                )

                next_frontier.add(
                    j
                )

        frontier = (
            next_frontier
        )

        if not frontier:
            break

    ordered = sorted(
        distance,
        key=lambda i: (
            distance[i],
            int(i),
        ),
    )

    if len(
        ordered
    ) < min_anchors:
        remaining = [
            int(i)
            for i in np.where(
                inherited_mask
            )[0]
            if int(i)
            not in distance
        ]

        ordered.extend(
            remaining
        )

    return tuple(
        ordered[
            :max_anchors
        ]
    )


def _coord_map(
    indices: Sequence[int],
    seed: CoordinateSeed,
) -> Dict[int, Point3D]:

    result = {}

    for atom_idx in indices:

        xyz = seed.coords[
            int(
                atom_idx
            )
        ]

        result[
            int(
                atom_idx
            )
        ] = Point3D(
            float(
                xyz[0]
            ),
            float(
                xyz[1]
            ),
            float(
                xyz[2]
            ),
        )

    return result


def _try_embed_with_coord_map(
    mol_h: Chem.Mol,
    coord_map: Dict[
        int,
        Point3D,
    ],
    *,
    random_seed: int,
    max_attempts: int,
) -> Tuple[
    Chem.Mol | None,
    int,
]:

    for attempt in range(
        max_attempts
    ):

        trial = Chem.Mol(
            mol_h
        )

        trial.RemoveAllConformers()

        params = AllChem.ETKDGv3()

        params.randomSeed = (
            _deterministic_seed(
                random_seed,
                attempt,
            )
        )

        params.useRandomCoords = True
        params.clearConfs = True
        params.numThreads = 1

        params.SetCoordMap(
            coord_map
        )

        try:
            conf_id = int(
                AllChem.EmbedMolecule(
                    trial,
                    params,
                )
            )
        except Exception:
            conf_id = -1

        if conf_id >= 0:
            return (
                trial,
                conf_id,
            )

    return (
        None,
        -1,
    )


def _make_reference_for_alignment(
    mol_h: Chem.Mol,
    seed: CoordinateSeed,
) -> Chem.Mol:

    ref = Chem.Mol(
        mol_h
    )

    ref.RemoveAllConformers()

    conf = Chem.Conformer(
        ref.GetNumAtoms()
    )

    conf.Set3D(
        True
    )

    # Unused atoms may be arbitrary because alignment uses an explicit atomMap.
    for atom_idx in range(
        ref.GetNumAtoms()
    ):
        conf.SetAtomPosition(
            atom_idx,
            Point3D(
                0.0,
                0.0,
                0.0,
            ),
        )

    for atom_idx in np.where(
        seed.inherited_mask
    )[0]:

        xyz = seed.coords[
            atom_idx
        ]

        conf.SetAtomPosition(
            int(
                atom_idx
            ),
            Point3D(
                float(
                    xyz[0]
                ),
                float(
                    xyz[1]
                ),
                float(
                    xyz[2]
                ),
            ),
        )

    ref.AddConformer(
        conf,
        assignId=True,
    )

    return ref


def _try_unconstrained_embed_and_align(
    mol_h: Chem.Mol,
    seed: CoordinateSeed,
    anchor_indices: Sequence[int],
    *,
    random_seed: int,
    max_attempts: int,
) -> Tuple[
    Chem.Mol | None,
    int,
]:

    ref = (
        _make_reference_for_alignment(
            mol_h,
            seed,
        )
    )

    atom_map = [
        (
            int(i),
            int(i),
        )
        for i in anchor_indices
    ]

    for attempt in range(
        max_attempts
    ):

        trial = Chem.Mol(
            mol_h
        )

        trial.RemoveAllConformers()

        params = AllChem.ETKDGv3()

        params.randomSeed = (
            _deterministic_seed(
                random_seed + 918155,
                attempt,
            )
        )

        params.useRandomCoords = True
        params.clearConfs = True
        params.numThreads = 1

        try:
            conf_id = int(
                AllChem.EmbedMolecule(
                    trial,
                    params,
                )
            )
        except Exception:
            conf_id = -1

        if conf_id < 0:
            continue

        try:
            if atom_map:
                rdMolAlign.AlignMol(
                    trial,
                    ref,
                    prbCid=(
                        conf_id
                    ),
                    refCid=0,
                    atomMap=(
                        atom_map
                    ),
                )
        except Exception:
            continue

        return (
            trial,
            conf_id,
        )

    return (
        None,
        -1,
    )


def _restore_inherited_coordinates(
    mol_h: Chem.Mol,
    conf_id: int,
    seed: CoordinateSeed,
) -> None:

    conf = mol_h.GetConformer(
        conf_id
    )

    for atom_idx in np.where(
        seed.inherited_mask
    )[0]:

        xyz = seed.coords[
            atom_idx
        ]

        conf.SetAtomPosition(
            int(
                atom_idx
            ),
            Point3D(
                float(
                    xyz[0]
                ),
                float(
                    xyz[1]
                ),
                float(
                    xyz[2]
                ),
            ),
        )



def _extract_root_coordinates(
    mol: Chem.Mol,
    conf_id: int,
    n_atoms: int,
) -> np.ndarray:
    conf = mol.GetConformer(
        conf_id
    )

    coords = np.empty(
        (
            n_atoms,
            3,
        ),
        dtype=np.float64,
    )

    for atom_idx in range(
        n_atoms
    ):
        pos = conf.GetAtomPosition(
            atom_idx
        )

        coords[
            atom_idx
        ] = (
            float(
                pos.x
            ),
            float(
                pos.y
            ),
            float(
                pos.z
            ),
        )

    return coords


def _fast_geometry_has_severe_clash(
    root: Chem.Mol,
    coords: np.ndarray,
    seed: CoordinateSeed,
    *,
    min_allowed_heavy_distance: float,
    min_allowed_added_nonbonded_distance: float,
) -> bool:
    min_distance = (
        _min_heavy_atom_distance(
            coords
        )
    )

    (
        min_added_nonbonded,
        _min_added_bond,
        _max_added_bond,
    ) = (
        _added_geometry_metrics(
            root,
            coords,
            seed.added_mask,
        )
    )

    if (
        np.isfinite(
            min_distance
        )
        and min_distance
        < float(
            min_allowed_heavy_distance
        )
    ):
        return True

    if (
        min_added_nonbonded
        is not None
        and min_added_nonbonded
        < float(
            min_allowed_added_nonbonded_distance
        )
    ):
        return True

    return False


def _complete_added_atoms_fast(
    root: Chem.Mol,
    seed: CoordinateSeed,
    *,
    random_seed: int,
    max_embed_attempts: int,
    max_opt_iterations: int,
    local_anchor_radius: int,
    local_anchor_max_atoms: int,
    min_allowed_heavy_distance: float,
    min_allowed_added_nonbonded_distance: float,
    require_force_field: bool,
) -> CompletedLigand3D:
    """
    Fast approximate coordinate completion for dataset production.

    Design:
      - embed heavy atoms only (no explicit-H expansion);
      - use only local inherited anchors around the edit;
      - one/few constrained attempts, then one/few unconstrained+align attempts;
      - skip force-field minimization when the embedded geometry already passes
        the coarse clash checks;
      - if needed, run only a short fixed-scaffold minimization as rescue.

    Persistent/inherited atom coordinates remain exact.
    """

    n_atoms = int(
        root.GetNumAtoms()
    )

    # Heavy-atom-only work molecule.  This avoids Chem.AddHs and a much larger
    # distance-geometry / force-field problem.
    work_mol = Chem.Mol(
        root
    )

    inherited_indices = tuple(
        int(i)
        for i in np.where(
            seed.inherited_mask
        )[0]
    )

    local_anchor_indices = (
        _select_local_anchor_indices(
            root,
            seed.inherited_mask,
            seed.added_mask,
            graph_radius=(
                local_anchor_radius
            ),
            max_anchors=(
                local_anchor_max_atoms
            ),
        )
    )

    # Fast strategy 1: local anchors only.
    embedded, conf_id = (
        _try_embed_with_coord_map(
            work_mol,
            _coord_map(
                local_anchor_indices,
                seed,
            ),
            random_seed=(
                random_seed
            ),
            max_attempts=(
                max_embed_attempts
            ),
        )
    )

    embedding_strategy = (
        "fast_local_anchor_heavy_only"
    )

    # Fast strategy 2: unconstrained heavy-atom ETKDG + local rigid alignment.
    if embedded is None:
        embedded, conf_id = (
            _try_unconstrained_embed_and_align(
                work_mol,
                seed,
                local_anchor_indices,
                random_seed=(
                    random_seed
                    + 314159
                ),
                max_attempts=(
                    max_embed_attempts
                ),
            )
        )

        embedding_strategy = (
            "fast_unconstrained_heavy_only_align"
        )

    if embedded is None:
        raise ValueError(
            "Fast 3D embedding failed after local-anchor and "
            "unconstrained heavy-atom strategies."
        )

    work_mol = embedded

    # Persistent coordinates are authoritative.
    _restore_inherited_coordinates(
        work_mol,
        conf_id,
        seed,
    )

    final_coords = (
        _extract_root_coordinates(
            work_mol,
            conf_id,
            n_atoms,
        )
    )

    if not np.all(
        np.isfinite(
            final_coords
        )
    ):
        raise ValueError(
            "Fast completed coordinates contain NaN/Inf."
        )

    needs_rescue = (
        _fast_geometry_has_severe_clash(
            root,
            final_coords,
            seed,
            min_allowed_heavy_distance=(
                min_allowed_heavy_distance
            ),
            min_allowed_added_nonbonded_distance=(
                min_allowed_added_nonbonded_distance
            ),
        )
    )

    force_field_name = None
    optimization_status: Optional[int] = None

    # Most successful ETKDG placements skip FF completely.  A short rescue is
    # used only for coarse clashes, or when the caller explicitly requires FF.
    if (
        needs_rescue
        or require_force_field
    ):
        ff, force_field_name = (
            _build_force_field(
                work_mol,
                conf_id,
            )
        )

        if ff is None:
            if require_force_field:
                raise ValueError(
                    "Neither MMFF94s nor UFF parameters are available."
                )

        else:
            for atom_idx in (
                inherited_indices
            ):
                ff.AddFixedPoint(
                    int(
                        atom_idx
                    )
                )

            ff.Initialize()

            optimization_status = int(
                ff.Minimize(
                    maxIts=(
                        int(
                            max_opt_iterations
                        )
                    )
                )
            )

            _restore_inherited_coordinates(
                work_mol,
                conf_id,
                seed,
            )

            final_coords = (
                _extract_root_coordinates(
                    work_mol,
                    conf_id,
                    n_atoms,
                )
            )

    if not np.all(
        np.isfinite(
            final_coords
        )
    ):
        raise ValueError(
            "Fast completed coordinates contain NaN/Inf."
        )

    inherited_delta = (
        final_coords[
            seed.inherited_mask
        ]
        - np.asarray(
            seed.coords[
                seed.inherited_mask
            ],
            dtype=np.float64,
        )
    )

    inherited_displacements = (
        np.linalg.norm(
            inherited_delta,
            axis=1,
        )
    )

    inherited_rmsd = float(
        np.sqrt(
            np.mean(
                inherited_displacements
                ** 2
            )
        )
    )

    inherited_max = float(
        np.max(
            inherited_displacements
        )
    )

    if inherited_max > 1e-6:
        raise ValueError(
            "Inherited coordinates moved during fast generation: "
            f"max displacement={inherited_max:.6g} Å."
        )

    min_distance = (
        _min_heavy_atom_distance(
            final_coords
        )
    )

    (
        min_added_nonbonded,
        min_added_bond,
        max_added_bond,
    ) = (
        _added_geometry_metrics(
            root,
            final_coords,
            seed.added_mask,
        )
    )

    if (
        np.isfinite(
            min_distance
        )
        and min_distance
        < float(
            min_allowed_heavy_distance
        )
    ):
        raise ValueError(
            "Fast completed structure contains a severe heavy-atom overlap: "
            f"{min_distance:.4f} Å."
        )

    if (
        min_added_nonbonded
        is not None
        and min_added_nonbonded
        < float(
            min_allowed_added_nonbonded_distance
        )
    ):
        raise ValueError(
            "Fast completed structure contains a severe nonbonded clash "
            "involving an added atom: "
            f"{min_added_nonbonded:.4f} Å."
        )

    out = (
        _set_conformer_from_coords(
            root,
            final_coords,
        )
    )

    _copy_identity_props_to_output(
        out,
        seed,
    )

    return CompletedLigand3D(
        mol=out,
        method=(
            "fast_heavy_atom_fixed_scaffold"
        ),
        embedding_strategy=(
            embedding_strategy
        ),
        n_anchor_atoms=len(
            local_anchor_indices
        ),
        force_field=(
            force_field_name
        ),
        optimization_status=(
            optimization_status
        ),
        n_atoms=n_atoms,
        n_inherited=(
            seed.n_inherited
        ),
        n_added=(
            seed.n_added
        ),
        inherited_rmsd=(
            inherited_rmsd
        ),
        inherited_max_displacement=(
            inherited_max
        ),
        min_heavy_atom_distance=(
            min_distance
        ),
        min_added_nonbonded_distance=(
            min_added_nonbonded
        ),
        min_added_bond_distance=(
            min_added_bond
        ),
        max_added_bond_distance=(
            max_added_bond
        ),
    )

def complete_edited_ligand_3d(
    edited_route: SynthesisRoute,
    seed: CoordinateSeed,
    *,
    random_seed: int = 42,
    max_embed_attempts: int = 8,
    max_opt_iterations: int = 1000,
    local_anchor_radius: int = 2,
    local_anchor_max_atoms: int = 12,
    min_allowed_heavy_distance: float = 0.50,
    min_allowed_added_nonbonded_distance: float = 0.50,
    require_force_field: bool = False,
    geometry_mode: str = "robust",
) -> CompletedLigand3D:

    if max_embed_attempts < 1:
        raise ValueError(
            "max_embed_attempts must be >= 1."
        )

    if max_opt_iterations < 1:
        raise ValueError(
            "max_opt_iterations must be >= 1."
        )

    geometry_mode = str(
        geometry_mode
    ).strip().lower()

    if geometry_mode not in {
        "robust",
        "fast",
    }:
        raise ValueError(
            "geometry_mode must be 'robust' or 'fast'."
        )

    edited_route.validate_topology(
        validate_atom_map=True
    )

    root = Chem.Mol(
        edited_route.get_root_mol()
    )

    n_atoms = int(
        root.GetNumAtoms()
    )

    if seed.n_atoms != n_atoms:
        raise ValueError(
            "CoordinateSeed atom count does not match edited root: "
            f"{seed.n_atoms} vs {n_atoms}."
        )

    if not np.all(
        np.isfinite(
            seed.coords[
                seed.inherited_mask
            ]
        )
    ):
        raise ValueError(
            "Inherited seed coordinates contain NaN/Inf."
        )

    if (
        seed.n_added > 0
        and not np.all(
            np.isnan(
                seed.coords[
                    seed.added_mask
                ]
            )
        )
    ):
        raise ValueError(
            "Added atoms must be unplaced before 3D completion."
        )

    for atom in root.GetAtoms():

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
                f"atom_idx={atom_idx}."
            )

        if int(
            route_ink
        ) != int(
            seed.route_ink[
                atom_idx
            ]
        ):
            raise ValueError(
                "CoordinateSeed ROUTE_INK does not match edited root: "
                f"atom_idx={atom_idx}."
            )

        if int(
            atom.GetAtomicNum()
        ) != int(
            seed.atomic_num[
                atom_idx
            ]
        ):
            raise ValueError(
                "CoordinateSeed atomic number does not match edited root: "
                f"atom_idx={atom_idx}."
            )

    # --------------------------------------------------------
    # No added atoms.
    # --------------------------------------------------------

    if seed.n_added == 0:

        final_coords = np.asarray(
            seed.coords,
            dtype=np.float64,
        )

        out = (
            _set_conformer_from_coords(
                root,
                final_coords,
            )
        )

        _copy_identity_props_to_output(
            out,
            seed,
        )

        min_distance = (
            _min_heavy_atom_distance(
                final_coords
            )
        )

        if (
            np.isfinite(
                min_distance
            )
            and min_distance
            < float(
                min_allowed_heavy_distance
            )
        ):
            raise ValueError(
                "Inherited-only structure contains a severe heavy-atom "
                f"overlap: {min_distance:.4f} Å."
            )

        return CompletedLigand3D(
            mol=out,
            method=(
                "inherited_only"
            ),
            embedding_strategy=(
                "none"
            ),
            n_anchor_atoms=0,
            force_field=None,
            optimization_status=None,
            n_atoms=n_atoms,
            n_inherited=(
                seed.n_inherited
            ),
            n_added=0,
            inherited_rmsd=0.0,
            inherited_max_displacement=0.0,
            min_heavy_atom_distance=(
                min_distance
            ),
            min_added_nonbonded_distance=None,
            min_added_bond_distance=None,
            max_added_bond_distance=None,
        )

    # --------------------------------------------------------
    # Added atoms: fast approximate production path.
    # --------------------------------------------------------

    if geometry_mode == "fast":
        return _complete_added_atoms_fast(
            root,
            seed,
            random_seed=(
                random_seed
            ),
            max_embed_attempts=(
                max_embed_attempts
            ),
            max_opt_iterations=(
                max_opt_iterations
            ),
            local_anchor_radius=(
                local_anchor_radius
            ),
            local_anchor_max_atoms=(
                local_anchor_max_atoms
            ),
            min_allowed_heavy_distance=(
                min_allowed_heavy_distance
            ),
            min_allowed_added_nonbonded_distance=(
                min_allowed_added_nonbonded_distance
            ),
            require_force_field=(
                require_force_field
            ),
        )

    # --------------------------------------------------------
    # Added atoms: original robust embedding hierarchy.
    # --------------------------------------------------------

    mol_h = Chem.AddHs(
        root,
        addCoords=False,
    )

    for atom_idx in range(
        n_atoms
    ):
        if (
            mol_h
            .GetAtomWithIdx(
                atom_idx
            )
            .GetAtomicNum()
            != root
            .GetAtomWithIdx(
                atom_idx
            )
            .GetAtomicNum()
        ):
            raise RuntimeError(
                "Chem.AddHs changed heavy-atom ordering."
            )

    inherited_indices = tuple(
        int(i)
        for i in np.where(
            seed.inherited_mask
        )[0]
    )

    local_anchor_indices = (
        _select_local_anchor_indices(
            root,
            seed.inherited_mask,
            seed.added_mask,
            graph_radius=(
                local_anchor_radius
            ),
            max_anchors=(
                local_anchor_max_atoms
            ),
        )
    )

    # Strategy 1: original strict full-scaffold coordMap.
    embedded, conf_id = (
        _try_embed_with_coord_map(
            mol_h,
            _coord_map(
                inherited_indices,
                seed,
            ),
            random_seed=(
                random_seed
            ),
            max_attempts=(
                max_embed_attempts
            ),
        )
    )

    embedding_strategy = (
        "full_scaffold_coordmap"
    )

    # Strategy 2: only anchor local experimental geometry around the edit.
    if embedded is None:
        embedded, conf_id = (
            _try_embed_with_coord_map(
                mol_h,
                _coord_map(
                    local_anchor_indices,
                    seed,
                ),
                random_seed=(
                    random_seed
                    + 271828
                ),
                max_attempts=(
                    max_embed_attempts
                ),
            )
        )

        embedding_strategy = (
            "local_anchor_coordmap"
        )

    # Strategy 3: generate an unconstrained conformer, rigidly align it to the
    # local experimental attachment geometry, then freeze/restore the scaffold.
    if embedded is None:
        embedded, conf_id = (
            _try_unconstrained_embed_and_align(
                mol_h,
                seed,
                local_anchor_indices,
                random_seed=(
                    random_seed
                    + 314159
                ),
                max_attempts=(
                    max_embed_attempts
                ),
            )
        )

        embedding_strategy = (
            "unconstrained_etkdg_local_align"
        )

    if embedded is None:
        raise ValueError(
            "3D embedding failed after all strategies: "
            "full scaffold coordMap, local anchor coordMap, "
            "and unconstrained ETKDG + local alignment."
        )

    mol_h = embedded

    # Enforce the full experimental scaffold exactly before optimization.
    _restore_inherited_coordinates(
        mol_h,
        conf_id,
        seed,
    )

    ff, force_field_name = (
        _build_force_field(
            mol_h,
            conf_id,
        )
    )

    optimization_status: Optional[
        int
    ] = None

    if ff is None:

        if require_force_field:
            raise ValueError(
                "Neither MMFF94s nor UFF parameters are available."
            )

    else:

        for atom_idx in (
            inherited_indices
        ):
            ff.AddFixedPoint(
                int(
                    atom_idx
                )
            )

        ff.Initialize()

        optimization_status = int(
            ff.Minimize(
                maxIts=(
                    int(
                        max_opt_iterations
                    )
                )
            )
        )

    # Hard guarantee: source heavy-atom coordinates are exact in final output.
    _restore_inherited_coordinates(
        mol_h,
        conf_id,
        seed,
    )

    conf = mol_h.GetConformer(
        conf_id
    )

    final_coords = np.empty(
        (
            n_atoms,
            3,
        ),
        dtype=np.float64,
    )

    for atom_idx in range(
        n_atoms
    ):
        pos = conf.GetAtomPosition(
            atom_idx
        )

        final_coords[
            atom_idx
        ] = (
            float(
                pos.x
            ),
            float(
                pos.y
            ),
            float(
                pos.z
            ),
        )

    if not np.all(
        np.isfinite(
            final_coords
        )
    ):
        raise ValueError(
            "Completed heavy-atom coordinates contain NaN/Inf."
        )

    inherited_delta = (
        final_coords[
            seed.inherited_mask
        ]
        - np.asarray(
            seed.coords[
                seed.inherited_mask
            ],
            dtype=np.float64,
        )
    )

    inherited_displacements = (
        np.linalg.norm(
            inherited_delta,
            axis=1,
        )
    )

    inherited_rmsd = float(
        np.sqrt(
            np.mean(
                inherited_displacements
                ** 2
            )
        )
    )

    inherited_max = float(
        np.max(
            inherited_displacements
        )
    )

    if inherited_max > 1e-6:
        raise ValueError(
            "Inherited coordinates moved during constrained generation: "
            f"max displacement={inherited_max:.6g} Å."
        )

    min_distance = (
        _min_heavy_atom_distance(
            final_coords
        )
    )

    (
        min_added_nonbonded,
        min_added_bond,
        max_added_bond,
    ) = (
        _added_geometry_metrics(
            root,
            final_coords,
            seed.added_mask,
        )
    )

    if (
        np.isfinite(
            min_distance
        )
        and min_distance
        < float(
            min_allowed_heavy_distance
        )
    ):
        raise ValueError(
            "Completed structure contains a severe heavy-atom overlap: "
            f"{min_distance:.4f} Å."
        )

    if (
        min_added_nonbonded
        is not None
        and min_added_nonbonded
        < float(
            min_allowed_added_nonbonded_distance
        )
    ):
        raise ValueError(
            "Completed structure contains a severe nonbonded clash "
            "involving an added atom: "
            f"{min_added_nonbonded:.4f} Å."
        )

    out = (
        _set_conformer_from_coords(
            root,
            final_coords,
        )
    )

    _copy_identity_props_to_output(
        out,
        seed,
    )

    return CompletedLigand3D(
        mol=out,
        method=(
            "constrained_fixed_scaffold"
        ),
        embedding_strategy=(
            embedding_strategy
        ),
        n_anchor_atoms=len(
            local_anchor_indices
        ),
        force_field=(
            force_field_name
        ),
        optimization_status=(
            optimization_status
        ),
        n_atoms=n_atoms,
        n_inherited=(
            seed.n_inherited
        ),
        n_added=(
            seed.n_added
        ),
        inherited_rmsd=(
            inherited_rmsd
        ),
        inherited_max_displacement=(
            inherited_max
        ),
        min_heavy_atom_distance=(
            min_distance
        ),
        min_added_nonbonded_distance=(
            min_added_nonbonded
        ),
        min_added_bond_distance=(
            min_added_bond
        ),
        max_added_bond_distance=(
            max_added_bond
        ),
    )


def save_completed_ligand_sdf(
    result: CompletedLigand3D,
    path: str | Path,
) -> None:

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    writer = Chem.SDWriter(
        str(
            path
        )
    )

    try:
        writer.write(
            result.mol
        )
    finally:
        writer.close()


def save_completed_ligand_npz(
    result: CompletedLigand3D,
    path: str | Path,
) -> None:

    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mol = result.mol

    if (
        mol.GetNumConformers()
        != 1
    ):
        raise ValueError(
            "Completed ligand must contain exactly one conformer."
        )

    conf = mol.GetConformer()

    coords = []
    route_inks = []
    orig_atom_idxs = []
    atomic_nums = []
    inherited_mask = []

    for atom in mol.GetAtoms():

        atom_idx = int(
            atom.GetIdx()
        )

        pos = conf.GetAtomPosition(
            atom_idx
        )

        coords.append(
            [
                float(
                    pos.x
                ),
                float(
                    pos.y
                ),
                float(
                    pos.z
                ),
            ]
        )

        route_inks.append(
            int(
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )
        )

        orig_idx = (
            get_atom_int_prop(
                atom,
                ORIG_ATOM_IDX,
            )
        )

        orig_atom_idxs.append(
            -1
            if orig_idx is None
            else int(
                orig_idx
            )
        )

        atomic_nums.append(
            int(
                atom.GetAtomicNum()
            )
        )

        inherited_mask.append(
            orig_idx is not None
        )

    np.savez_compressed(
        path,
        atom_idx=np.arange(
            mol.GetNumAtoms(),
            dtype=np.int32,
        ),
        route_ink=np.asarray(
            route_inks,
            dtype=np.int32,
        ),
        orig_atom_idx=np.asarray(
            orig_atom_idxs,
            dtype=np.int32,
        ),
        atomic_num=np.asarray(
            atomic_nums,
            dtype=np.int16,
        ),
        coords=np.asarray(
            coords,
            dtype=np.float32,
        ),
        inherited_mask=np.asarray(
            inherited_mask,
            dtype=bool,
        ),
    )


__all__ = [
    "CompletedLigand3D",
    "complete_edited_ligand_3d",
    "save_completed_ligand_sdf",
    "save_completed_ligand_npz",
]
