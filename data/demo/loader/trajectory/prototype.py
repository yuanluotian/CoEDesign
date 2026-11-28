from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Geometry import Point3D

from retrosynthesis.edit_dataset import (
    EditDatasetGenerator,
)
from retrosynthesis.route import (
    SynthesisRoute,
)
from retrosynthesis.route_edit import (
    EditDirection,
)

from .chemical_inverse import (
    execute_policy_inverse_candidates,
    select_parent_recovering_candidate,
)
from .coordinates import (
    TrajectoryCoordinateFrame,
    build_initial_trajectory_coordinate_frame,
    complete_child_trajectory_coordinates,
    save_trajectory_coordinate_frame,
    validate_coordinate_frame_against_state,
)
from .transition_builder import (
    build_trajectory_transition,
)
from .types import (
    TrajectoryState,
    TrajectoryTransition,
)
from .atom_identity import (
    initialize_trajectory_state,
)


@dataclass(frozen=True)
class TrajectoryPrototypeConfig:
    length: int = 3

    direction_order: Tuple[
        EditDirection,
        ...,
    ] = (
        EditDirection.REPLACEMENT,
        EditDirection.EXTENSION,
        EditDirection.REMOVAL,
    )

    require_all_directions: bool = False

    max_sites_per_state: int = 12
    max_results_per_site_direction: int = 4

    seed: int = 42

    max_embed_attempts: int = 8
    max_opt_iterations: int = 1000

    local_anchor_radius: int = 2
    local_anchor_max_atoms: int = 12

    min_allowed_heavy_distance: float = 0.50
    min_allowed_added_nonbonded_distance: float = 0.50

    require_force_field: bool = False


@dataclass
class BuiltTrajectory:
    source_route_path: str
    source_coordinate_npz: str

    states: List[
        TrajectoryState
    ]

    frames: List[
        TrajectoryCoordinateFrame
    ]

    transitions: List[
        TrajectoryTransition
    ]

    geometry_summaries: List[
        Dict[str, object]
    ]

    @property
    def length(self) -> int:
        return len(
            self.transitions
        )

    @property
    def action_sequence(
        self,
    ) -> Tuple[str, ...]:
        return tuple(
            transition
            .action
            .operation
            .value
            for transition
            in self.transitions
        )


def _canonical_root_smiles(
    route: SynthesisRoute,
) -> str:

    return Chem.MolToSmiles(
        route.get_root_mol(),
        canonical=True,
        isomericSmiles=True,
    )


def _stable_step_seed(
    global_seed: int,
    *,
    source_route_path: str,
    step_index: int,
    child_smiles: str,
) -> int:

    payload = (
        f"{int(global_seed)}|"
        f"{source_route_path}|"
        f"{int(step_index)}|"
        f"{child_smiles}"
    )

    digest = hashlib.sha256(
        payload.encode(
            "utf-8"
        )
    ).hexdigest()

    return max(
        1,
        int(
            digest[:8],
            16,
        )
        % 2147483646,
    )


def _result_sort_key(
    result,
):

    return (
        _canonical_root_smiles(
            result.route
        ),
        result.branch_uid
        or "",
        tuple(
            int(x)
            for x in (
                result
                .site
                .root_atom_indices
            )
        ),
    )


class RealTrajectoryPrototypeBuilder:
    """
    Build one REAL multi-step synthesis-route trajectory.

    This is intentionally a prototype / integration layer:
      - chemistry proposals come from the already-frozen EditDatasetGenerator;
      - every accepted edge is converted into TrajectoryTransition;
      - every accepted edge must pass real chemistry-level inverse recovery;
      - coordinates propagate from the immediately previous state;
      - backtracking is used if a locally valid edit blocks later steps.

    No activity oracle is used yet.
    """

    def __init__(
        self,
        generator: EditDatasetGenerator,
        *,
        config: TrajectoryPrototypeConfig | None = None,
    ) -> None:

        self.generator = (
            generator
        )

        self.config = (
            config
            if config is not None
            else TrajectoryPrototypeConfig()
        )

        if (
            self.config.length
            < 1
        ):
            raise ValueError(
                "Trajectory length must be >= 1."
            )

    def _generate_direction(
        self,
        route: SynthesisRoute,
        atom_idx: int,
        direction: EditDirection,
    ):
        if (
            direction
            == EditDirection.REMOVAL
        ):
            return (
                self.generator
                ._generate_removal(
                    route,
                    atom_idx,
                )
            )

        if (
            direction
            == EditDirection.REPLACEMENT
        ):
            return (
                self.generator
                ._generate_replacement(
                    route,
                    atom_idx,
                )
            )

        if (
            direction
            == EditDirection.EXTENSION
        ):
            return (
                self.generator
                ._generate_extension(
                    route,
                    atom_idx,
                )
            )

        raise ValueError(
            f"Unsupported edit direction: {direction}"
        )

    def _ordered_directions(
        self,
        used: set[
            EditDirection
        ],
    ) -> Tuple[
        EditDirection,
        ...,
    ]:
        """
        Prefer unused directions first, while remaining deterministic.
        """

        order = tuple(
            EditDirection(x)
            for x in (
                self.config
                .direction_order
            )
        )

        return tuple(
            sorted(
                order,
                key=lambda direction: (
                    direction in used,
                    order.index(
                        direction
                    ),
                ),
            )
        )

    def _candidate_edges(
        self,
        current_state: TrajectoryState,
        *,
        used_directions: set[
            EditDirection
        ],
        seen_smiles: set[str],
    ):
        directions = (
            self._ordered_directions(
                used_directions
            )
        )

        supports = (
            self.generator
            .build_site_support(
                current_state.route,
                directions=(
                    directions
                ),
            )
        )

        supports = sorted(
            supports,
            key=lambda support: (
                int(
                    support.atom_idx
                ),
            ),
        )[
            :
            self.config
            .max_sites_per_state
        ]

        for direction in directions:

            for support in supports:

                if (
                    direction
                    not in set(
                        support.directions
                    )
                ):
                    continue

                atom_idx = int(
                    support.atom_idx
                )

                try:
                    results = (
                        self._generate_direction(
                            current_state.route,
                            atom_idx,
                            direction,
                        )
                    )
                except Exception:
                    continue

                results = sorted(
                    results,
                    key=(
                        _result_sort_key
                    ),
                )[
                    :
                    self.config
                    .max_results_per_site_direction
                ]

                for result in results:

                    child_smiles = (
                        _canonical_root_smiles(
                            result.route
                        )
                    )

                    if (
                        child_smiles
                        in seen_smiles
                    ):
                        continue

                    yield (
                        direction,
                        atom_idx,
                        result,
                        child_smiles,
                    )

    def build(
        self,
        source_route_path: str | Path,
        source_coordinate_npz: str | Path,
    ) -> BuiltTrajectory:

        source_route_path = (
            Path(
                source_route_path
            )
            .expanduser()
            .resolve()
        )

        source_coordinate_npz = (
            Path(
                source_coordinate_npz
            )
            .expanduser()
            .resolve()
        )

        source_route = (
            SynthesisRoute.load(
                source_route_path
            )
        )

        source_route.validate_topology(
            validate_atom_map=True
        )

        state0 = (
            initialize_trajectory_state(
                source_route,
                state_id="S000",
                step_index=0,
                noise_level=0.0,
            )
        )

        frame0 = (
            build_initial_trajectory_coordinate_frame(
                state0,
                source_coordinate_npz,
            )
        )

        validate_coordinate_frame_against_state(
            state0,
            frame0,
        )

        initial_smiles = (
            _canonical_root_smiles(
                state0.route
            )
        )

        states = [
            state0
        ]

        frames = [
            frame0
        ]

        transitions = []
        geometry_summaries = []

        success = (
            self._search(
                source_route_path=str(
                    source_route_path
                ),
                states=states,
                frames=frames,
                transitions=transitions,
                geometry_summaries=(
                    geometry_summaries
                ),
                used_directions=set(),
                seen_smiles={
                    initial_smiles
                },
            )
        )

        if not success:
            raise RuntimeError(
                "Could not construct a complete real trajectory with "
                f"length={self.config.length} from {source_route_path}."
            )

        return BuiltTrajectory(
            source_route_path=str(
                source_route_path
            ),
            source_coordinate_npz=str(
                source_coordinate_npz
            ),
            states=states,
            frames=frames,
            transitions=transitions,
            geometry_summaries=(
                geometry_summaries
            ),
        )

    def _search(
        self,
        *,
        source_route_path: str,
        states: List[
            TrajectoryState
        ],
        frames: List[
            TrajectoryCoordinateFrame
        ],
        transitions: List[
            TrajectoryTransition
        ],
        geometry_summaries: List[
            Dict[str, object]
        ],
        used_directions: set[
            EditDirection
        ],
        seen_smiles: set[str],
    ) -> bool:

        step_index = len(
            transitions
        )

        if (
            step_index
            >= self.config.length
        ):
            if (
                self.config
                .require_all_directions
            ):
                requested = set(
                    EditDirection(x)
                    for x in (
                        self.config
                        .direction_order
                    )
                )

                if not (
                    requested
                    <= used_directions
                ):
                    return False

            return True

        current_state = (
            states[-1]
        )

        current_frame = (
            frames[-1]
        )

        for (
            direction,
            _atom_idx,
            result,
            child_smiles,
        ) in (
            self._candidate_edges(
                current_state,
                used_directions=(
                    used_directions
                ),
                seen_smiles=(
                    seen_smiles
                ),
            )
        ):

            transition_id = (
                f"A{step_index:03d}"
            )

            child_state_id = (
                f"S{step_index + 1:03d}"
            )

            try:
                (
                    child_state,
                    transition,
                ) = (
                    build_trajectory_transition(
                        current_state,
                        result,
                        transition_id=(
                            transition_id
                        ),
                        child_state_id=(
                            child_state_id
                        ),
                        child_noise_level=(
                            float(
                                step_index
                                + 1
                            )
                            / float(
                                self.config
                                .length
                            )
                        ),
                    )
                )

                (
                    child_frame,
                    geometry,
                ) = (
                    complete_child_trajectory_coordinates(
                        current_state,
                        current_frame,
                        child_state,
                        transition,
                        random_seed=(
                            _stable_step_seed(
                                self.config.seed,
                                source_route_path=(
                                    source_route_path
                                ),
                                step_index=(
                                    step_index
                                ),
                                child_smiles=(
                                    child_smiles
                                ),
                            )
                        ),
                        max_embed_attempts=(
                            self.config
                            .max_embed_attempts
                        ),
                        max_opt_iterations=(
                            self.config
                            .max_opt_iterations
                        ),
                        local_anchor_radius=(
                            self.config
                            .local_anchor_radius
                        ),
                        local_anchor_max_atoms=(
                            self.config
                            .local_anchor_max_atoms
                        ),
                        min_allowed_heavy_distance=(
                            self.config
                            .min_allowed_heavy_distance
                        ),
                        min_allowed_added_nonbonded_distance=(
                            self.config
                            .min_allowed_added_nonbonded_distance
                        ),
                        require_force_field=(
                            self.config
                            .require_force_field
                        ),
                    )
                )

                inverse_candidates = (
                    execute_policy_inverse_candidates(
                        child_state,
                        transition,
                    )
                )

                if not inverse_candidates:
                    continue

                # Parent is used only as an audit target, never to construct
                # the chemical inverse candidates.
                select_parent_recovering_candidate(
                    inverse_candidates,
                    current_state,
                )

            except Exception:
                continue

            states.append(
                child_state
            )

            frames.append(
                child_frame
            )

            transitions.append(
                transition
            )

            geometry_summaries.append(
                geometry
                .summary_dict()
            )

            next_used = set(
                used_directions
            )

            next_used.add(
                direction
            )

            next_seen = set(
                seen_smiles
            )

            next_seen.add(
                child_smiles
            )

            if self._search(
                source_route_path=(
                    source_route_path
                ),
                states=(
                    states
                ),
                frames=(
                    frames
                ),
                transitions=(
                    transitions
                ),
                geometry_summaries=(
                    geometry_summaries
                ),
                used_directions=(
                    next_used
                ),
                seen_smiles=(
                    next_seen
                ),
            ):
                return True

            geometry_summaries.pop()
            transitions.pop()
            frames.pop()
            states.pop()

        return False


def _mol_with_frame(
    state: TrajectoryState,
    frame: TrajectoryCoordinateFrame,
) -> Chem.Mol:

    validate_coordinate_frame_against_state(
        state,
        frame,
    )

    mol = Chem.Mol(
        state
        .route
        .get_root_mol()
    )

    mol.RemoveAllConformers()

    conf = Chem.Conformer(
        mol.GetNumAtoms()
    )

    conf.Set3D(
        True
    )

    for atom_idx, xyz in enumerate(
        frame.coords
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

    mol.AddConformer(
        conf,
        assignId=True,
    )

    return mol


def _write_json(
    path: Path,
    data,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def _save_built_trajectory_legacy(
    trajectory: BuiltTrajectory,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:

    output_dir = (
        Path(
            output_dir
        )
        .expanduser()
        .resolve()
    )

    if (
        overwrite
        and output_dir.exists()
    ):
        shutil.rmtree(
            output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    states_dir = (
        output_dir
        / "states"
    )

    transitions_dir = (
        output_dir
        / "transitions"
    )

    state_records = []

    for index, (
        state,
        frame,
    ) in enumerate(
        zip(
            trajectory.states,
            trajectory.frames,
        )
    ):

        state_dir = (
            states_dir
            / f"{index:03d}"
        )

        state_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        route_path = (
            state_dir
            / "route.json"
        )

        coords_path = (
            state_dir
            / "ligand_coords.npz"
        )

        sdf_path = (
            state_dir
            / "ligand.sdf"
        )

        state.route.save(
            route_path
        )

        save_trajectory_coordinate_frame(
            frame,
            coords_path,
        )

        mol = (
            _mol_with_frame(
                state,
                frame,
            )
        )

        writer = Chem.SDWriter(
            str(
                sdf_path
            )
        )

        try:
            writer.write(
                mol
            )
        finally:
            writer.close()

        state_record = {
            "state_id":
                state.state_id,
            "step_index":
                int(
                    state.step_index
                ),
            "root_smiles":
                _canonical_root_smiles(
                    state.route
                ),
            "n_atoms":
                int(
                    frame.n_atoms
                ),
            "n_from_experiment":
                int(
                    frame.n_from_experiment
                ),
            "n_inherited_from_previous":
                int(
                    frame.n_inherited_from_previous
                ),
            "n_added_this_step":
                int(
                    frame.n_added_this_step
                ),
            "next_traj_atom_id":
                int(
                    state.next_traj_atom_id
                ),
            "noise_level":
                state.noise_level,
            "route_file":
                str(
                    route_path.relative_to(
                        output_dir
                    )
                ),
            "coordinate_file":
                str(
                    coords_path.relative_to(
                        output_dir
                    )
                ),
            "ligand_sdf":
                str(
                    sdf_path.relative_to(
                        output_dir
                    )
                ),
        }

        _write_json(
            state_dir
            / "state.json",
            state_record,
        )

        state_records.append(
            state_record
        )

    transition_records = []

    for index, transition in enumerate(
        trajectory.transitions
    ):

        transition_path = (
            transitions_dir
            / (
                f"{index:03d}_to_"
                f"{index + 1:03d}.json"
            )
        )

        record = (
            transition.to_dict()
        )

        record[
            "geometry"
        ] = dict(
            trajectory
            .geometry_summaries[
                index
            ]
        )

        _write_json(
            transition_path,
            record,
        )

        transition_records.append(
            {
                "transition_id":
                    transition
                    .transition_id,
                "file":
                    str(
                        transition_path
                        .relative_to(
                            output_dir
                        )
                    ),
                "operation":
                    transition
                    .action
                    .operation
                    .value,
                "route_edit_direction":
                    transition
                    .action
                    .route_edit_direction,
                "selected_branch_uid":
                    transition
                    .action
                    .selected_branch_uid,
                "inverse_operation":
                    transition
                    .inverse_action
                    .policy_operation
                    .value,
                "inverse_policy_executable":
                    bool(
                        transition
                        .inverse_action
                        .policy_executable
                    ),
            }
        )

    manifest = {
        "schema_version":
            1,
        "source_route":
            trajectory
            .source_route_path,
        "source_coordinate_npz":
            trajectory
            .source_coordinate_npz,
        "trajectory_length":
            trajectory.length,
        "action_sequence":
            list(
                trajectory
                .action_sequence
            ),
        "states":
            state_records,
        "transitions":
            transition_records,
    }

    manifest_path = (
        output_dir
        / "trajectory.json"
    )

    _write_json(
        manifest_path,
        manifest,
    )

    return manifest_path



def _write_coordinate_deltas_v3(
    trajectory: BuiltTrajectory,
    path: Path,
) -> None:
    """
    Store S0 coordinates once, then only coordinates for atoms that first
    appear in each later root state.

    Arrays are intentionally stored with np.savez (ZIP_STORED), not
    np.savez_compressed. The production dataset is compressed at the outer
    tar.zst shard layer, where Zstandard can exploit redundancy across arrays
    and trajectories.
    """

    if (
        len(
            trajectory.frames
        )
        != len(
            trajectory.states
        )
    ):
        raise ValueError(
            "Trajectory states / coordinate frames length mismatch."
        )

    if (
        len(
            trajectory.transitions
        )
        + 1
        != len(
            trajectory.states
        )
    ):
        raise ValueError(
            "Trajectory must contain N+1 states for N transitions."
        )

    arrays = {}

    frame0 = trajectory.frames[0]

    arrays[
        "s0_traj_atom_id"
    ] = np.asarray(
        frame0.traj_atom_id,
        dtype=np.int64,
    )

    arrays[
        "s0_coords"
    ] = np.asarray(
        frame0.coords,
        dtype=np.float32,
    )

    for step_index in range(
        1,
        len(
            trajectory.frames
        ),
    ):
        frame = (
            trajectory.frames[
                step_index
            ]
        )

        transition = (
            trajectory.transitions[
                step_index - 1
            ]
        )

        added_ids = tuple(
            int(x)
            for x in (
                transition
                .atom_transition
                .added_traj_atom_ids
            )
        )

        by_traj = (
            frame.traj_id_to_index()
        )

        missing = [
            traj_id
            for traj_id in added_ids
            if traj_id not in by_traj
        ]

        if missing:
            raise ValueError(
                "Added TRAJ_ATOM_ID absent from child coordinate frame: "
                f"{missing}."
            )

        key_prefix = (
            f"step_{step_index:03d}"
        )

        arrays[
            key_prefix
            + "_added_traj_atom_id"
        ] = np.asarray(
            added_ids,
            dtype=np.int64,
        )

        if added_ids:
            arrays[
                key_prefix
                + "_added_coords"
            ] = np.asarray(
                [
                    frame.coords[
                        by_traj[
                            traj_id
                        ]
                    ]
                    for traj_id
                    in added_ids
                ],
                dtype=np.float32,
            )
        else:
            arrays[
                key_prefix
                + "_added_coords"
            ] = np.empty(
                (
                    0,
                    3,
                ),
                dtype=np.float32,
            )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez(
        path,
        **arrays,
    )


def _save_built_trajectory_compact_v3(
    trajectory: BuiltTrajectory,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Compact semantic-lossless trajectory storage.

    Kept exactly:
      - one complete route.json for every state;
      - all transition/action/inverse/atom-correspondence metadata;
      - S0 coordinates;
      - exact float32 coordinates for every atom introduced later.

    Removed as redundant:
      - per-state SDF files;
      - per-state state.json files;
      - per-transition JSON files;
      - repeated inherited coordinates.

    Full coordinates for every state are exactly reconstructible because
    persistent TRAJ_ATOM_ID coordinates are invariant across adjacent states.
    """

    output_dir = (
        Path(
            output_dir
        )
        .expanduser()
        .resolve()
    )

    if (
        overwrite
        and output_dir.exists()
    ):
        shutil.rmtree(
            output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    routes_dir = (
        output_dir
        / "routes"
    )

    routes_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    state_records = []

    for index, (
        state,
        frame,
    ) in enumerate(
        zip(
            trajectory.states,
            trajectory.frames,
        )
    ):
        validate_coordinate_frame_against_state(
            state,
            frame,
        )

        route_path = (
            routes_dir
            / f"{index:03d}.json"
        )

        state.route.save(
            route_path
        )

        state_records.append(
            {
                "state_id":
                    state.state_id,
                "step_index":
                    int(
                        state.step_index
                    ),
                "root_smiles":
                    _canonical_root_smiles(
                        state.route
                    ),
                "n_atoms":
                    int(
                        frame.n_atoms
                    ),
                "n_from_experiment":
                    int(
                        frame.n_from_experiment
                    ),
                "n_inherited_from_previous":
                    int(
                        frame.n_inherited_from_previous
                    ),
                "n_added_this_step":
                    int(
                        frame.n_added_this_step
                    ),
                "next_traj_atom_id":
                    int(
                        state.next_traj_atom_id
                    ),
                "noise_level":
                    state.noise_level,
                "activity":
                    dict(
                        state.activity
                    ),
                "metadata":
                    dict(
                        state.metadata
                    ),
                "route_file":
                    str(
                        route_path.relative_to(
                            output_dir
                        )
                    ),
            }
        )

    coordinate_path = (
        output_dir
        / "coordinates.npz"
    )

    _write_coordinate_deltas_v3(
        trajectory,
        coordinate_path,
    )

    transition_records = []

    for index, transition in enumerate(
        trajectory.transitions
    ):
        record = (
            transition.to_dict()
        )

        record[
            "geometry"
        ] = dict(
            trajectory
            .geometry_summaries[
                index
            ]
        )

        transition_records.append(
            record
        )

    manifest = {
        "schema_version":
            3,
        "storage_format":
            "compact_v3",
        "coordinate_encoding":
            "s0_full_plus_added_atom_deltas",
        "coordinate_dtype":
            "float32",
        "source_route":
            trajectory
            .source_route_path,
        "source_coordinate_npz":
            trajectory
            .source_coordinate_npz,
        "trajectory_length":
            trajectory.length,
        "action_sequence":
            list(
                trajectory
                .action_sequence
            ),
        "coordinate_file":
            str(
                coordinate_path.relative_to(
                    output_dir
                )
            ),
        "states":
            state_records,
        "transitions":
            transition_records,
    }

    manifest_path = (
        output_dir
        / "trajectory.json"
    )

    _write_json(
        manifest_path,
        manifest,
    )

    return manifest_path


def save_built_trajectory(
    trajectory: BuiltTrajectory,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
    storage_format: str = "legacy",
) -> Path:
    """
    Save a trajectory.

    storage_format:
      legacy      original per-state/per-transition layout
      compact_v3  compact semantic-lossless layout
    """

    storage_format = str(
        storage_format
    ).strip().lower()

    if storage_format == "legacy":
        return _save_built_trajectory_legacy(
            trajectory,
            output_dir,
            overwrite=(
                overwrite
            ),
        )

    if storage_format == "compact_v3":
        return _save_built_trajectory_compact_v3(
            trajectory,
            output_dir,
            overwrite=(
                overwrite
            ),
        )

    raise ValueError(
        "storage_format must be 'legacy' or 'compact_v3'."
    )


__all__ = [
    "TrajectoryPrototypeConfig",
    "BuiltTrajectory",
    "RealTrajectoryPrototypeBuilder",
    "save_built_trajectory",
]
