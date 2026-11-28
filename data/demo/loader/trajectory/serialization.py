from __future__ import annotations

import json

import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from retrosynthesis.route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
)

from .atom_identity import (
    TRAJ_ATOM_ID,
)

from .coordinates import (
    TrajectoryCoordinateFrame,
    align_coordinate_frame_to_state,
    load_trajectory_coordinate_frame,
    validate_coordinate_frame_against_state,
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


@dataclass
class LoadedTrajectory:
    root_dir: Path
    manifest: Dict[str, Any]

    states: List[
        TrajectoryState
    ]

    frames: List[
        TrajectoryCoordinateFrame
    ]

    transitions: List[
        TrajectoryTransition
    ]

    @property
    def length(self) -> int:
        return len(
            self.transitions
        )


def _read_json(
    path: Path,
) -> Dict[str, Any]:

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def _branch_reference_from_dict(
    data,
) -> BranchReference | None:

    if data is None:
        return None

    return BranchReference(
        branch_uid=(
            data.get(
                "branch_uid"
            )
        ),
        source_node_id=(
            data.get(
                "source_node_id"
            )
        ),
        root_smiles=(
            data.get(
                "root_smiles"
            )
        ),
    )


def trajectory_action_from_dict(
    data: Dict[
        str,
        Any,
    ],
) -> TrajectoryAction:

    return TrajectoryAction(
        operation=(
            TrajectoryOperation(
                data[
                    "operation"
                ]
            )
        ),
        route_edit_direction=str(
            data[
                "route_edit_direction"
            ]
        ),
        site_traj_atom_ids=tuple(
            int(x)
            for x in (
                data.get(
                    "site_traj_atom_ids",
                    [],
                )
            )
        ),
        site_route_inks_before=tuple(
            int(x)
            for x in (
                data.get(
                    "site_route_inks_before",
                    [],
                )
            )
        ),
        selected_branch_uid=(
            data.get(
                "selected_branch_uid"
            )
        ),
        removed_branch=(
            _branch_reference_from_dict(
                data.get(
                    "removed_branch"
                )
            )
        ),
        added_branch=(
            _branch_reference_from_dict(
                data.get(
                    "added_branch"
                )
            )
        ),
        reaction_template=(
            data.get(
                "reaction_template"
            )
        ),
        operation_metadata=dict(
            data.get(
                "operation_metadata",
                {},
            )
        ),
    )


def inverse_action_from_dict(
    data: Dict[
        str,
        Any,
    ],
) -> InverseAction:

    return InverseAction(
        exact_restore_state_id=str(
            data[
                "exact_restore_state_id"
            ]
        ),
        policy_operation=(
            TrajectoryOperation(
                data[
                    "policy_operation"
                ]
            )
        ),
        site_traj_atom_ids=tuple(
            int(x)
            for x in (
                data.get(
                    "site_traj_atom_ids",
                    [],
                )
            )
        ),
        selected_branch_uid=(
            data.get(
                "selected_branch_uid"
            )
        ),
        removed_branch=(
            _branch_reference_from_dict(
                data.get(
                    "removed_branch"
                )
            )
        ),
        added_branch=(
            _branch_reference_from_dict(
                data.get(
                    "added_branch"
                )
            )
        ),
        reaction_template=(
            data.get(
                "reaction_template"
            )
        ),
        policy_executable=bool(
            data.get(
                "policy_executable",
                False,
            )
        ),
        metadata=dict(
            data.get(
                "metadata",
                {},
            )
        ),
    )


def atom_transition_from_dict(
    data: Dict[
        str,
        Any,
    ],
) -> AtomTransition:

    return AtomTransition(
        surviving_traj_atom_ids=tuple(
            int(x)
            for x in (
                data.get(
                    "surviving_traj_atom_ids",
                    [],
                )
            )
        ),
        removed_traj_atom_ids=tuple(
            int(x)
            for x in (
                data.get(
                    "removed_traj_atom_ids",
                    [],
                )
            )
        ),
        added_traj_atom_ids=tuple(
            int(x)
            for x in (
                data.get(
                    "added_traj_atom_ids",
                    [],
                )
            )
        ),
        parent_route_ink_to_traj_atom_id={
            int(k):
                int(v)
            for k, v in (
                data.get(
                    "parent_route_ink_to_traj_atom_id",
                    {},
                )
                .items()
            )
        },
        child_route_ink_to_traj_atom_id={
            int(k):
                int(v)
            for k, v in (
                data.get(
                    "child_route_ink_to_traj_atom_id",
                    {},
                )
                .items()
            )
        },
    )


def trajectory_transition_from_dict(
    data: Dict[
        str,
        Any,
    ],
) -> TrajectoryTransition:

    return TrajectoryTransition(
        transition_id=str(
            data[
                "transition_id"
            ]
        ),
        parent_state_id=str(
            data[
                "parent_state_id"
            ]
        ),
        child_state_id=str(
            data[
                "child_state_id"
            ]
        ),
        action=(
            trajectory_action_from_dict(
                data[
                    "action"
                ]
            )
        ),
        inverse_action=(
            inverse_action_from_dict(
                data[
                    "inverse_action"
                ]
            )
        ),
        atom_transition=(
            atom_transition_from_dict(
                data[
                    "atom_transition"
                ]
            )
        ),
        score_before=(
            data.get(
                "score_before"
            )
        ),
        score_after=(
            data.get(
                "score_after"
            )
        ),
        metadata=dict(
            data.get(
                "metadata",
                {},
            )
        ),
    )


def _load_saved_trajectory_legacy(
    trajectory_dir: str | Path,
) -> LoadedTrajectory:

    root_dir = (
        Path(
            trajectory_dir
        )
        .expanduser()
        .resolve()
    )

    manifest_path = (
        root_dir
        / "trajectory.json"
    )

    manifest = (
        _read_json(
            manifest_path
        )
    )

    state_records = list(
        manifest.get(
            "states",
            [],
        )
    )

    transition_records = list(
        manifest.get(
            "transitions",
            [],
        )
    )

    states = []
    frames = []

    for index, record in enumerate(
        state_records
    ):

        route_path = (
            root_dir
            / str(
                record[
                    "route_file"
                ]
            )
        )

        coordinate_path = (
            root_dir
            / str(
                record[
                    "coordinate_file"
                ]
            )
        )

        route = (
            SynthesisRoute.load(
                route_path
            )
        )

        parent_transition_id = (
            None
            if index == 0
            else (
                transition_records[
                    index - 1
                ][
                    "transition_id"
                ]
            )
        )

        state = (
            TrajectoryState(
                state_id=str(
                    record[
                        "state_id"
                    ]
                ),
                step_index=int(
                    record[
                        "step_index"
                    ]
                ),
                route=(
                    route
                ),
                next_traj_atom_id=int(
                    record[
                        "next_traj_atom_id"
                    ]
                ),
                parent_transition_id=(
                    parent_transition_id
                ),
                ligand_sdf=str(
                    root_dir
                    / str(
                        record[
                            "ligand_sdf"
                        ]
                    )
                ),
                coordinate_file=str(
                    coordinate_path
                ),
                activity=dict(
                    record.get(
                        "activity",
                        {},
                    )
                ),
                noise_level=(
                    record.get(
                        "noise_level"
                    )
                ),
                metadata={},
            )
        )

        frame = (
            load_trajectory_coordinate_frame(
                coordinate_path
            )
        )

        # route.json is reconstructed from mapped canonical SMILES, so its
        # local RDKit atom_idx order may differ from the order used when the
        # coordinate NPZ was written.  Reindex by persistent TRAJ_ATOM_ID.
        frame = (
            align_coordinate_frame_to_state(
                state,
                frame,
            )
        )

        validate_coordinate_frame_against_state(
            state,
            frame,
        )

        states.append(
            state
        )

        frames.append(
            frame
        )

    transitions = []

    for record in (
        transition_records
    ):

        transition_path = (
            root_dir
            / str(
                record[
                    "file"
                ]
            )
        )

        transition_payload = (
            _read_json(
                transition_path
            )
        )

        transition = (
            trajectory_transition_from_dict(
                transition_payload
            )
        )

        transitions.append(
            transition
        )

    if (
        len(states)
        != len(transitions)
        + 1
    ):
        raise ValueError(
            "Serialized trajectory must contain exactly N+1 states for N "
            "transitions."
        )

    for index, transition in enumerate(
        transitions
    ):

        if (
            transition.parent_state_id
            != states[
                index
            ].state_id
        ):
            raise ValueError(
                "Serialized transition parent_state_id mismatch."
            )

        if (
            transition.child_state_id
            != states[
                index + 1
            ].state_id
        ):
            raise ValueError(
                "Serialized transition child_state_id mismatch."
            )

    if int(
        manifest[
            "trajectory_length"
        ]
    ) != len(
        transitions
    ):
        raise ValueError(
            "Manifest trajectory_length mismatch."
        )

    return LoadedTrajectory(
        root_dir=(
            root_dir
        ),
        manifest=(
            manifest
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
    )



def _frame_identity_from_state(
    state: TrajectoryState,
):
    root = (
        state.route
        .get_root_mol()
    )

    n = int(
        root.GetNumAtoms()
    )

    atom_idx = np.arange(
        n,
        dtype=np.int32,
    )

    route_ink = np.empty(
        n,
        dtype=np.int32,
    )

    traj_atom_id = np.empty(
        n,
        dtype=np.int64,
    )

    orig_atom_idx = np.empty(
        n,
        dtype=np.int32,
    )

    atomic_num = np.empty(
        n,
        dtype=np.int16,
    )

    for atom in root.GetAtoms():
        i = int(
            atom.GetIdx()
        )

        rink = get_atom_int_prop(
            atom,
            ROUTE_INK,
        )

        traj_id = get_atom_int_prop(
            atom,
            TRAJ_ATOM_ID,
        )

        if (
            rink is None
            or traj_id is None
        ):
            raise ValueError(
                "Compact-v3 route atom is missing ROUTE_INK / TRAJ_ATOM_ID."
            )

        orig_idx = get_atom_int_prop(
            atom,
            ORIG_ATOM_IDX,
        )

        route_ink[i] = int(
            rink
        )

        traj_atom_id[i] = int(
            traj_id
        )

        orig_atom_idx[i] = (
            -1
            if orig_idx is None
            else int(
                orig_idx
            )
        )

        atomic_num[i] = int(
            atom.GetAtomicNum()
        )

    return (
        atom_idx,
        route_ink,
        traj_atom_id,
        orig_atom_idx,
        atomic_num,
    )


def _load_saved_trajectory_compact_v3(
    root_dir: Path,
    manifest: Dict[str, Any],
) -> LoadedTrajectory:

    state_records = list(
        manifest.get(
            "states",
            [],
        )
    )

    transition_payloads = list(
        manifest.get(
            "transitions",
            [],
        )
    )

    transitions = [
        trajectory_transition_from_dict(
            payload
        )
        for payload in (
            transition_payloads
        )
    ]

    if (
        len(
            state_records
        )
        != len(
            transitions
        )
        + 1
    ):
        raise ValueError(
            "Compact-v3 trajectory must contain N+1 states for N transitions."
        )

    coordinate_path = (
        root_dir
        / str(
            manifest[
                "coordinate_file"
            ]
        )
    )

    data = np.load(
        coordinate_path,
        allow_pickle=False,
    )

    states = []
    frames = []

    previous_by_traj = None

    for index, record in enumerate(
        state_records
    ):
        route_path = (
            root_dir
            / str(
                record[
                    "route_file"
                ]
            )
        )

        route = (
            SynthesisRoute.load(
                route_path
            )
        )

        parent_transition_id = (
            None
            if index == 0
            else transitions[
                index - 1
            ].transition_id
        )

        state = (
            TrajectoryState(
                state_id=str(
                    record[
                        "state_id"
                    ]
                ),
                step_index=int(
                    record[
                        "step_index"
                    ]
                ),
                route=(
                    route
                ),
                next_traj_atom_id=int(
                    record[
                        "next_traj_atom_id"
                    ]
                ),
                parent_transition_id=(
                    parent_transition_id
                ),
                ligand_sdf=None,
                coordinate_file=str(
                    coordinate_path
                ),
                activity=dict(
                    record.get(
                        "activity",
                        {},
                    )
                ),
                noise_level=(
                    record.get(
                        "noise_level"
                    )
                ),
                metadata=dict(
                    record.get(
                        "metadata",
                        {},
                    )
                ),
            )
        )

        (
            atom_idx,
            route_ink,
            traj_atom_id,
            orig_atom_idx,
            atomic_num,
        ) = (
            _frame_identity_from_state(
                state
            )
        )

        n = int(
            atom_idx.shape[0]
        )

        coords = np.empty(
            (
                n,
                3,
            ),
            dtype=np.float32,
        )

        inherited = np.zeros(
            n,
            dtype=bool,
        )

        added = np.zeros(
            n,
            dtype=bool,
        )

        if index == 0:
            saved_ids = np.asarray(
                data[
                    "s0_traj_atom_id"
                ],
                dtype=np.int64,
            )

            saved_coords = np.asarray(
                data[
                    "s0_coords"
                ],
                dtype=np.float32,
            )

            if (
                saved_coords.shape
                != (
                    saved_ids.shape[0],
                    3,
                )
            ):
                raise ValueError(
                    "Compact-v3 S0 coordinate arrays have inconsistent shapes."
                )

            saved_by_traj = {
                int(
                    traj_id
                ):
                    saved_coords[
                        i
                    ]
                for i, traj_id
                in enumerate(
                    saved_ids
                )
            }

            if (
                set(
                    int(x)
                    for x in traj_atom_id
                )
                != set(
                    saved_by_traj
                )
            ):
                raise ValueError(
                    "Compact-v3 S0 TRAJ_ATOM_ID set mismatch."
                )

            for i, traj_id in enumerate(
                traj_atom_id
            ):
                coords[
                    i
                ] = (
                    saved_by_traj[
                        int(
                            traj_id
                        )
                    ]
                )

        else:
            transition = (
                transitions[
                    index - 1
                ]
            )

            surviving = set(
                int(x)
                for x in (
                    transition
                    .atom_transition
                    .surviving_traj_atom_ids
                )
            )

            added_ids_expected = set(
                int(x)
                for x in (
                    transition
                    .atom_transition
                    .added_traj_atom_ids
                )
            )

            key_prefix = (
                f"step_{index:03d}"
            )

            added_ids_saved = np.asarray(
                data[
                    key_prefix
                    + "_added_traj_atom_id"
                ],
                dtype=np.int64,
            )

            added_coords_saved = np.asarray(
                data[
                    key_prefix
                    + "_added_coords"
                ],
                dtype=np.float32,
            )

            if (
                added_coords_saved.shape
                != (
                    added_ids_saved.shape[0],
                    3,
                )
            ):
                raise ValueError(
                    "Compact-v3 added-coordinate arrays have inconsistent shapes."
                )

            if (
                set(
                    int(x)
                    for x in (
                        added_ids_saved
                    )
                )
                != added_ids_expected
            ):
                raise ValueError(
                    "Compact-v3 saved added IDs disagree with transition metadata."
                )

            added_by_traj = {
                int(
                    traj_id
                ):
                    added_coords_saved[
                        i
                    ]
                for i, traj_id
                in enumerate(
                    added_ids_saved
                )
            }

            if previous_by_traj is None:
                raise ValueError(
                    "Compact-v3 previous coordinate map is unavailable."
                )

            current_ids = set(
                int(x)
                for x in (
                    traj_atom_id
                )
            )

            expected_current = (
                surviving
                | added_ids_expected
            )

            if (
                current_ids
                != expected_current
            ):
                raise ValueError(
                    "Compact-v3 child TRAJ_ATOM_ID set disagrees with "
                    "surviving + added transition IDs."
                )

            for i, traj_id_value in enumerate(
                traj_atom_id
            ):
                traj_id = int(
                    traj_id_value
                )

                if traj_id in surviving:
                    if (
                        traj_id
                        not in previous_by_traj
                    ):
                        raise ValueError(
                            "Surviving TRAJ_ATOM_ID absent from previous "
                            f"coordinate frame: {traj_id}."
                        )

                    coords[
                        i
                    ] = (
                        previous_by_traj[
                            traj_id
                        ]
                    )

                    inherited[
                        i
                    ] = True

                elif traj_id in added_ids_expected:
                    coords[
                        i
                    ] = (
                        added_by_traj[
                            traj_id
                        ]
                    )

                    added[
                        i
                    ] = True

                else:
                    raise ValueError(
                        "Compact-v3 current atom is neither surviving nor added."
                    )

        frame = (
            TrajectoryCoordinateFrame(
                state_id=(
                    state.state_id
                ),
                atom_idx=(
                    atom_idx
                ),
                route_ink=(
                    route_ink
                ),
                traj_atom_id=(
                    traj_atom_id
                ),
                orig_atom_idx=(
                    orig_atom_idx
                ),
                atomic_num=(
                    atomic_num
                ),
                coords=(
                    coords
                ),
                inherited_from_previous_mask=(
                    inherited
                ),
                added_this_step_mask=(
                    added
                ),
                from_experiment_mask=(
                    orig_atom_idx
                    >= 0
                ),
            )
        )

        validate_coordinate_frame_against_state(
            state,
            frame,
        )

        previous_by_traj = {
            int(
                traj_id
            ):
                np.asarray(
                    frame.coords[
                        i
                    ],
                    dtype=np.float32,
                ).copy()
            for i, traj_id
            in enumerate(
                frame.traj_atom_id
            )
        }

        states.append(
            state
        )

        frames.append(
            frame
        )

    for index, transition in enumerate(
        transitions
    ):
        if (
            transition.parent_state_id
            != states[
                index
            ].state_id
        ):
            raise ValueError(
                "Compact-v3 transition parent_state_id mismatch."
            )

        if (
            transition.child_state_id
            != states[
                index + 1
            ].state_id
        ):
            raise ValueError(
                "Compact-v3 transition child_state_id mismatch."
            )

    if int(
        manifest[
            "trajectory_length"
        ]
    ) != len(
        transitions
    ):
        raise ValueError(
            "Compact-v3 manifest trajectory_length mismatch."
        )

    return LoadedTrajectory(
        root_dir=(
            root_dir
        ),
        manifest=(
            manifest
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
    )


def load_saved_trajectory(
    trajectory_dir: str | Path,
) -> LoadedTrajectory:
    """
    Load both legacy schema-v1 trajectories and compact_v3 trajectories.
    """

    root_dir = (
        Path(
            trajectory_dir
        )
        .expanduser()
        .resolve()
    )

    manifest_path = (
        root_dir
        / "trajectory.json"
    )

    manifest = (
        _read_json(
            manifest_path
        )
    )

    storage_format = str(
        manifest.get(
            "storage_format",
            "legacy",
        )
    ).strip().lower()

    schema_version = int(
        manifest.get(
            "schema_version",
            1,
        )
    )

    if (
        storage_format
        == "compact_v3"
        or schema_version >= 3
    ):
        return _load_saved_trajectory_compact_v3(
            root_dir,
            manifest,
        )

    return _load_saved_trajectory_legacy(
        root_dir
    )


__all__ = [
    "LoadedTrajectory",
    "trajectory_action_from_dict",
    "inverse_action_from_dict",
    "atom_transition_from_dict",
    "trajectory_transition_from_dict",
    "load_saved_trajectory",
]
