from __future__ import annotations

from copy import deepcopy
from typing import Dict, Tuple

from retrosynthesis.edit_result import (
    RootAtomCorrespondence,
)
from retrosynthesis.route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
    SynthesisRoute,
    clear_atom_prop,
    get_atom_int_prop,
    set_atom_prop,
)

from .types import (
    AtomTransition,
    TrajectoryState,
)


TRAJ_ATOM_ID = "TRAJ_ATOM_ID"


def _root_route_ink_to_atom_idx(
    route: SynthesisRoute,
) -> Dict[int, int]:

    mapping = {}

    for atom in (
        route
        .get_root_mol()
        .GetAtoms()
    ):
        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if route_ink is None:
            raise ValueError(
                "Root atom is missing ROUTE_INK: "
                f"atom_idx={atom.GetIdx()}."
            )

        route_ink = int(
            route_ink
        )

        if route_ink in mapping:
            raise ValueError(
                "Duplicate ROUTE_INK in route root: "
                f"{route_ink}."
            )

        mapping[
            route_ink
        ] = int(
            atom.GetIdx()
        )

    return mapping


def root_route_ink_to_traj_atom_id(
    route: SynthesisRoute,
    *,
    require_complete: bool = True,
) -> Dict[int, int]:

    result = {}

    for atom in (
        route
        .get_root_mol()
        .GetAtoms()
    ):
        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        traj_id = (
            get_atom_int_prop(
                atom,
                TRAJ_ATOM_ID,
            )
        )

        if route_ink is None:
            raise ValueError(
                "Root atom is missing ROUTE_INK."
            )

        if traj_id is None:
            if require_complete:
                raise ValueError(
                    "Root atom is missing TRAJ_ATOM_ID: "
                    f"atom_idx={atom.GetIdx()}, "
                    f"ROUTE_INK={route_ink}."
                )
            continue

        result[
            int(
                route_ink
            )
        ] = int(
            traj_id
        )

    if (
        require_complete
        and len(result)
        != route.get_root_mol().GetNumAtoms()
    ):
        raise ValueError(
            "Incomplete TRAJ_ATOM_ID coverage on route root."
        )

    if (
        len(
            set(
                result.values()
            )
        )
        != len(
            result
        )
    ):
        raise ValueError(
            "TRAJ_ATOM_ID values are not unique on route root."
        )

    return result



def route_route_ink_to_traj_atom_id(
    route: SynthesisRoute,
) -> Dict[int, int]:
    """
    Collect every TRAJ_ATOM_ID already attached anywhere in the route.

    This is intentionally broader than the current root.

    Why this matters
    ----------------
    A forward chemical edit can remove a parent-state atom from the current
    ligand while the preserved synthesis subtree still contains that atom.
    Example:

        parent: C-Cl
        ATTACH branch -> child: C-O-R

    The parent Cl is absent from the CHILD root, but it still exists in the
    preserved source subtree below the new extension reaction.  Its
    TRAJ_ATOM_ID must remain there so inverse DETACH can recover the exact
    parent identity instead of allocating a new atom ID.

    ROUTE_INK is route-global lineage identity, so repeated occurrences of one
    ROUTE_INK must carry the same TRAJ_ATOM_ID whenever annotated.
    """

    result: Dict[int, int] = {}

    for node in route.iter_mol_nodes():

        for atom in node.GetAtoms():

            route_ink = get_atom_int_prop(
                atom,
                ROUTE_INK,
            )

            traj_id = get_atom_int_prop(
                atom,
                TRAJ_ATOM_ID,
            )

            if route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} missing ROUTE_INK."
                )

            if traj_id is None:
                continue

            route_ink = int(
                route_ink
            )

            traj_id = int(
                traj_id
            )

            existing = result.get(
                route_ink
            )

            if (
                existing is not None
                and existing != traj_id
            ):
                raise ValueError(
                    "Inconsistent TRAJ_ATOM_ID for one ROUTE_INK across "
                    "the synthesis route: "
                    f"ROUTE_INK={route_ink}, "
                    f"observed={existing} and {traj_id}."
                )

            result[
                route_ink
            ] = traj_id

    return result


def traj_atom_id_to_orig_atom_idx(
    route: SynthesisRoute,
) -> Dict[int, int]:
    """
    Collect persistent original-PDBBind identity across the whole route.

    Historical lineages may be absent from the current ligand root but can
    reappear after an inverse chemical operation, so root-only collection is
    insufficient for reversible trajectories.
    """

    result: Dict[int, int] = {}

    for node in route.iter_mol_nodes():

        for atom in node.GetAtoms():

            traj_id = get_atom_int_prop(
                atom,
                TRAJ_ATOM_ID,
            )

            orig_idx = get_atom_int_prop(
                atom,
                ORIG_ATOM_IDX,
            )

            if (
                traj_id is None
                or orig_idx is None
            ):
                continue

            traj_id = int(
                traj_id
            )

            orig_idx = int(
                orig_idx
            )

            existing = result.get(
                traj_id
            )

            if (
                existing is not None
                and existing != orig_idx
            ):
                raise ValueError(
                    "Inconsistent ORIG_ATOM_IDX for one TRAJ_ATOM_ID "
                    "across the synthesis route: "
                    f"TRAJ_ATOM_ID={traj_id}, "
                    f"observed={existing} and {orig_idx}."
                )

            result[
                traj_id
            ] = orig_idx

    return result


def _apply_identity_to_route_lineages(
    route: SynthesisRoute,
    *,
    route_ink_to_traj: Dict[int, int],
    traj_to_orig: Dict[int, int],
) -> None:
    """
    Attach trajectory identity to every known trajectory lineage in the route.

    The mapping may include lineages that are absent from the CURRENT ligand
    root but remain in preserved synthesis subtrees.  Keeping those identities
    is required for exact chemical inverse execution.

    Truly precursor-only ROUTE_INKs that have never appeared in a trajectory
    ligand state still receive no TRAJ_ATOM_ID.
    """

    for node in (
        route.iter_mol_nodes()
    ):

        for atom in (
            node.GetAtoms()
        ):
            clear_atom_prop(
                atom,
                TRAJ_ATOM_ID,
            )

            # ORIG_ATOM_IDX may be present on historical/root atoms from older
            # states. Rebuild it from trajectory identity so added atoms never
            # accidentally inherit an original-PDBBind identity.
            clear_atom_prop(
                atom,
                ORIG_ATOM_IDX,
            )

            route_ink = (
                get_atom_int_prop(
                    atom,
                    ROUTE_INK,
                )
            )

            if route_ink is None:
                raise ValueError(
                    f"{node.get_id()} atom "
                    f"{atom.GetIdx()} missing ROUTE_INK."
                )

            traj_id = (
                route_ink_to_traj.get(
                    int(
                        route_ink
                    )
                )
            )

            if traj_id is None:
                continue

            set_atom_prop(
                atom,
                TRAJ_ATOM_ID,
                int(
                    traj_id
                ),
            )

            orig_idx = (
                traj_to_orig.get(
                    int(
                        traj_id
                    )
                )
            )

            if orig_idx is not None:
                set_atom_prop(
                    atom,
                    ORIG_ATOM_IDX,
                    int(
                        orig_idx
                    ),
                )


def initialize_trajectory_state(
    route: SynthesisRoute,
    *,
    state_id: str = "S000",
    step_index: int = 0,
    ligand_sdf: str | None = None,
    coordinate_file: str | None = None,
    activity: Dict | None = None,
    noise_level: float | None = 0.0,
) -> TrajectoryState:
    """
    Initialize S0.

    TRAJ_ATOM_ID is dense and deterministic on the current root:
        1 .. N

    It is independent of ORIG_ATOM_IDX because the latter can contain gaps
    inherited from the original explicit-H PDBBind representation.
    """

    route_copy = deepcopy(
        route
    )

    route_copy.validate_topology(
        validate_atom_map=True
    )

    root = (
        route_copy.get_root_mol()
    )

    route_to_traj = {}
    traj_to_orig = {}

    for atom in (
        root.GetAtoms()
    ):
        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if route_ink is None:
            raise ValueError(
                "Cannot initialize trajectory: "
                "source root atom missing ROUTE_INK."
            )

        traj_id = int(
            atom.GetIdx()
            + 1
        )

        route_to_traj[
            int(
                route_ink
            )
        ] = traj_id

        orig_idx = (
            get_atom_int_prop(
                atom,
                ORIG_ATOM_IDX,
            )
        )

        if orig_idx is not None:
            traj_to_orig[
                traj_id
            ] = int(
                orig_idx
            )

    _apply_identity_to_route_lineages(
        route_copy,
        route_ink_to_traj=(
            route_to_traj
        ),
        traj_to_orig=(
            traj_to_orig
        ),
    )

    return TrajectoryState(
        state_id=str(
            state_id
        ),
        step_index=int(
            step_index
        ),
        route=route_copy,
        next_traj_atom_id=(
            root.GetNumAtoms()
            + 1
        ),
        ligand_sdf=(
            ligand_sdf
        ),
        coordinate_file=(
            coordinate_file
        ),
        activity=dict(
            activity
            or {}
        ),
        noise_level=(
            noise_level
        ),
    )


def propagate_trajectory_identity(
    source_state: TrajectoryState,
    edited_route: SynthesisRoute,
    correspondence: RootAtomCorrespondence,
    *,
    child_state_id: str,
    parent_transition_id: str | None = None,
    ligand_sdf: str | None = None,
    coordinate_file: str | None = None,
    activity: Dict | None = None,
    noise_level: float | None = None,
) -> Tuple[
    TrajectoryState,
    AtomTransition,
]:
    """
    Propagate persistent trajectory atom identity across one route edit.

    The correspondence is consumed BEFORE serialization, while its atom-index
    maps still refer to the exact in-memory source/edited molecule instances.

    Surviving atoms:
        keep TRAJ_ATOM_ID.

    Removed atoms:
        disappear and their IDs are never reused.

    Added atoms:
        receive monotonically increasing fresh TRAJ_ATOM_ID values.
    """

    source_state.route.validate_topology(
        validate_atom_map=True
    )

    edited_route.validate_topology(
        validate_atom_map=True
    )

    source_root = (
        source_state
        .route
        .get_root_mol()
    )

    edited_copy = deepcopy(
        edited_route
    )

    edited_root = (
        edited_copy
        .get_root_mol()
    )

    source_idx_to_traj = {}

    # Current-parent-root mapping used for the edge-level AtomTransition.
    parent_route_to_traj = {}

    # Full historical lineage mapping.  This includes parent-state atoms that
    # may disappear from the child root but remain in a preserved synthesis
    # subtree and can reappear under an inverse action.
    source_all_route_to_traj = (
        route_route_ink_to_traj_atom_id(
            source_state.route
        )
    )

    source_traj_to_orig = (
        traj_atom_id_to_orig_atom_idx(
            source_state.route
        )
    )

    for atom in (
        source_root.GetAtoms()
    ):
        traj_id = (
            get_atom_int_prop(
                atom,
                TRAJ_ATOM_ID,
            )
        )

        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if (
            traj_id is None
            or route_ink is None
        ):
            raise ValueError(
                "Source trajectory state has incomplete root identity."
            )

        source_idx_to_traj[
            int(
                atom.GetIdx()
            )
        ] = int(
            traj_id
        )

        parent_route_to_traj[
            int(
                route_ink
            )
        ] = int(
            traj_id
        )

    child_atom_idx_to_traj = {}

    surviving = []

    for (
        source_atom_idx,
        edited_atom_idx,
    ) in (
        correspondence
        .source_to_edited_atom_idx
        .items()
    ):
        source_atom_idx = int(
            source_atom_idx
        )

        edited_atom_idx = int(
            edited_atom_idx
        )

        if (
            source_atom_idx
            not in source_idx_to_traj
        ):
            raise ValueError(
                "Edit correspondence references a source atom without "
                "TRAJ_ATOM_ID: "
                f"source_atom_idx={source_atom_idx}."
            )

        traj_id = int(
            source_idx_to_traj[
                source_atom_idx
            ]
        )

        child_atom_idx_to_traj[
            edited_atom_idx
        ] = traj_id

        surviving.append(
            traj_id
        )

    source_mapped_indices = {
        int(x)
        for x in (
            correspondence
            .source_to_edited_atom_idx
            .keys()
        )
    }

    removed = tuple(
        sorted(
            int(
                source_idx_to_traj[
                    atom_idx
                ]
            )
            for atom_idx in (
                source_idx_to_traj
            )
            if atom_idx
            not in source_mapped_indices
        )
    )

    next_id = int(
        source_state
        .next_traj_atom_id
    )

    added = []

    for atom in (
        edited_root.GetAtoms()
    ):
        atom_idx = int(
            atom.GetIdx()
        )

        if atom_idx in (
            child_atom_idx_to_traj
        ):
            continue

        traj_id = next_id
        next_id += 1

        child_atom_idx_to_traj[
            atom_idx
        ] = traj_id

        added.append(
            traj_id
        )

    child_route_to_traj = {}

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
                "Edited root atom is missing ROUTE_INK."
            )

        child_route_to_traj[
            int(
                route_ink
            )
        ] = int(
            child_atom_idx_to_traj[
                atom_idx
            ]
        )

    # Preserve every previously known route lineage that is still present
    # somewhere in the edited synthesis tree, even when absent from the child
    # ligand root.  Then overlay the current child-root assignments, which add
    # fresh TRAJ_ATOM_ID values for newly introduced ligand atoms.
    lineage_route_to_traj = dict(
        source_all_route_to_traj
    )

    for (
        route_ink,
        traj_id,
    ) in child_route_to_traj.items():

        existing = (
            lineage_route_to_traj.get(
                int(
                    route_ink
                )
            )
        )

        if (
            existing is not None
            and int(
                existing
            )
            != int(
                traj_id
            )
        ):
            raise ValueError(
                "Edited route reuses a historical ROUTE_INK for a different "
                "TRAJ_ATOM_ID: "
                f"ROUTE_INK={route_ink}, "
                f"historical={existing}, "
                f"child={traj_id}."
            )

        lineage_route_to_traj[
            int(
                route_ink
            )
        ] = int(
            traj_id
        )

    _apply_identity_to_route_lineages(
        edited_copy,
        route_ink_to_traj=(
            lineage_route_to_traj
        ),
        traj_to_orig=(
            source_traj_to_orig
        ),
    )

    child_state = (
        TrajectoryState(
            state_id=str(
                child_state_id
            ),
            step_index=(
                int(
                    source_state
                    .step_index
                )
                + 1
            ),
            route=edited_copy,
            next_traj_atom_id=(
                next_id
            ),
            parent_transition_id=(
                parent_transition_id
            ),
            ligand_sdf=(
                ligand_sdf
            ),
            coordinate_file=(
                coordinate_file
            ),
            activity=dict(
                activity
                or {}
            ),
            noise_level=(
                noise_level
            ),
        )
    )

    atom_transition = (
        AtomTransition(
            surviving_traj_atom_ids=tuple(
                sorted(
                    set(
                        surviving
                    )
                )
            ),
            removed_traj_atom_ids=(
                removed
            ),
            added_traj_atom_ids=tuple(
                added
            ),
            parent_route_ink_to_traj_atom_id=dict(
                parent_route_to_traj
            ),
            child_route_ink_to_traj_atom_id=dict(
                child_route_to_traj
            ),
        )
    )

    validate_trajectory_state(
        child_state
    )

    return (
        child_state,
        atom_transition,
    )


def reapply_known_trajectory_identity(
    route: SynthesisRoute,
    *,
    extra_traj_to_orig: Dict[int, int] | None = None,
    require_complete_root: bool = True,
) -> None:
    """
    Re-propagate already known trajectory identity after reaction replay.

    Route replay preserves ROUTE_INK lineage but arbitrary atom properties such
    as TRAJ_ATOM_ID may be absent on reconstructed product MolNodes. This
    function recovers those properties from preserved lower route nodes.

    No new TRAJ_ATOM_ID is allocated here.
    """

    route_to_traj = (
        route_route_ink_to_traj_atom_id(
            route
        )
    )

    traj_to_orig = (
        traj_atom_id_to_orig_atom_idx(
            route
        )
    )

    for (
        traj_id,
        orig_idx,
    ) in (
        extra_traj_to_orig
        or {}
    ).items():

        traj_id = int(
            traj_id
        )

        orig_idx = int(
            orig_idx
        )

        existing = (
            traj_to_orig.get(
                traj_id
            )
        )

        if (
            existing is not None
            and existing != orig_idx
        ):
            raise ValueError(
                "Conflicting ORIG_ATOM_IDX while restoring trajectory "
                "identity: "
                f"TRAJ_ATOM_ID={traj_id}, "
                f"existing={existing}, "
                f"extra={orig_idx}."
            )

        traj_to_orig[
            traj_id
        ] = orig_idx

    _apply_identity_to_route_lineages(
        route,
        route_ink_to_traj=(
            route_to_traj
        ),
        traj_to_orig=(
            traj_to_orig
        ),
    )

    if require_complete_root:
        root_route_ink_to_traj_atom_id(
            route,
            require_complete=True,
        )

def validate_trajectory_state(
    state: TrajectoryState,
) -> None:

    state.route.validate_topology(
        validate_atom_map=True
    )

    mapping = (
        root_route_ink_to_traj_atom_id(
            state.route,
            require_complete=True,
        )
    )

    if not mapping:
        raise ValueError(
            "Trajectory state has no root atoms."
        )

    max_id = max(
        mapping.values()
    )

    if (
        int(
            state.next_traj_atom_id
        )
        <= int(
            max_id
        )
    ):
        raise ValueError(
            "next_traj_atom_id must be larger than every assigned "
            "TRAJ_ATOM_ID."
        )


__all__ = [
    "TRAJ_ATOM_ID",
    "initialize_trajectory_state",
    "propagate_trajectory_identity",
    "root_route_ink_to_traj_atom_id",
    "route_route_ink_to_traj_atom_id",
    "traj_atom_id_to_orig_atom_idx",
    "reapply_known_trajectory_identity",
    "validate_trajectory_state",
]
