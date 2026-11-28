from __future__ import annotations

from copy import deepcopy

from rdkit import Chem

from .atom_identity import (
    root_route_ink_to_traj_atom_id,
    validate_trajectory_state,
)
from .types import (
    TrajectoryState,
    TrajectoryTransition,
)


def _canonical_root_smiles(
    state: TrajectoryState,
) -> str:

    return Chem.MolToSmiles(
        state
        .route
        .get_root_mol(),
        canonical=True,
        isomericSmiles=True,
    )


def execute_exact_inverse(
    current_state: TrajectoryState,
    transition: TrajectoryTransition,
    parent_state: TrajectoryState,
) -> TrajectoryState:
    """
    Exact dataset-integrity inverse for Step 8A.

    It deliberately restores the recorded parent state instead of pretending
    that all three chemistry-level inverse operators are already executable.

    Step 8B will implement policy-level DETACH / ATTACH / SWAP inverse
    execution and compare its result against this exact restore target.
    """

    if (
        current_state.state_id
        != transition.child_state_id
    ):
        raise ValueError(
            "Current state does not match transition child: "
            f"{current_state.state_id} vs "
            f"{transition.child_state_id}."
        )

    if (
        parent_state.state_id
        != transition.parent_state_id
    ):
        raise ValueError(
            "Provided parent state does not match transition parent."
        )

    if (
        transition
        .inverse_action
        .exact_restore_state_id
        != parent_state.state_id
    ):
        raise ValueError(
            "Inverse action does not point to the supplied parent state."
        )

    restored = deepcopy(
        parent_state
    )

    validate_trajectory_state(
        restored
    )

    return restored


def assert_exact_inverse_matches_parent(
    restored_state: TrajectoryState,
    parent_state: TrajectoryState,
) -> None:

    if (
        _canonical_root_smiles(
            restored_state
        )
        != _canonical_root_smiles(
            parent_state
        )
    ):
        raise ValueError(
            "Exact inverse did not recover parent root chemistry."
        )

    if (
        restored_state
        .route
        .to_dict()
        != parent_state
        .route
        .to_dict()
    ):
        raise ValueError(
            "Exact inverse did not recover the complete parent route."
        )

    if (
        root_route_ink_to_traj_atom_id(
            restored_state.route
        )
        != root_route_ink_to_traj_atom_id(
            parent_state.route
        )
    ):
        raise ValueError(
            "Exact inverse did not recover parent TRAJ_ATOM_ID mapping."
        )


__all__ = [
    "execute_exact_inverse",
    "assert_exact_inverse_matches_parent",
]
