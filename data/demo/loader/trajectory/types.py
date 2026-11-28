from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Tuple

from retrosynthesis.route import SynthesisRoute


class TrajectoryOperation(str, Enum):
    """
    Trajectory-level reversible action vocabulary.

    These are semantic actions. They map onto the current synthesis-route
    operations as:

        DETACH -> REMOVAL
        SWAP   -> REPLACEMENT
        ATTACH -> EXTENSION
    """

    DETACH = "DETACH"
    SWAP = "SWAP"
    ATTACH = "ATTACH"


@dataclass(frozen=True)
class BranchReference:
    """
    Stable branch reference used in trajectory actions.

    `branch_uid` is the deterministic chemistry/tree identity when available.
    `source_node_id` records where an extracted branch came from in the parent
    synthesis route.  The actual branch route can be stored separately.
    """

    branch_uid: str | None = None
    source_node_id: str | None = None
    root_smiles: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "branch_uid":
                self.branch_uid,
            "source_node_id":
                self.source_node_id,
            "root_smiles":
                self.root_smiles,
        }


@dataclass
class TrajectoryState:
    """
    One molecular state in a chemical corruption / denoising trajectory.

    `route` is the authoritative in-memory synthesis route.
    TRAJ_ATOM_ID is stored directly on atoms in the route root and therefore
    survives the normal route serializer.

    Coordinates and activity are referenced by metadata fields so trajectory
    logic stays separate from the 3D/oracle implementations.
    """

    state_id: str
    step_index: int

    route: SynthesisRoute

    next_traj_atom_id: int

    parent_transition_id: str | None = None

    ligand_sdf: str | None = None
    coordinate_file: str | None = None

    activity: Dict[str, Any] = field(
        default_factory=dict
    )

    noise_level: float | None = None

    metadata: Dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def root_smiles(self) -> str:
        return str(
            self.route.get_root_smi()
        )


@dataclass(frozen=True)
class TrajectoryAction:
    """
    Forward chemical-noise action executed from parent -> child.
    """

    operation: TrajectoryOperation

    route_edit_direction: str

    site_traj_atom_ids: Tuple[int, ...]
    site_route_inks_before: Tuple[int, ...]

    selected_branch_uid: str | None = None

    removed_branch: BranchReference | None = None
    added_branch: BranchReference | None = None

    reaction_template: str | None = None

    operation_metadata: Dict[
        str,
        Any,
    ] = field(
        default_factory=dict
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation":
                self.operation.value,
            "route_edit_direction":
                self.route_edit_direction,
            "site_traj_atom_ids":
                list(
                    self.site_traj_atom_ids
                ),
            "site_route_inks_before":
                list(
                    self.site_route_inks_before
                ),
            "selected_branch_uid":
                self.selected_branch_uid,
            "removed_branch":
                (
                    None
                    if self.removed_branch is None
                    else self.removed_branch.to_dict()
                ),
            "added_branch":
                (
                    None
                    if self.added_branch is None
                    else self.added_branch.to_dict()
                ),
            "reaction_template":
                self.reaction_template,
            "operation_metadata":
                dict(
                    self.operation_metadata
                ),
        }


@dataclass(frozen=True)
class InverseAction:
    """
    Two-layer inverse description.

    `exact_restore_state_id` is the dataset-integrity inverse: restoring that
    saved parent state must recover the exact previous route/graph/coordinates.

    `policy_operation` is the chemistry-level denoising action the future model
    should learn.  It is recorded now, but full execution is intentionally left
    for the next trajectory step because DETACH/ATTACH/SWAP need slightly
    different site reconstruction rules.
    """

    exact_restore_state_id: str

    policy_operation: TrajectoryOperation

    site_traj_atom_ids: Tuple[int, ...] = ()

    selected_branch_uid: str | None = None

    removed_branch: BranchReference | None = None
    added_branch: BranchReference | None = None

    reaction_template: str | None = None

    policy_executable: bool = False

    metadata: Dict[
        str,
        Any,
    ] = field(
        default_factory=dict
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "exact_restore_state_id":
                self.exact_restore_state_id,
            "policy_operation":
                self.policy_operation.value,
            "site_traj_atom_ids":
                list(
                    self.site_traj_atom_ids
                ),
            "selected_branch_uid":
                self.selected_branch_uid,
            "removed_branch":
                (
                    None
                    if self.removed_branch is None
                    else self.removed_branch.to_dict()
                ),
            "added_branch":
                (
                    None
                    if self.added_branch is None
                    else self.added_branch.to_dict()
                ),
            "reaction_template":
                self.reaction_template,
            "policy_executable":
                bool(
                    self.policy_executable
                ),
            "metadata":
                dict(
                    self.metadata
                ),
        }


@dataclass(frozen=True)
class AtomTransition:
    """
    Persistent atom correspondence across one trajectory edge.
    """

    surviving_traj_atom_ids: Tuple[int, ...]
    removed_traj_atom_ids: Tuple[int, ...]
    added_traj_atom_ids: Tuple[int, ...]

    parent_route_ink_to_traj_atom_id: Dict[int, int]
    child_route_ink_to_traj_atom_id: Dict[int, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "surviving_traj_atom_ids":
                list(
                    self.surviving_traj_atom_ids
                ),
            "removed_traj_atom_ids":
                list(
                    self.removed_traj_atom_ids
                ),
            "added_traj_atom_ids":
                list(
                    self.added_traj_atom_ids
                ),
            "parent_route_ink_to_traj_atom_id":
                {
                    str(k):
                        int(v)
                    for k, v in (
                        self
                        .parent_route_ink_to_traj_atom_id
                        .items()
                    )
                },
            "child_route_ink_to_traj_atom_id":
                {
                    str(k):
                        int(v)
                    for k, v in (
                        self
                        .child_route_ink_to_traj_atom_id
                        .items()
                    )
                },
        }


@dataclass(frozen=True)
class TrajectoryTransition:
    """
    One fully recorded edge:

        parent_state --action--> child_state

    plus the exact/data-integrity inverse and the chemistry-level policy inverse.
    """

    transition_id: str

    parent_state_id: str
    child_state_id: str

    action: TrajectoryAction
    inverse_action: InverseAction
    atom_transition: AtomTransition

    score_before: float | None = None
    score_after: float | None = None

    metadata: Dict[
        str,
        Any,
    ] = field(
        default_factory=dict
    )

    @property
    def score_delta(self) -> float | None:
        if (
            self.score_before is None
            or self.score_after is None
        ):
            return None

        return float(
            self.score_after
            - self.score_before
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transition_id":
                self.transition_id,
            "parent_state_id":
                self.parent_state_id,
            "child_state_id":
                self.child_state_id,
            "action":
                self.action.to_dict(),
            "inverse_action":
                self.inverse_action.to_dict(),
            "atom_transition":
                self.atom_transition.to_dict(),
            "score_before":
                self.score_before,
            "score_after":
                self.score_after,
            "score_delta":
                self.score_delta,
            "metadata":
                dict(
                    self.metadata
                ),
        }


__all__ = [
    "TrajectoryOperation",
    "BranchReference",
    "TrajectoryState",
    "TrajectoryAction",
    "InverseAction",
    "AtomTransition",
    "TrajectoryTransition",
]
