from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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
    build_initial_trajectory_coordinate_frame,
    complete_child_trajectory_coordinates,
)
from .corruption_policy import (
    CorruptionMetrics,
    CorruptionPolicy,
    CorruptionPolicyConfig,
    canonical_smiles,
)
from .prototype import (
    BuiltTrajectory,
    TrajectoryPrototypeConfig,
    save_built_trajectory,
)
from .transition_builder import (
    build_trajectory_transition,
)
from .atom_identity import (
    initialize_trajectory_state,
)


@dataclass(frozen=True)
class TrajectoryDatasetConfig:
    trajectory_length: int = 5
    trajectories_per_route: int = 3

    # Candidate enumeration budget.  Sites are capped PER ACTION rather than
    # globally, so DETACH/SWAP cannot disappear simply because low atom_idx
    # sites from another action filled the shared prefix.
    max_sites_per_state: int = 12          # legacy compatibility only
    max_sites_per_direction: int = 4
    max_results_per_site_direction: int = 4
    max_candidates_per_direction: int = 6

    max_search_candidates_per_state: int = 18

    # Hard runtime bounds for DFS/backtracking. These limits keep one difficult
    # route from monopolizing a worker for a very long time.
    max_candidate_attempts_per_state: int = 10
    max_search_state_expansions: int = 40
    max_total_candidate_attempts: int = 160

    seed: int = 42

    direction_order: Tuple[
        EditDirection,
        ...,
    ] = (
        EditDirection.REPLACEMENT,
        EditDirection.EXTENSION,
        EditDirection.REMOVAL,
    )

    # Soft action priors. These are NOT quotas.
    #
    # At each state we sample a preferred direction stochastically among the
    # directions that actually have valid candidates. If that direction cannot
    # produce a complete trajectory, bounded backtracking falls back to the
    # remaining directions.
    swap_probability: float = 0.50
    attach_probability: float = 0.15
    detach_probability: float = 0.35

    require_all_directions: bool = False

    # Production default: diagnostics are OFF.  They are useful for audits but
    # expensive and generate many small JSON records during full production.
    enable_diagnostics: bool = False

    max_embed_attempts: int = 8
    max_opt_iterations: int = 1000

    local_anchor_radius: int = 2
    local_anchor_max_atoms: int = 12

    min_allowed_heavy_distance: float = 0.50
    min_allowed_added_nonbonded_distance: float = 0.50

    require_force_field: bool = False

    # Coordinate generation mode:
    #   robust = original explicit-H + 3-strategy embedding + full FF
    #   fast   = heavy-atom-only local embedding + FF only as clash rescue
    geometry_mode: str = "robust"

    # On-disk trajectory representation. compact_v3 preserves all route,
    # action/inverse, atom-identity, and float32 coordinate information while
    # eliminating redundant SDF/state/transition files and repeated inherited
    # coordinates.
    storage_format: str = "compact_v3"


def _stable_seed(
    global_seed: int,
    *parts,
) -> int:

    payload = "|".join(
        [
            str(
                int(
                    global_seed
                )
            )
        ]
        + [
            str(
                x
            )
            for x in parts
        ]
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


def _stable_unit_interval(
    global_seed: int,
    *parts,
) -> float:

    payload = "|".join(
        [
            str(
                int(
                    global_seed
                )
            )
        ]
        + [
            str(
                x
            )
            for x in parts
        ]
    )

    digest = hashlib.sha256(
        payload.encode(
            "utf-8"
        )
    ).hexdigest()

    integer = int(
        digest[:16],
        16,
    )

    value = (
        integer
        / float(
            16 ** 16 - 1
        )
    )

    return min(
        max(
            value,
            1e-12,
        ),
        1.0 - 1e-12,
    )


def _direction_probability(
    config: TrajectoryDatasetConfig,
    direction: EditDirection,
) -> float:

    if (
        direction
        == EditDirection.REPLACEMENT
    ):
        return max(
            0.0,
            float(
                config.swap_probability
            ),
        )

    if (
        direction
        == EditDirection.EXTENSION
    ):
        return max(
            0.0,
            float(
                config.attach_probability
            ),
        )

    if (
        direction
        == EditDirection.REMOVAL
    ):
        return max(
            0.0,
            float(
                config.detach_probability
            ),
        )

    return 0.0


def _weighted_direction_order(
    directions,
    *,
    config: TrajectoryDatasetConfig,
    seed: int,
    route_key: str,
    step_index: int,
    state_smiles: str,
):
    """
    Deterministic weighted random permutation of available action types.

    The first direction is distributed approximately according to the supplied
    probabilities. The remaining directions stay available as backtracking
    fallbacks, so the proportions remain soft rather than enforced.
    """

    scored = []

    for direction in directions:

        weight = max(
            1e-9,
            _direction_probability(
                config,
                direction,
            ),
        )

        u = _stable_unit_interval(
            seed,
            route_key,
            step_index,
            state_smiles,
            direction.value,
        )

        # Exponential race. Smaller priority wins and
        # P(first = i) is proportional to weight_i.
        priority = (
            -math.log(
                u
            )
            / weight
        )

        scored.append(
            (
                priority,
                direction.value,
                direction,
            )
        )

    scored.sort(
        key=lambda item: (
            item[0],
            item[1],
        )
    )

    return [
        direction
        for _, _, direction in scored
    ]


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


class CorruptionTrajectoryBuilder:
    """
    Build one multi-step trajectory using the frozen synthesis-edit engine and
    a smooth structural-corruption policy.

    No activity oracle is used.
    """

    def __init__(
        self,
        edit_generator: EditDatasetGenerator,
        *,
        dataset_config: TrajectoryDatasetConfig | None = None,
        policy: CorruptionPolicy | None = None,
    ) -> None:

        self.edit_generator = (
            edit_generator
        )

        self.dataset_config = (
            dataset_config
            if dataset_config is not None
            else TrajectoryDatasetConfig()
        )

        self.policy = (
            policy
            if policy is not None
            else CorruptionPolicy()
        )

        if (
            self.dataset_config
            .trajectory_length
            < 1
        ):
            raise ValueError(
                "trajectory_length must be >= 1."
            )

        probability_sum = (
            float(
                self.dataset_config
                .swap_probability
            )
            + float(
                self.dataset_config
                .attach_probability
            )
            + float(
                self.dataset_config
                .detach_probability
            )
        )

        if probability_sum <= 0:
            raise ValueError(
                "At least one action probability must be > 0."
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
                self.edit_generator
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
                self.edit_generator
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
                self.edit_generator
                ._generate_extension(
                    route,
                    atom_idx,
                )
            )

        raise ValueError(
            f"Unsupported direction: {direction}"
        )


    def _prepare_state_search(
        self,
        current_state,
        *,
        route_key: str,
        step_index: int,
        trajectory_seed: int,
        search_stats=None,
    ):
        """
        Prepare one DFS state once.

        Expensive site-support discovery is shared across action directions.
        Action directions are then generated lazily in stochastic priority order,
        so fallback chemistry is not enumerated unless it is actually needed.
        """

        directions = tuple(
            EditDirection(x)
            for x in (
                self.dataset_config
                .direction_order
            )
        )

        state_smiles = (
            canonical_smiles(
                current_state.route
            )
        )

        sampled_direction_order = (
            _weighted_direction_order(
                directions,
                config=(
                    self.dataset_config
                ),
                seed=(
                    trajectory_seed
                ),
                route_key=(
                    route_key
                ),
                step_index=(
                    step_index
                ),
                state_smiles=(
                    state_smiles
                ),
            )
        )

        supports_all = (
            self.edit_generator
            .build_site_support(
                current_state.route,
                directions=(
                    directions
                ),
            )
        )

        supports_all = sorted(
            supports_all,
            key=lambda item: int(
                item.atom_idx
            ),
        )

        audit = (
            None
            if (
                search_stats is None
                or not self.dataset_config
                .enable_diagnostics
            )
            else search_stats.get(
                "action_diagnostics"
            )
        )

        if audit is not None:
            preferred = (
                sampled_direction_order[0]
            )

            audit[
                "counts"
            ][
                preferred.name
            ][
                "preferred_states"
            ] += 1

            audit[
                "state_records"
            ].append(
                {
                    "step":
                        int(
                            step_index
                        ),
                    "state_smiles":
                        state_smiles,
                    "preferred":
                        preferred.name,
                    "generated_directions":
                        [],
                    "available":
                        {},
                }
            )

        return (
            state_smiles,
            sampled_direction_order,
            supports_all,
        )


    def _rank_direction_candidates(
        self,
        current_state,
        *,
        direction: EditDirection,
        preferred_direction: EditDirection,
        supports_all,
        route_key: str,
        step_index: int,
        trajectory_seed: int,
        used_directions: set[
            EditDirection
        ],
        seen_smiles: set[str],
        search_stats=None,
    ):
        """
        Generate and rank candidates for exactly one action direction.

        This is intentionally lazy: SWAP/ATTACH/DETACH candidate enumeration can
        be expensive, so fallback directions are generated only when earlier
        directions fail to complete the trajectory.
        """

        audit = (
            None
            if (
                search_stats is None
                or not self.dataset_config
                .enable_diagnostics
            )
            else search_stats.get(
                "action_diagnostics"
            )
        )

        def count(
            stage,
            n=1,
        ):
            if audit is not None:
                audit[
                    "counts"
                ][
                    direction.name
                ][
                    stage
                ] += int(n)

        direction_supports = [
            support
            for support in supports_all
            if direction in set(
                support.directions
            )
        ]

        count(
            "support_states"
            if direction_supports
            else "no_support_states"
        )

        count(
            "support_sites_before_cap",
            len(
                direction_supports
            ),
        )

        direction_supports = (
            direction_supports[
                :
                self.dataset_config
                .max_sites_per_direction
            ]
        )

        count(
            "support_sites_after_cap",
            len(
                direction_supports
            ),
        )

        ranked = []
        seen_candidates = set()

        for support in direction_supports:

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
            except Exception as exc:
                count(
                    "generation_exceptions"
                )

                if audit is not None:
                    errors = audit.setdefault(
                        "error_examples",
                        [],
                    )

                    if len(errors) < 30:
                        errors.append(
                            {
                                "action":
                                    direction.name,
                                "phase":
                                    "generation",
                                "type":
                                    type(
                                        exc
                                    ).__name__,
                                "message":
                                    str(
                                        exc
                                    )[:400],
                            }
                        )

                continue

            count(
                "raw_generated",
                len(
                    results
                ),
            )

            # Canonicalize each result only once.  The previous implementation
            # canonicalized once for sorting and again while consuming results.
            prepared = []

            for result in results:
                child_smiles = (
                    canonical_smiles(
                        result.route
                    )
                )

                prepared.append(
                    (
                        child_smiles,
                        result.branch_uid
                        or "",
                        result,
                    )
                )

            prepared.sort(
                key=lambda item: (
                    item[0],
                    item[1],
                )
            )

            for (
                child_smiles,
                branch_uid,
                result,
            ) in prepared[
                :
                self.dataset_config
                .max_results_per_site_direction
            ]:

                if child_smiles in seen_smiles:
                    count(
                        "rejected_seen_state"
                    )
                    continue

                key = (
                    child_smiles,
                    branch_uid,
                )

                if key in seen_candidates:
                    count(
                        "rejected_duplicate_candidate"
                    )
                    continue

                seen_candidates.add(
                    key
                )

                metrics = (
                    self.policy
                    .evaluate(
                        current_state.route,
                        result,
                        seed=(
                            trajectory_seed
                        ),
                        route_key=(
                            route_key
                        ),
                        step_index=(
                            step_index
                        ),
                        direction_used_before=(
                            direction
                            in used_directions
                        ),
                    )
                )

                if not metrics.passes:
                    count(
                        "policy_rejected"
                    )
                    count(
                        "policy_"
                        + str(
                            metrics.rejection_reason
                        )
                    )
                    continue

                count(
                    "policy_passed"
                )

                result.operation_metadata.update(
                    {
                        "corruption_policy":
                            metrics.to_dict(),
                        "activity_assumption":
                            (
                                "activity_decreases_with_"
                                "corruption_depth"
                            ),
                        "corruption_step_index":
                            int(
                                step_index
                            ),
                        "preferred_action":
                            preferred_direction.value,
                    }
                )

                ranked.append(
                    (
                        float(
                            metrics.ranking_cost
                        ),
                        direction.value,
                        child_smiles,
                        branch_uid,
                        direction,
                        result,
                        metrics,
                    )
                )

        ranked.sort(
            key=lambda item: (
                item[0],
                item[2],
                item[3],
            )
        )

        if (
            len(
                ranked
            )
            > self.dataset_config
            .max_candidates_per_direction
        ):
            count(
                "trimmed_by_direction_cap",
                len(
                    ranked
                )
                - self.dataset_config
                .max_candidates_per_direction,
            )

            ranked = ranked[
                :
                self.dataset_config
                .max_candidates_per_direction
            ]

        count(
            "valid_candidates",
            len(
                ranked
            ),
        )

        if audit is not None:
            record = (
                audit[
                    "state_records"
                ][-1]
            )

            record[
                "generated_directions"
            ].append(
                direction.name
            )

            record[
                "available"
            ][
                direction.name
            ] = len(
                ranked
            )

        return ranked


    def build(
        self,
        source_route_path: str | Path,
        source_coordinate_npz: str | Path,
        *,
        trajectory_index: int = 0,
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

        states = [
            state0
        ]

        frames = [
            frame0
        ]

        transitions = []
        geometry_summaries = []

        route_key = str(
            source_route_path
        )

        trajectory_seed = (
            _stable_seed(
                self.dataset_config.seed,
                route_key,
                trajectory_index,
            )
        )

        search_stats = {
            "state_expansions": 0,
            "candidate_attempts": 0,
            "action_diagnostics": None,
        }

        if (
            self.dataset_config
            .enable_diagnostics
        ):
            search_stats[
                "action_diagnostics"
            ] = {
                "counts": {
                    d.name: Counter()
                    for d in EditDirection
                },
                "state_records": [],
            }

        self.last_diagnostics = (
            search_stats[
                "action_diagnostics"
            ]
        )

        success = (
            self._search(
                route_key=(
                    route_key
                ),
                trajectory_seed=(
                    trajectory_seed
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
                used_directions=set(),
                seen_smiles={
                    canonical_smiles(
                        source_route
                    )
                },
                search_stats=(
                    search_stats
                ),
            )
        )

        if not success:
            raise RuntimeError(
                "Could not construct a complete corruption trajectory within "
                "the bounded search budget: "
                f"route={source_route_path}, "
                f"trajectory_index={trajectory_index}, "
                f"length={self.dataset_config.trajectory_length}, "
                f"state_expansions={search_stats['state_expansions']}, "
                f"candidate_attempts={search_stats['candidate_attempts']}."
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
        route_key: str,
        trajectory_seed: int,
        states,
        frames,
        transitions,
        geometry_summaries,
        used_directions,
        seen_smiles,
        search_stats,
    ) -> bool:

        if (
            search_stats[
                "state_expansions"
            ]
            >= self.dataset_config
            .max_search_state_expansions
        ):
            return False

        search_stats[
            "state_expansions"
        ] += 1

        step_index = len(
            transitions
        )

        if (
            step_index
            >= self.dataset_config
            .trajectory_length
        ):

            if (
                self.dataset_config
                .require_all_directions
            ):

                required = set(
                    EditDirection(x)
                    for x in (
                        self.dataset_config
                        .direction_order
                    )
                )

                if not (
                    required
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

        (
            _state_smiles,
            sampled_direction_order,
            supports_all,
        ) = (
            self._prepare_state_search(
                current_state,
                route_key=(
                    route_key
                ),
                step_index=(
                    step_index
                ),
                trajectory_seed=(
                    trajectory_seed
                ),
                search_stats=(
                    search_stats
                ),
            )
        )

        preferred_direction = (
            sampled_direction_order[0]
        )

        attempted_this_state = 0
        retained_this_state = 0

        audit = search_stats.get(
            "action_diagnostics"
        )

        def count(
            direction,
            stage,
            n=1,
        ):
            if audit is not None:
                audit[
                    "counts"
                ][
                    direction.name
                ][
                    stage
                ] += int(n)

        # IMPORTANT: candidate chemistry is generated lazily by action.
        # If the preferred action yields a complete continuation, the fallback
        # action generators are never called.
        for direction in sampled_direction_order:

            if (
                attempted_this_state
                >= self.dataset_config
                .max_candidate_attempts_per_state
            ):
                break

            if (
                retained_this_state
                >= self.dataset_config
                .max_search_candidates_per_state
            ):
                break

            ranked = (
                self._rank_direction_candidates(
                    current_state,
                    direction=(
                        direction
                    ),
                    preferred_direction=(
                        preferred_direction
                    ),
                    supports_all=(
                        supports_all
                    ),
                    route_key=(
                        route_key
                    ),
                    step_index=(
                        step_index
                    ),
                    trajectory_seed=(
                        trajectory_seed
                    ),
                    used_directions=(
                        used_directions
                    ),
                    seen_smiles=(
                        seen_smiles
                    ),
                    search_stats=(
                        search_stats
                    ),
                )
            )

            remaining_candidate_budget = (
                self.dataset_config
                .max_search_candidates_per_state
                - retained_this_state
            )

            if (
                len(
                    ranked
                )
                > remaining_candidate_budget
            ):
                count(
                    direction,
                    "trimmed_by_global_candidate_cap",
                    len(
                        ranked
                    )
                    - remaining_candidate_budget,
                )

                ranked = ranked[
                    :
                    remaining_candidate_budget
                ]

            retained_this_state += len(
                ranked
            )

            for (
                _ranking_cost,
                _direction_text,
                child_smiles,
                _branch_uid,
                candidate_direction,
                result,
                metrics,
            ) in ranked:

                if (
                    attempted_this_state
                    >= self.dataset_config
                    .max_candidate_attempts_per_state
                ):
                    break

                if (
                    search_stats[
                        "candidate_attempts"
                    ]
                    >= self.dataset_config
                    .max_total_candidate_attempts
                ):
                    return False

                attempted_this_state += 1

                count(
                    candidate_direction,
                    "attempted",
                )

                search_stats[
                    "candidate_attempts"
                ] += 1

                phase = "transition"

                try:
                    (
                        child_state,
                        transition,
                    ) = (
                        build_trajectory_transition(
                            current_state,
                            result,
                            transition_id=(
                                f"A{step_index:03d}"
                            ),
                            child_state_id=(
                                f"S{step_index + 1:03d}"
                            ),
                            child_noise_level=(
                                float(
                                    step_index
                                    + 1
                                )
                                / float(
                                    self.dataset_config
                                    .trajectory_length
                                )
                            ),
                        )
                    )

                    # CHEAP-ER FIRST:
                    # reject chemically non-invertible candidates before any
                    # ETKDG / force-field work.
                    phase = "inverse"

                    inverse_candidates = (
                        execute_policy_inverse_candidates(
                            child_state,
                            transition,
                        )
                    )

                    if not inverse_candidates:
                        count(
                            candidate_direction,
                            "inverse_no_candidates",
                        )
                        continue

                    select_parent_recovering_candidate(
                        inverse_candidates,
                        current_state,
                    )

                    phase = "geometry"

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
                                _stable_seed(
                                    trajectory_seed,
                                    step_index,
                                    child_smiles,
                                )
                            ),
                            max_embed_attempts=(
                                self.dataset_config
                                .max_embed_attempts
                            ),
                            max_opt_iterations=(
                                self.dataset_config
                                .max_opt_iterations
                            ),
                            local_anchor_radius=(
                                self.dataset_config
                                .local_anchor_radius
                            ),
                            local_anchor_max_atoms=(
                                self.dataset_config
                                .local_anchor_max_atoms
                            ),
                            min_allowed_heavy_distance=(
                                self.dataset_config
                                .min_allowed_heavy_distance
                            ),
                            min_allowed_added_nonbonded_distance=(
                                self.dataset_config
                                .min_allowed_added_nonbonded_distance
                            ),
                            require_force_field=(
                                self.dataset_config
                                .require_force_field
                            ),
                            geometry_mode=(
                                self.dataset_config
                                .geometry_mode
                            ),
                        )
                    )

                except Exception as exc:

                    count(
                        candidate_direction,
                        phase
                        + "_exceptions",
                    )

                    if audit is not None:
                        errors = audit.setdefault(
                            "error_examples",
                            [],
                        )

                        if len(errors) < 30:
                            errors.append(
                                {
                                    "action":
                                        candidate_direction.name,
                                    "phase":
                                        phase,
                                    "type":
                                        type(
                                            exc
                                        ).__name__,
                                    "message":
                                        str(
                                            exc
                                        )[:400],
                                }
                            )

                    continue

                count(
                    candidate_direction,
                    "locally_valid",
                )

                transition.metadata[
                    "corruption_policy"
                ] = (
                    metrics.to_dict()
                )

                transition.metadata[
                    "activity_assumption"
                ] = (
                    "activity_decreases_with_corruption_depth"
                )

                transition.metadata[
                    "selected_action"
                ] = (
                    candidate_direction.value
                )

                transition.metadata[
                    "preferred_action"
                ] = (
                    result.operation_metadata.get(
                        "preferred_action"
                    )
                )

                transition.metadata[
                    "fallback_used"
                ] = bool(
                    transition.metadata[
                        "preferred_action"
                    ]
                    is not None
                    and transition.metadata[
                        "preferred_action"
                    ]
                    != candidate_direction.value
                )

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
                    candidate_direction
                )

                next_seen = set(
                    seen_smiles
                )

                next_seen.add(
                    child_smiles
                )

                if self._search(
                    route_key=(
                        route_key
                    ),
                    trajectory_seed=(
                        trajectory_seed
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
                    search_stats=(
                        search_stats
                    ),
                ):
                    count(
                        candidate_direction,
                        "completed_path",
                    )

                    return True

                count(
                    candidate_direction,
                    "downstream_backtrack",
                )

                geometry_summaries.pop()
                transitions.pop()
                frames.pop()
                states.pop()

        return False


class TrajectoryDatasetGenerator:
    """
    Route-level production wrapper.

    One source route is processed atomically:
      source route
        -> N independent trajectories
        -> per-route _complete.json
    """

    def __init__(
        self,
        *,
        edit_generator: EditDatasetGenerator,
        output_root: str | Path,
        dataset_config: TrajectoryDatasetConfig | None = None,
        policy_config: CorruptionPolicyConfig | None = None,
    ) -> None:

        self.edit_generator = (
            edit_generator
        )

        self.output_root = (
            Path(
                output_root
            )
            .expanduser()
            .resolve()
        )

        self.dataset_config = (
            dataset_config
            if dataset_config is not None
            else TrajectoryDatasetConfig()
        )

        self.policy_config = (
            policy_config
            if policy_config is not None
            else CorruptionPolicyConfig()
        )

        self.builder = (
            CorruptionTrajectoryBuilder(
                edit_generator,
                dataset_config=(
                    self.dataset_config
                ),
                policy=(
                    CorruptionPolicy(
                        self.policy_config
                    )
                ),
            )
        )

    def route_output_dir(
        self,
        source_route_path: str | Path,
    ) -> Path:

        source_route_path = Path(
            source_route_path
        )

        return (
            self.output_root
            / source_route_path.parent.name
            / source_route_path.stem
        )

    def complete_marker(
        self,
        source_route_path: str | Path,
    ) -> Path:

        return (
            self.route_output_dir(
                source_route_path
            )
            / "_complete.json"
        )

    def generate_route(
        self,
        source_route_path: str | Path,
        *,
        trajectory_indices: Sequence[int] | None = None,
        overwrite: bool = False,
        show_progress: bool = False,
    ) -> Dict[
        str,
        object,
    ]:

        source_route_path = (
            Path(
                source_route_path
            )
            .expanduser()
            .resolve()
        )

        route_dir = (
            self.route_output_dir(
                source_route_path
            )
        )

        if (
            overwrite
            and route_dir.exists()
        ):
            shutil.rmtree(
                route_dir
            )

        route_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        pdb_id = (
            source_route_path
            .parent
            .name
        )

        coordinate_npz = (
            self.edit_generator
            .route_root
            / pdb_id
            / "ligand_coords.npz"
        )

        if not coordinate_npz.exists():
            raise FileNotFoundError(
                f"Missing coordinate file: {coordinate_npz}"
            )

        trajectory_records = []
        failures = []

        if trajectory_indices is None:
            requested_trajectory_indices = tuple(
                range(
                    self.dataset_config
                    .trajectories_per_route
                )
            )
        else:
            requested_trajectory_indices = tuple(
                dict.fromkeys(
                    int(index)
                    for index in trajectory_indices
                )
            )

        if not requested_trajectory_indices:
            raise ValueError(
                "At least one trajectory index must be requested."
            )

        if any(
            index < 0
            for index in requested_trajectory_indices
        ):
            raise ValueError(
                "Trajectory indices must be non-negative."
            )

        for ordinal, trajectory_index in enumerate(
            requested_trajectory_indices,
            start=1,
        ):

            if show_progress:
                print(
                    f"[route {pdb_id}/{source_route_path.stem}] "
                    f"trajectory_index={trajectory_index} "
                    f"({ordinal}/{len(requested_trajectory_indices)}) START",
                    flush=True,
                )

            trajectory_dir = (
                route_dir
                / f"traj_{trajectory_index:04d}"
            )

            # Avoid carrying search diagnostics from a previous attempt.
            self.builder.last_diagnostics = None

            try:
                trajectory = (
                    self.builder.build(
                        source_route_path,
                        coordinate_npz,
                        trajectory_index=(
                            trajectory_index
                        ),
                    )
                )

                manifest_path = (
                    save_built_trajectory(
                        trajectory,
                        trajectory_dir,
                        overwrite=True,
                        storage_format=(
                            self.dataset_config
                            .storage_format
                        ),
                    )
                )

                diagnostics = (
                    self.builder
                    .last_diagnostics
                )

                diagnostics_path = None

                if diagnostics is not None:
                    diagnostics_path = (
                        trajectory_dir
                        / "action_diagnostics.json"
                    )
                    _write_json(
                        diagnostics_path,
                        {
                            "counts": {
                                d: dict(c)
                                for d, c in diagnostics[
                                    "counts"
                                ].items()
                            },
                            "state_records": diagnostics[
                                "state_records"
                            ],
                            "error_examples": diagnostics.get(
                                "error_examples",
                                [],
                            ),
                        },
                    )

                trajectory_records.append(
                    {
                        "trajectory_index":
                            int(
                                trajectory_index
                            ),
                        "trajectory_dir":
                            str(
                                trajectory_dir
                            ),
                        "manifest":
                            str(
                                manifest_path
                            ),
                        "diagnostics": (
                            None
                            if diagnostics_path is None
                            else str(
                                diagnostics_path
                            )
                        ),
                        "length":
                            int(
                                trajectory.length
                            ),
                        "action_sequence":
                            list(
                                trajectory
                                .action_sequence
                            ),
                    }
                )

                if show_progress:
                    print(
                        f"[route {pdb_id}/{source_route_path.stem}] "
                        f"trajectory_index={trajectory_index} "
                        f"({ordinal}/{len(requested_trajectory_indices)}) DONE "
                        f"actions={' -> '.join(trajectory.action_sequence)}",
                        flush=True,
                    )

            except Exception as exc:

                diagnostics = (
                    self.builder
                    .last_diagnostics
                )

                diagnostics_path = None

                if diagnostics is not None:
                    diagnostics_path = (
                        trajectory_dir
                        / "action_diagnostics.json"
                    )

                    failure_info = {
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }

                    diagnostic_payload = {
                        "status": "failed",
                        "counts": {
                            d: dict(c)
                            for d, c in diagnostics[
                                "counts"
                            ].items()
                        },
                        "state_records": diagnostics[
                            "state_records"
                        ],
                        "error_examples": diagnostics.get(
                            "error_examples",
                            [],
                        ),
                        "failure": failure_info,
                        "search_diagnostics_available": True,
                    }

                    _write_json(
                        diagnostics_path,
                        diagnostic_payload,
                    )

                failures.append(
                    {
                        "trajectory_index": int(trajectory_index),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "diagnostics": (
                            None
                            if diagnostics_path is None
                            else str(
                                diagnostics_path
                            )
                        ),
                    }
                )

                if show_progress:
                    print(
                        f"[route {pdb_id}/{source_route_path.stem}] "
                        f"trajectory_index={trajectory_index} "
                        f"({ordinal}/{len(requested_trajectory_indices)}) FAIL "
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )

        generated_count = int(
            len(
                trajectory_records
            )
        )

        requested_count = int(
            len(
                requested_trajectory_indices
            )
        )

        status = (
            "complete"
            if generated_count == requested_count
            else (
                "partial"
                if generated_count > 0
                else "failed"
            )
        )

        record = {
            "status":
                status,
            "source_route":
                str(
                    source_route_path
                ),
            "source_pdb_id":
                str(
                    pdb_id
                ),
            "requested_trajectories":
                int(
                    len(
                        requested_trajectory_indices
                    )
                ),
            "requested_trajectory_indices":
                [
                    int(index)
                    for index in requested_trajectory_indices
                ],
            "generated_trajectories":
                int(
                    len(
                        trajectory_records
                    )
                ),
            "trajectories":
                trajectory_records,
            "failures":
                failures,
        }

        _write_json(
            self.complete_marker(
                source_route_path
            ),
            record,
        )

        return record

    def config_dict(
        self,
    ) -> Dict[
        str,
        object,
    ]:

        return {
            "dataset":
                asdict(
                    self.dataset_config
                ),
            "corruption_policy":
                asdict(
                    self.policy_config
                ),
        }


__all__ = [
    "TrajectoryDatasetConfig",
    "CorruptionTrajectoryBuilder",
    "TrajectoryDatasetGenerator",
]
