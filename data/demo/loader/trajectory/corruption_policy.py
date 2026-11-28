from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from retrosynthesis.route import SynthesisRoute
from retrosynthesis.route_edit import EditDirection


_MORGAN = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
)


@dataclass(frozen=True)
class CorruptionPolicyConfig:
    """
    Structural step-size policy for chemical corruption trajectories.

    No activity oracle is used.  Corruption depth itself is the supervision:
        S0 -> S1 -> ... -> ST
    is interpreted as progressively lower activity / higher corruption.

    These constraints exist only to keep each synthesis edit reasonably local.
    """

    min_heavy_atoms: int = 6

    max_abs_heavy_atom_delta: int = 8
    min_heavy_atom_ratio: float = 0.65
    max_heavy_atom_ratio: float = 1.35

    min_step_tanimoto: float = 0.35
    max_changed_atom_fraction: float = 0.45

    # Ranking target: prefer meaningful but not catastrophic changes.
    target_step_tanimoto: float = 0.72
    target_abs_heavy_atom_delta: float = 2.0

    # Small deterministic perturbation creates different trajectories from
    # different trajectory seeds while keeping exact reproducibility.
    ranking_jitter: float = 0.20

    # Direction preferences.  They are intentionally close to uniform.
    removal_weight: float = 1.0
    replacement_weight: float = 1.0
    extension_weight: float = 1.0

    prefer_unused_direction: bool = True
    unused_direction_bonus: float = 0.20


@dataclass(frozen=True)
class CorruptionMetrics:
    direction: str

    parent_heavy_atoms: int
    child_heavy_atoms: int

    heavy_atom_delta: int
    abs_heavy_atom_delta: int
    heavy_atom_ratio: float

    tanimoto: float

    n_removed_lineages: int
    n_added_lineages: int
    changed_atom_fraction: float

    passes: bool
    rejection_reason: str | None

    smoothness_cost: float
    ranking_cost: float

    def to_dict(
        self,
    ) -> Dict[str, Any]:
        return asdict(
            self
        )


def canonical_smiles(
    route: SynthesisRoute,
) -> str:
    return Chem.MolToSmiles(
        route.get_root_mol(),
        canonical=True,
        isomericSmiles=True,
    )


def heavy_atom_count(
    route: SynthesisRoute,
) -> int:
    return int(
        sum(
            1
            for atom in (
                route
                .get_root_mol()
                .GetAtoms()
            )
            if atom.GetAtomicNum() > 1
        )
    )


def _fingerprint(
    route: SynthesisRoute,
):
    return _MORGAN.GetFingerprint(
        route.get_root_mol()
    )


def _direction_weight(
    direction: EditDirection,
    config: CorruptionPolicyConfig,
) -> float:

    if direction == EditDirection.REMOVAL:
        return float(
            config.removal_weight
        )

    if direction == EditDirection.REPLACEMENT:
        return float(
            config.replacement_weight
        )

    if direction == EditDirection.EXTENSION:
        return float(
            config.extension_weight
        )

    return 1.0


def _stable_unit_interval(
    *,
    seed: int,
    route_key: str,
    step_index: int,
    direction: EditDirection,
    child_smiles: str,
) -> float:

    payload = (
        f"{int(seed)}|"
        f"{route_key}|"
        f"{int(step_index)}|"
        f"{direction.value}|"
        f"{child_smiles}"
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

    return (
        integer
        / float(
            16 ** 16 - 1
        )
    )


class CorruptionPolicy:
    """
    Filter and rank synthesis-valid edits for one corruption step.

    The policy never estimates activity.  It assumes later corruption depth
    corresponds to lower activity and only prevents structurally catastrophic
    one-step jumps.
    """

    def __init__(
        self,
        config: CorruptionPolicyConfig | None = None,
    ) -> None:

        self.config = (
            config
            if config is not None
            else CorruptionPolicyConfig()
        )

    def evaluate(
        self,
        parent_route: SynthesisRoute,
        result,
        *,
        seed: int,
        route_key: str,
        step_index: int,
        direction_used_before: bool = False,
    ) -> CorruptionMetrics:

        config = (
            self.config
        )

        child_route = (
            result.route
        )

        parent_heavy = (
            heavy_atom_count(
                parent_route
            )
        )

        child_heavy = (
            heavy_atom_count(
                child_route
            )
        )

        delta = int(
            child_heavy
            - parent_heavy
        )

        abs_delta = abs(
            delta
        )

        ratio = (
            float(
                child_heavy
            )
            / float(
                max(
                    1,
                    parent_heavy,
                )
            )
        )

        tanimoto = float(
            DataStructs.TanimotoSimilarity(
                _fingerprint(
                    parent_route
                ),
                _fingerprint(
                    child_route
                ),
            )
        )

        correspondence = (
            result.correspondence
        )

        n_removed = len(
            correspondence
            .removed_source_route_inks
        )

        n_added = len(
            correspondence
            .added_edited_route_inks
        )

        changed_fraction = (
            float(
                n_removed
                + n_added
            )
            / float(
                max(
                    1,
                    parent_heavy,
                )
            )
        )

        rejection_reason = None

        if (
            child_heavy
            < config.min_heavy_atoms
        ):
            rejection_reason = (
                "below_min_heavy_atoms"
            )

        elif (
            abs_delta
            > config.max_abs_heavy_atom_delta
        ):
            rejection_reason = (
                "heavy_atom_delta_too_large"
            )

        elif (
            ratio
            < config.min_heavy_atom_ratio
        ):
            rejection_reason = (
                "heavy_atom_ratio_too_small"
            )

        elif (
            ratio
            > config.max_heavy_atom_ratio
        ):
            rejection_reason = (
                "heavy_atom_ratio_too_large"
            )

        elif (
            tanimoto
            < config.min_step_tanimoto
        ):
            rejection_reason = (
                "step_tanimoto_too_small"
            )

        elif (
            changed_fraction
            > config.max_changed_atom_fraction
        ):
            rejection_reason = (
                "changed_atom_fraction_too_large"
            )

        passes = (
            rejection_reason
            is None
        )

        similarity_cost = abs(
            tanimoto
            - float(
                config
                .target_step_tanimoto
            )
        )

        delta_cost = (
            abs(
                float(
                    abs_delta
                )
                - float(
                    config
                    .target_abs_heavy_atom_delta
                )
            )
            / float(
                max(
                    1,
                    config
                    .max_abs_heavy_atom_delta,
                )
            )
        )

        change_cost = (
            float(
                changed_fraction
            )
        )

        smoothness_cost = (
            2.0
            * similarity_cost
            + 0.5
            * delta_cost
            + 0.75
            * change_cost
        )

        direction = (
            EditDirection(
                result.direction
            )
        )

        weight = max(
            1e-6,
            _direction_weight(
                direction,
                config,
            ),
        )

        ranking_cost = (
            smoothness_cost
            / weight
        )

        if (
            config.prefer_unused_direction
            and not direction_used_before
        ):
            ranking_cost -= float(
                config
                .unused_direction_bonus
            )

        if (
            config.ranking_jitter
            > 0
        ):
            child_smiles = (
                canonical_smiles(
                    child_route
                )
            )

            unit = (
                _stable_unit_interval(
                    seed=(
                        seed
                    ),
                    route_key=(
                        route_key
                    ),
                    step_index=(
                        step_index
                    ),
                    direction=(
                        direction
                    ),
                    child_smiles=(
                        child_smiles
                    ),
                )
            )

            ranking_cost += (
                float(
                    config.ranking_jitter
                )
                * unit
            )

        return CorruptionMetrics(
            direction=(
                direction.value
            ),
            parent_heavy_atoms=(
                parent_heavy
            ),
            child_heavy_atoms=(
                child_heavy
            ),
            heavy_atom_delta=(
                delta
            ),
            abs_heavy_atom_delta=(
                abs_delta
            ),
            heavy_atom_ratio=(
                ratio
            ),
            tanimoto=(
                tanimoto
            ),
            n_removed_lineages=(
                int(
                    n_removed
                )
            ),
            n_added_lineages=(
                int(
                    n_added
                )
            ),
            changed_atom_fraction=(
                changed_fraction
            ),
            passes=(
                passes
            ),
            rejection_reason=(
                rejection_reason
            ),
            smoothness_cost=float(
                smoothness_cost
            ),
            ranking_cost=float(
                ranking_cost
            ),
        )


__all__ = [
    "CorruptionPolicyConfig",
    "CorruptionMetrics",
    "CorruptionPolicy",
    "canonical_smiles",
    "heavy_atom_count",
]
