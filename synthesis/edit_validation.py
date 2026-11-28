from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

from .chemical_identity import without_stereochemistry

from rdkit import Chem

from .edit_result import (
    RootAtomCorrespondence,
    build_root_atom_correspondence,
)
from .route import SynthesisRoute
from .route_edit import EditDirection


@dataclass(frozen=True)
class EditValidationReport:
    direction: EditDirection

    is_valid: bool

    source_root_smiles: str
    edited_root_smiles: str
    root_changed: bool

    source_root_heavy_atoms: int
    edited_root_heavy_atoms: int
    heavy_atom_delta: int

    n_surviving_root_atoms: int
    n_removed_root_atoms: int
    n_added_root_atoms: int

    selected_route_inks: Tuple[int, ...]
    selected_surviving_route_inks: Tuple[int, ...]
    selected_removed_route_inks: Tuple[int, ...]

    errors: Tuple[str, ...]
    warnings: Tuple[str, ...]

    def to_dict(
        self,
    ) -> Dict[str, Any]:
        return {
            "direction":
                self.direction.value,
            "is_valid":
                bool(
                    self.is_valid
                ),
            "source_root_smiles":
                self.source_root_smiles,
            "edited_root_smiles":
                self.edited_root_smiles,
            "root_changed":
                bool(
                    self.root_changed
                ),
            "source_root_heavy_atoms":
                int(
                    self
                    .source_root_heavy_atoms
                ),
            "edited_root_heavy_atoms":
                int(
                    self
                    .edited_root_heavy_atoms
                ),
            "heavy_atom_delta":
                int(
                    self.heavy_atom_delta
                ),
            "n_surviving_root_atoms":
                int(
                    self
                    .n_surviving_root_atoms
                ),
            "n_removed_root_atoms":
                int(
                    self
                    .n_removed_root_atoms
                ),
            "n_added_root_atoms":
                int(
                    self
                    .n_added_root_atoms
                ),
            "selected_route_inks":
                list(
                    self
                    .selected_route_inks
                ),
            "selected_surviving_route_inks":
                list(
                    self
                    .selected_surviving_route_inks
                ),
            "selected_removed_route_inks":
                list(
                    self
                    .selected_removed_route_inks
                ),
            "errors":
                list(
                    self.errors
                ),
            "warnings":
                list(
                    self.warnings
                ),
        }


def _canonical_root_smiles(
    route: SynthesisRoute,
) -> str:
    return Chem.MolToSmiles(
        without_stereochemistry(route.get_root_mol()),
        canonical=True,
        isomericSmiles=True,
    )


def _heavy_atom_count(
    route: SynthesisRoute,
) -> int:
    return sum(
        1
        for atom
        in route
        .get_root_mol()
        .GetAtoms()
        if atom.GetAtomicNum() > 1
    )


def validate_route_edit(
    source_route: SynthesisRoute,
    edited_route: SynthesisRoute,
    direction: EditDirection | str,
    *,
    selected_route_inks: Sequence[int] = (),
    correspondence: RootAtomCorrespondence | None = None,
    require_root_change: bool = True,
    require_extension_growth: bool = True,
) -> EditValidationReport:
    """
    Common validation layer for all three edit operations.

    Scope
    -----
    This validates structural / provenance invariants. It does NOT attempt
    synthetic-feasibility scoring beyond the reaction execution already done
    by the operation itself, and it intentionally does not audit chirality.

    Direction-specific rules:
      REMOVAL:
          at least one SOURCE root lineage must disappear.

      REPLACEMENT:
          at least one SOURCE lineage disappears and at least one new lineage
          appears.

      EXTENSION:
          at least one new lineage appears; by default the edited root must
          also have more heavy atoms than the source root.
    """

    direction = EditDirection(
        direction
    )

    errors = []
    warnings = []

    try:
        source_route.validate_topology(
            validate_atom_map=True
        )
    except Exception as exc:
        errors.append(
            "Source route validation failed: "
            f"{exc}"
        )

    try:
        edited_route.validate_topology(
            validate_atom_map=True
        )
    except Exception as exc:
        errors.append(
            "Edited route validation failed: "
            f"{exc}"
        )

    if correspondence is None:
        try:
            correspondence = (
                build_root_atom_correspondence(
                    source_route,
                    edited_route,
                )
            )
        except Exception as exc:
            errors.append(
                "Root correspondence failed: "
                f"{exc}"
            )

            # Continue with an empty placeholder so the report itself is
            # always produced.
            correspondence = (
                RootAtomCorrespondence(
                    source_root_atom_count=0,
                    edited_root_atom_count=0,
                    edited_to_source_atom_idx={},
                    source_to_edited_atom_idx={},
                    edited_to_orig_atom_idx={},
                    route_ink_to_orig_atom_idx={},
                    surviving_route_inks=(),
                    removed_source_route_inks=(),
                    added_edited_route_inks=(),
                )
            )

    source_smiles = (
        _canonical_root_smiles(
            source_route
        )
    )

    edited_smiles = (
        _canonical_root_smiles(
            edited_route
        )
    )

    root_changed = (
        source_smiles
        != edited_smiles
    )

    if (
        require_root_change
        and not root_changed
    ):
        errors.append(
            "Edited root chemistry is unchanged."
        )

    source_heavy = (
        _heavy_atom_count(
            source_route
        )
    )

    edited_heavy = (
        _heavy_atom_count(
            edited_route
        )
    )

    heavy_delta = (
        edited_heavy
        - source_heavy
    )

    selected = tuple(
        dict.fromkeys(
            int(x)
            for x in selected_route_inks
        )
    )

    surviving_set = set(
        correspondence
        .surviving_route_inks
    )

    removed_set = set(
        correspondence
        .removed_source_route_inks
    )

    selected_surviving = tuple(
        route_ink
        for route_ink in selected
        if route_ink in surviving_set
    )

    selected_removed = tuple(
        route_ink
        for route_ink in selected
        if route_ink in removed_set
    )

    if (
        direction
        == EditDirection.REMOVAL
    ):
        if (
            correspondence.n_removed
            < 1
        ):
            errors.append(
                "REMOVAL removed no source-root lineage."
            )

        if (
            selected
            and not selected_removed
        ):
            warnings.append(
                "None of the selected site ROUTE_INKs disappeared "
                "from the edited root."
            )

    elif (
        direction
        == EditDirection.REPLACEMENT
    ):
        if (
            correspondence.n_removed
            < 1
        ):
            errors.append(
                "REPLACEMENT removed no source-root lineage."
            )

        if (
            correspondence.n_added
            < 1
        ):
            errors.append(
                "REPLACEMENT introduced no new root lineage."
            )

    elif (
        direction
        == EditDirection.EXTENSION
    ):
        if (
            correspondence.n_added
            < 1
        ):
            errors.append(
                "EXTENSION introduced no new root lineage."
            )

        if (
            selected
            and not selected_surviving
        ):
            errors.append(
                "EXTENSION attachment-site lineage did not survive "
                "into the edited root."
            )

        if (
            require_extension_growth
            and heavy_delta <= 0
        ):
            errors.append(
                "EXTENSION did not increase root heavy-atom count."
            )

    return EditValidationReport(
        direction=direction,
        is_valid=(
            len(errors) == 0
        ),
        source_root_smiles=(
            source_smiles
        ),
        edited_root_smiles=(
            edited_smiles
        ),
        root_changed=(
            root_changed
        ),
        source_root_heavy_atoms=(
            source_heavy
        ),
        edited_root_heavy_atoms=(
            edited_heavy
        ),
        heavy_atom_delta=(
            heavy_delta
        ),
        n_surviving_root_atoms=(
            correspondence
            .n_surviving
        ),
        n_removed_root_atoms=(
            correspondence
            .n_removed
        ),
        n_added_root_atoms=(
            correspondence
            .n_added
        ),
        selected_route_inks=(
            selected
        ),
        selected_surviving_route_inks=(
            selected_surviving
        ),
        selected_removed_route_inks=(
            selected_removed
        ),
        errors=tuple(
            errors
        ),
        warnings=tuple(
            warnings
        ),
    )


def assert_valid_route_edit(
    source_route: SynthesisRoute,
    edited_route: SynthesisRoute,
    direction: EditDirection | str,
    **kwargs,
) -> EditValidationReport:
    """
    Validate and raise one compact ValueError when invalid.
    """

    report = validate_route_edit(
        source_route,
        edited_route,
        direction,
        **kwargs,
    )

    if not report.is_valid:
        raise ValueError(
            "Invalid route edit: "
            + " | ".join(
                report.errors
            )
        )

    return report


__all__ = [
    "EditValidationReport",
    "validate_route_edit",
    "assert_valid_route_edit",
]
