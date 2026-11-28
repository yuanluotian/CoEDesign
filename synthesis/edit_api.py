from __future__ import annotations

from typing import Any, Dict, List, Sequence

from .edit_result import (
    UnifiedEditResult,
    build_root_atom_correspondence,
)
from .edit_validation import (
    validate_route_edit,
)
from .route import SynthesisRoute, ROUTE_INK, get_atom_int_prop
from .route_edit import (
    EditDirection,
    EditSite,
    locate_replacement_nodes,
    root_atom_indices_to_route_inks,
)
from .route_extension import (
    extend_at_site,
)
from .route_removal import (
    remove_at_site,
)
from .route_replacement import (
    replace_leaf_with_branch,
    replace_subtree_with_branch,
)


def _normalize_atom_indices(
    atom_indices: Sequence[int],
) -> tuple[int, ...]:
    values = tuple(
        dict.fromkeys(
            int(x)
            for x in atom_indices
        )
    )

    if not values:
        raise ValueError(
            "At least one root atom index is required."
        )

    return values


def _finalize(
    *,
    source_route: SynthesisRoute,
    edited_route: SynthesisRoute,
    direction: EditDirection,
    atom_indices: Sequence[int],
    source_to_new_node_ids: Dict[
        str,
        str,
    ] | None = None,
    branch_to_new_node_ids: Dict[
        str,
        str,
    ] | None = None,
    branch_route_ink_map: Dict[
        int,
        int,
    ] | None = None,
    branch_uid: str | None = None,
    operation_metadata: Dict[
        str,
        Any,
    ] | None = None,
    require_valid: bool = True,
    require_extension_growth: bool = True,
) -> UnifiedEditResult:

    normalized = (
        _normalize_atom_indices(
            atom_indices
        )
    )

    route_inks = (
        root_atom_indices_to_route_inks(
            source_route,
            normalized,
        )
    )

    site = EditSite(
        root_atom_indices=(
            normalized
        ),
        route_inks=(
            route_inks
        ),
    )

    correspondence = (
        build_root_atom_correspondence(
            source_route,
            edited_route,
        )
    )

    validation = (
        validate_route_edit(
            source_route,
            edited_route,
            direction,
            selected_route_inks=(
                route_inks
            ),
            correspondence=(
                correspondence
            ),
            require_root_change=True,
            require_extension_growth=(
                require_extension_growth
            ),
        )
    )

    if (
        require_valid
        and not validation.is_valid
    ):
        raise ValueError(
            "Invalid "
            f"{direction.value} edit: "
            + " | ".join(
                validation.errors
            )
        )

    return UnifiedEditResult(
        direction=direction,
        route=edited_route,
        site=site,
        correspondence=(
            correspondence
        ),
        validation=(
            validation
        ),
        source_to_new_node_ids=dict(
            source_to_new_node_ids
            or {}
        ),
        branch_to_new_node_ids=dict(
            branch_to_new_node_ids
            or {}
        ),
        branch_route_ink_map={
            int(k): int(v)
            for k, v in (
                branch_route_ink_map
                or {}
            ).items()
        },
        branch_uid=branch_uid,
        operation_metadata=dict(
            operation_metadata
            or {}
        ),
    )


def apply_removal(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    *,
    max_products_per_reaction: int = 8,
    max_variants_per_node: int = 32,
    require_valid: bool = True,
) -> List[
    UnifiedEditResult
]:
    """
    Unified REMOVAL API.
    """

    raw_results = remove_at_site(
        route,
        atom_indices,
        max_products_per_reaction=(
            max_products_per_reaction
        ),
        max_variants_per_node=(
            max_variants_per_node
        ),
    )

    outputs = []

    for raw in raw_results:
        outputs.append(
            _finalize(
                source_route=route,
                edited_route=(
                    raw.route
                ),
                direction=(
                    EditDirection.REMOVAL
                ),
                atom_indices=(
                    atom_indices
                ),
                source_to_new_node_ids=(
                    raw
                    .source_to_new_node_ids
                ),
                operation_metadata={
                    "removed_node_id":
                        raw
                        .removed_node_id,
                    "removed_reaction_node_id":
                        raw
                        .removed_reaction_node_id,
                    "replaced_product_node_id":
                        raw
                        .replaced_product_node_id,
                    "promoted_sibling_node_id":
                        raw
                        .promoted_sibling_node_id,
                },
                require_valid=(
                    require_valid
                ),
            )
        )

    return outputs


def apply_replacement(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    replacement_branch: SynthesisRoute,
    *,
    branch_uid: str | None = None,
    replacement_leaf_node_ids: Sequence[str] | None = None,
    max_products_per_reaction: int = 8,
    max_variants_per_leaf: int = 32,
    require_valid: bool = True,
) -> List[
    UnifiedEditResult
]:
    """
    Unified REPLACEMENT API.

    All replacement leaf candidates associated with the root edit site are
    attempted.
    """

    located_leaf_ids = (
        locate_replacement_nodes(
            route,
            atom_indices,
        )
    )

    if replacement_leaf_node_ids is None:
        leaf_ids = tuple(
            located_leaf_ids
        )

    else:
        requested = tuple(
            dict.fromkeys(
                str(x)
                for x in replacement_leaf_node_ids
            )
        )

        located_set = set(
            located_leaf_ids
        )

        invalid = [
            leaf_id
            for leaf_id in requested
            if leaf_id not in located_set
        ]

        if invalid:
            raise ValueError(
                "Requested replacement leaf node(s) are not "
                "valid for this edit site: "
                f"{invalid}"
            )

        leaf_ids = requested

    outputs = []

    for leaf_id in leaf_ids:
        if (
            leaf_id
            == route.get_root_id()
        ):
            continue

        raw_results = (
            replace_leaf_with_branch(
                route,
                leaf_id,
                replacement_branch,
                branch_uid=(
                    branch_uid
                ),
                max_products_per_reaction=(
                    max_products_per_reaction
                ),
                max_variants=(
                    max_variants_per_leaf
                ),
            )
        )

        for raw in raw_results:
            outputs.append(
                _finalize(
                    source_route=route,
                    edited_route=(
                        raw.route
                    ),
                    direction=(
                        EditDirection
                        .REPLACEMENT
                    ),
                    atom_indices=(
                        atom_indices
                    ),
                    source_to_new_node_ids=(
                        raw
                        .source_to_new_node_ids
                    ),
                    branch_to_new_node_ids=(
                        raw
                        .branch_to_new_node_ids
                    ),
                    branch_route_ink_map=(
                        raw
                        .branch_route_ink_map
                    ),
                    branch_uid=(
                        raw.branch_uid
                    ),
                    operation_metadata={
                        "replaced_leaf_node_id":
                            raw
                            .replaced_leaf_node_id,
                    },
                    require_valid=(
                        require_valid
                    ),
                )
            )

    return outputs


def apply_extension(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    extension_branch: SynthesisRoute,
    forward_template: str,
    *,
    branch_uid: str | None = None,
    max_products: int = 16,
    require_valid: bool = True,
    require_growth: bool = True,
) -> List[
    UnifiedEditResult
]:
    """
    Unified EXTENSION API.
    """

    raw_results = (
        extend_at_site(
            route,
            atom_indices,
            extension_branch,
            forward_template,
            branch_uid=(
                branch_uid
            ),
            max_products=(
                max_products
            ),
        )
    )

    outputs = []

    for raw in raw_results:
        outputs.append(
            _finalize(
                source_route=route,
                edited_route=(
                    raw.route
                ),
                direction=(
                    EditDirection.EXTENSION
                ),
                atom_indices=(
                    atom_indices
                ),
                source_to_new_node_ids=(
                    raw
                    .source_to_new_node_ids
                ),
                branch_to_new_node_ids=(
                    raw
                    .branch_to_new_node_ids
                ),
                branch_route_ink_map=(
                    raw
                    .branch_route_ink_map
                ),
                branch_uid=(
                    raw.branch_uid
                ),
                operation_metadata={
                    "extension_template":
                        raw
                        .extension_template,
                    "extension_broken_bond":
                        raw
                        .extension_broken_bond,
                },
                require_valid=(
                    require_valid
                ),
                require_extension_growth=(
                    require_growth
                ),
            )
        )

    return outputs



def apply_subtree_replacement(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
    replacement_branch: SynthesisRoute,
    target_node_id: str,
    *,
    branch_uid: str | None = None,
    max_products_per_reaction: int = 8,
    max_variants: int = 32,
    require_valid: bool = True,
) -> List[UnifiedEditResult]:
    """Replace a specified non-root MolNode subtree and validate the edit.

    atom_indices are local to route.get_root_mol(), not TRAJ_ATOM_ID values.
    """
    target_node_id = str(target_node_id)
    target = route.get_node_by_id(target_node_id)
    if not target.is_mol or target_node_id == route.get_root_id():
        raise ValueError('Subtree target must be a non-root MolNode.')

    selected_inks = set(root_atom_indices_to_route_inks(route, atom_indices))
    target_inks = {
        int(ink)
        for atom in target.GetAtoms()
        if (ink := get_atom_int_prop(atom, ROUTE_INK)) is not None
    }
    if not selected_inks.intersection(target_inks):
        raise ValueError('Selected edit site does not belong to target subtree root.')

    raw_results = replace_subtree_with_branch(
        route,
        target_node_id,
        replacement_branch,
        branch_uid=branch_uid,
        max_products_per_reaction=max_products_per_reaction,
        max_variants=max_variants,
    )
    return [
        _finalize(
            source_route=route,
            edited_route=raw.route,
            direction=EditDirection.REPLACEMENT,
            atom_indices=atom_indices,
            source_to_new_node_ids=raw.source_to_new_node_ids,
            branch_to_new_node_ids=raw.branch_to_new_node_ids,
            branch_route_ink_map=raw.branch_route_ink_map,
            branch_uid=raw.branch_uid,
            operation_metadata={'replaced_subtree_node_id': target_node_id},
            require_valid=require_valid,
        )
        for raw in raw_results
    ]

__all__ = [
    "apply_removal",
    "apply_replacement",
    "apply_subtree_replacement",
    "apply_extension",
]
