from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence, Tuple

from .extension_candidates import ExtensionCandidateIndex
from .route import SynthesisRoute
from .route_edit import EditDirection


@dataclass(frozen=True)
class EditSiteSupport:
    atom_idx: int
    removal_node_ids: Tuple[str, ...]
    replacement_leaf_node_ids: Tuple[str, ...]
    n_extension_templates: int

    @property
    def supports_removal(self) -> bool:
        return bool(self.removal_node_ids)

    @property
    def supports_replacement(self) -> bool:
        return bool(self.replacement_leaf_node_ids)

    @property
    def supports_extension(self) -> bool:
        return self.n_extension_templates > 0

    @property
    def directions(self) -> Tuple[EditDirection, ...]:
        values = []

        if self.supports_removal:
            values.append(EditDirection.REMOVAL)

        if self.supports_replacement:
            values.append(EditDirection.REPLACEMENT)

        if self.supports_extension:
            values.append(EditDirection.EXTENSION)

        return tuple(values)

    def to_dict(self) -> dict:
        return {
            "atom_idx": int(self.atom_idx),
            "directions": [
                direction.value
                for direction in self.directions
            ],
            "removal_node_ids":
                list(self.removal_node_ids),
            "replacement_leaf_node_ids":
                list(self.replacement_leaf_node_ids),
            "n_extension_templates":
                int(self.n_extension_templates),
        }


def _stable_tie_break(
    *,
    seed: int,
    route_key: str,
    atom_idx: int,
) -> int:
    digest = hashlib.sha256(
        (
            f"{int(seed)}|"
            f"{route_key}|"
            f"{int(atom_idx)}"
        ).encode("utf-8")
    ).hexdigest()

    return int(
        digest[:16],
        16,
    )


def build_edit_site_support(
    route: SynthesisRoute,
    *,
    extension_index: ExtensionCandidateIndex | None,
    requested_directions: Sequence[
        EditDirection | str
    ] = (
        EditDirection.REMOVAL,
        EditDirection.REPLACEMENT,
        EditDirection.EXTENSION,
    ),
) -> Tuple[EditSiteSupport, ...]:

    requested = {
        EditDirection(direction)
        for direction in requested_directions
    }

    route.validate_topology(
        validate_atom_map=True
    )

    root = route.get_root_mol()

    if EditDirection.EXTENSION in requested:
        if extension_index is None:
            raise ValueError(
                "extension_index is required when EXTENSION "
                "site support is requested."
            )

        extension_site_counts = (
            extension_index
            .find_reaction_center_sites(
                root
            )
        )
    else:
        extension_site_counts = {}

    supports = []

    for atom in root.GetAtoms():

        if atom.GetAtomicNum() <= 1:
            continue

        atom_idx = int(
            atom.GetIdx()
        )

        if EditDirection.REMOVAL in requested:
            removal_ids = tuple(
                dict.fromkeys(
                    route
                    .locate_nodes_in_route_for_removal(
                        [atom_idx]
                    )
                )
            )
        else:
            removal_ids = ()

        if EditDirection.REPLACEMENT in requested:
            replacement_ids = tuple(
                leaf_id
                for leaf_id in (
                    dict.fromkeys(
                        route
                        .locate_nodes_in_route_for_replacement(
                            [atom_idx]
                        )
                    )
                )
                if leaf_id
                != route.get_root_id()
            )
        else:
            replacement_ids = ()

        n_extension_templates = (
            int(
                extension_site_counts.get(
                    atom_idx,
                    0,
                )
            )
            if EditDirection.EXTENSION
            in requested
            else 0
        )

        support = EditSiteSupport(
            atom_idx=atom_idx,
            removal_node_ids=removal_ids,
            replacement_leaf_node_ids=(
                replacement_ids
            ),
            n_extension_templates=(
                n_extension_templates
            ),
        )

        if set(
            support.directions
        ) & requested:
            supports.append(
                support
            )

    return tuple(supports)


def sample_edit_sites(
    supports: Sequence[EditSiteSupport],
    *,
    n_sites: int,
    requested_directions: Sequence[
        EditDirection | str
    ],
    seed: int,
    route_key: str,
) -> Tuple[EditSiteSupport, ...]:

    if n_sites <= 0:
        return ()

    requested = {
        EditDirection(direction)
        for direction in requested_directions
    }

    pool = [
        support
        for support in supports
        if set(
            support.directions
        ) & requested
    ]

    selected = []
    uncovered = set(
        requested
    )

    while (
        pool
        and len(selected) < n_sites
    ):

        def key(
            support: EditSiteSupport,
        ):
            supported = (
                set(
                    support.directions
                )
                & requested
            )

            return (
                len(
                    supported
                    & uncovered
                ),
                len(supported),
                -_stable_tie_break(
                    seed=seed,
                    route_key=route_key,
                    atom_idx=(
                        support.atom_idx
                    ),
                ),
            )

        best = max(
            pool,
            key=key,
        )

        selected.append(
            best
        )

        uncovered -= (
            set(best.directions)
            & requested
        )

        pool.remove(
            best
        )

    return tuple(selected)


__all__ = [
    "EditSiteSupport",
    "build_edit_site_support",
    "sample_edit_sites",
]
