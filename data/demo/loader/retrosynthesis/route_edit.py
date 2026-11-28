from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence, Tuple

from .route import ROUTE_INK, SynthesisRoute, get_atom_int_prop


class EditDirection(str, Enum):
    """Supported synthesis-route-aware molecular editing directions."""

    REMOVAL = "REMOVAL"
    REPLACEMENT = "REPLACEMENT"
    EXTENSION = "EXTENSION"


@dataclass(frozen=True)
class EditSite:
    """Root-ligand edit site and its route-wide atom lineages."""

    root_atom_indices: Tuple[int, ...]
    route_inks: Tuple[int, ...]


@dataclass(frozen=True)
class EditTargets:
    """Operation-specific route locations resolved from one root edit site."""

    site: EditSite
    reference_leaf_node_ids: Tuple[str, ...]
    removal_node_ids: Tuple[str, ...]
    replacement_node_ids: Tuple[str, ...]
    extension_root_node_id: str


def _normalize_root_atom_indices(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[int, ...]:
    """Validate root atom indices and de-duplicate while preserving order."""

    if atom_indices is None:
        raise ValueError("atom_indices cannot be None.")

    root_mol = route.get_root_mol()
    n_atoms = root_mol.GetNumAtoms()
    normalized = []

    for value in atom_indices:
        atom_idx = int(value)

        if not (0 <= atom_idx < n_atoms):
            raise IndexError(
                "Root atom index out of range: "
                f"{atom_idx}; root has {n_atoms} atoms."
            )

        if atom_idx not in normalized:
            normalized.append(atom_idx)

    if not normalized:
        raise ValueError("At least one root atom index is required.")

    return tuple(normalized)


def root_atom_indices_to_route_inks(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[int, ...]:
    """Convert root RDKit atom indices to route-wide atom lineage IDs."""

    normalized_indices = _normalize_root_atom_indices(route, atom_indices)
    root_mol = route.get_root_mol()
    route_inks = []

    for atom_idx in normalized_indices:
        atom = root_mol.GetAtomWithIdx(atom_idx)
        route_ink = get_atom_int_prop(atom, ROUTE_INK)

        if route_ink is None:
            raise ValueError(
                "Root atom is missing ROUTE_INK: "
                f"atom_idx={atom_idx}."
            )

        route_ink = int(route_ink)

        if route_ink not in route_inks:
            route_inks.append(route_ink)

    return tuple(route_inks)


def locate_reference_leaf_nodes(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[str, ...]:
    """Locate leaf MolNodes carrying the selected root-atom lineages."""

    normalized_indices = _normalize_root_atom_indices(route, atom_indices)

    return tuple(
        route.locate_reference_leaf_nodes_in_route(normalized_indices)
    )


def locate_removal_nodes(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[str, ...]:
    """Locate REMOVAL candidate MolNodes under current route semantics."""

    normalized_indices = _normalize_root_atom_indices(route, atom_indices)

    return tuple(
        route.locate_nodes_in_route_for_removal(normalized_indices)
    )


def locate_replacement_nodes(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[str, ...]:
    """Locate REPLACEMENT candidate leaf MolNodes."""

    normalized_indices = _normalize_root_atom_indices(route, atom_indices)

    return tuple(
        route.locate_nodes_in_route_for_replacement(normalized_indices)
    )


def locate_extension_target(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> Tuple[str, Tuple[int, ...]]:
    """
    Locate EXTENSION target information.

    EXTENSION acts on the current route root. The selected root-atom lineages
    are returned as ROUTE_INK values for later reaction execution.
    """

    route_inks = root_atom_indices_to_route_inks(route, atom_indices)

    return route.get_root_id(), route_inks


def locate_edit_targets(
    route: SynthesisRoute,
    atom_indices: Sequence[int],
) -> EditTargets:
    """Resolve one root-ligand edit site into all operation-specific targets."""

    route.validate_topology(validate_atom_map=True)

    normalized_indices = _normalize_root_atom_indices(route, atom_indices)
    route_inks = root_atom_indices_to_route_inks(route, normalized_indices)

    leaf_ids = locate_reference_leaf_nodes(route, normalized_indices)
    removal_ids = locate_removal_nodes(route, normalized_indices)
    replacement_ids = locate_replacement_nodes(route, normalized_indices)

    extension_root_id, extension_route_inks = locate_extension_target(
        route,
        normalized_indices,
    )

    if extension_route_inks != route_inks:
        raise RuntimeError(
            "Internal inconsistency while resolving extension ROUTE_INK values."
        )

    return EditTargets(
        site=EditSite(
            root_atom_indices=normalized_indices,
            route_inks=route_inks,
        ),
        reference_leaf_node_ids=leaf_ids,
        removal_node_ids=removal_ids,
        replacement_node_ids=replacement_ids,
        extension_root_node_id=extension_root_id,
    )


__all__ = [
    "EditDirection",
    "EditSite",
    "EditTargets",
    "root_atom_indices_to_route_inks",
    "locate_reference_leaf_nodes",
    "locate_removal_nodes",
    "locate_replacement_nodes",
    "locate_extension_target",
    "locate_edit_targets",
]
