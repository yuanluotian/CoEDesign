from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Tuple, TYPE_CHECKING

from .route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
)
from .route_edit import EditDirection, EditSite

if TYPE_CHECKING:
    from .edit_validation import EditValidationReport


@dataclass(frozen=True)
class RootAtomCorrespondence:
    """
    Atom correspondence between the SOURCE ligand root and an EDITED root.

    All correspondence is derived from persistent ROUTE_INK lineage.

    The most important downstream mapping is:

        edited root atom idx -> source root atom idx

    For original PDBBind ligands, when ORIG_ATOM_IDX exists on the source
    root, we additionally provide:

        edited root atom idx -> original input-ligand atom idx

    Added atoms intentionally have no source/original correspondence.
    """

    source_root_atom_count: int
    edited_root_atom_count: int

    edited_to_source_atom_idx: Dict[int, int]
    source_to_edited_atom_idx: Dict[int, int]

    edited_to_orig_atom_idx: Dict[int, int]

    # Serialization-stable persisted coordinate correspondence.
    #
    # RDKit atom indices are molecule-instance local and may change when a
    # molecule is serialized to mapped SMILES and reconstructed. ROUTE_INK,
    # in contrast, is explicitly persisted as an atom property. Therefore
    # this mapping is the authoritative bridge for saved datasets:
    #
    #     edited ROUTE_INK -> original PDBBind ORIG_ATOM_IDX
    #
    route_ink_to_orig_atom_idx: Dict[int, int]

    surviving_route_inks: Tuple[int, ...]
    removed_source_route_inks: Tuple[int, ...]
    added_edited_route_inks: Tuple[int, ...]

    @property
    def n_surviving(self) -> int:
        return len(
            self.surviving_route_inks
        )

    @property
    def n_removed(self) -> int:
        return len(
            self.removed_source_route_inks
        )

    @property
    def n_added(self) -> int:
        return len(
            self.added_edited_route_inks
        )

    def to_dict(
        self,
    ) -> Dict[str, Any]:
        return {
            "source_root_atom_count":
                int(
                    self.source_root_atom_count
                ),
            "edited_root_atom_count":
                int(
                    self.edited_root_atom_count
                ),
            "edited_to_source_atom_idx":
                {
                    str(k): int(v)
                    for k, v in (
                        self
                        .edited_to_source_atom_idx
                        .items()
                    )
                },
            "source_to_edited_atom_idx":
                {
                    str(k): int(v)
                    for k, v in (
                        self
                        .source_to_edited_atom_idx
                        .items()
                    )
                },
            "edited_to_orig_atom_idx":
                {
                    str(k): int(v)
                    for k, v in (
                        self
                        .edited_to_orig_atom_idx
                        .items()
                    )
                },
            "route_ink_to_orig_atom_idx":
                {
                    str(k): int(v)
                    for k, v in (
                        self
                        .route_ink_to_orig_atom_idx
                        .items()
                    )
                },
            "surviving_route_inks":
                list(
                    self.surviving_route_inks
                ),
            "removed_source_route_inks":
                list(
                    self.removed_source_route_inks
                ),
            "added_edited_route_inks":
                list(
                    self.added_edited_route_inks
                ),
        }


@dataclass
class UnifiedEditResult:
    """
    Common result contract for REMOVAL / REPLACEMENT / EXTENSION.

    Operation-specific details are stored in `operation_metadata`, while all
    downstream code can rely on the same fields for:
      - edited route,
      - edit direction/site,
      - root-atom correspondence,
      - validation,
      - source/branch provenance.
    """

    direction: EditDirection
    route: SynthesisRoute
    site: EditSite

    correspondence: RootAtomCorrespondence
    validation: "EditValidationReport"

    source_to_new_node_ids: Dict[
        str,
        str,
    ] = field(
        default_factory=dict
    )

    branch_to_new_node_ids: Dict[
        str,
        str,
    ] = field(
        default_factory=dict
    )

    branch_route_ink_map: Dict[
        int,
        int,
    ] = field(
        default_factory=dict
    )

    branch_uid: str | None = None

    operation_metadata: Dict[
        str,
        Any,
    ] = field(
        default_factory=dict
    )

    def to_metadata_dict(
        self,
    ) -> Dict[str, Any]:
        """
        JSON-friendly edit metadata.

        The SynthesisRoute itself is deliberately excluded; callers can save
        it with the route's native serializer.
        """

        return {
            "direction":
                self.direction.value,
            "site": {
                "root_atom_indices":
                    list(
                        self
                        .site
                        .root_atom_indices
                    ),
                "route_inks":
                    list(
                        self
                        .site
                        .route_inks
                    ),
            },
            "correspondence":
                self
                .correspondence
                .to_dict(),
            "validation":
                self
                .validation
                .to_dict(),
            "source_to_new_node_ids":
                dict(
                    self
                    .source_to_new_node_ids
                ),
            "branch_to_new_node_ids":
                dict(
                    self
                    .branch_to_new_node_ids
                ),
            "branch_route_ink_map":
                {
                    str(k): int(v)
                    for k, v in (
                        self
                        .branch_route_ink_map
                        .items()
                    )
                },
            "branch_uid":
                self.branch_uid,
            "operation_metadata":
                dict(
                    self.operation_metadata
                ),
        }


def _root_route_ink_index(
    route: SynthesisRoute,
) -> Dict[
    int,
    int,
]:
    """
    ROUTE_INK -> root RDKit atom index.
    """

    root = route.get_root_mol()

    mapping: Dict[
        int,
        int,
    ] = {}

    for atom in root.GetAtoms():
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


def build_root_atom_correspondence(
    source_route: SynthesisRoute,
    edited_route: SynthesisRoute,
    *,
    require_source_orig_atom_idx: bool = False,
) -> RootAtomCorrespondence:
    """
    Build final-root correspondence using ROUTE_INK only.

    This replaces the old TMP_ROUTE_INDEX / negative-ROUTE_INK bookkeeping.

    Added edited atoms:
        ROUTE_INK exists only in edited root -> no source correspondence.

    Removed source atoms:
        ROUTE_INK exists only in source root.

    Surviving atoms:
        same ROUTE_INK appears in both roots.
    """

    source_route.validate_topology(
        validate_atom_map=True
    )

    edited_route.validate_topology(
        validate_atom_map=True
    )

    source_root = (
        source_route.get_root_mol()
    )

    edited_root = (
        edited_route.get_root_mol()
    )

    source_index = (
        _root_route_ink_index(
            source_route
        )
    )

    edited_index = (
        _root_route_ink_index(
            edited_route
        )
    )

    source_inks = set(
        source_index
    )

    edited_inks = set(
        edited_index
    )

    surviving = tuple(
        sorted(
            source_inks
            & edited_inks
        )
    )

    removed = tuple(
        sorted(
            source_inks
            - edited_inks
        )
    )

    added = tuple(
        sorted(
            edited_inks
            - source_inks
        )
    )

    # A persistent ROUTE_INK denotes one physical atom lineage.  The
    # chemical element therefore cannot change across the edit.  Check this
    # before using shared ROUTE_INKs to reconstruct original-coordinate
    # correspondence.
    for route_ink in surviving:
        source_atom_idx = int(
            source_index[
                route_ink
            ]
        )

        edited_atom_idx = int(
            edited_index[
                route_ink
            ]
        )

        source_atom = (
            source_root
            .GetAtomWithIdx(
                source_atom_idx
            )
        )

        edited_atom = (
            edited_root
            .GetAtomWithIdx(
                edited_atom_idx
            )
        )

        if (
            int(
                source_atom.GetAtomicNum()
            )
            != int(
                edited_atom.GetAtomicNum()
            )
        ):
            raise ValueError(
                "ROUTE_INK lineage changes atomic number between "
                "source and edited roots: "
                f"ROUTE_INK={route_ink}, "
                f"source_atom_idx={source_atom_idx}, "
                f"source_Z={source_atom.GetAtomicNum()}, "
                f"edited_atom_idx={edited_atom_idx}, "
                f"edited_Z={edited_atom.GetAtomicNum()}."
            )

    edited_to_source = {
        int(
            edited_index[
                route_ink
            ]
        ):
        int(
            source_index[
                route_ink
            ]
        )
        for route_ink in surviving
    }

    source_to_edited = {
        source_idx:
            edited_idx
        for (
            edited_idx,
            source_idx,
        ) in (
            edited_to_source
            .items()
        )
    }

    edited_to_orig = {}
    route_ink_to_orig = {}

    for route_ink in surviving:
        source_atom_idx = (
            source_index[
                route_ink
            ]
        )

        source_atom = (
            source_root
            .GetAtomWithIdx(
                source_atom_idx
            )
        )

        orig_idx = (
            get_atom_int_prop(
                source_atom,
                ORIG_ATOM_IDX,
            )
        )

        if orig_idx is None:
            if (
                require_source_orig_atom_idx
            ):
                raise ValueError(
                    "Source root atom is missing "
                    f"{ORIG_ATOM_IDX}: "
                    f"atom_idx={source_atom_idx}, "
                    f"ROUTE_INK={route_ink}."
                )

            continue

        edited_atom_idx = (
            edited_index[
                route_ink
            ]
        )

        edited_to_orig[
            int(
                edited_atom_idx
            )
        ] = int(
            orig_idx
        )

        route_ink_to_orig[
            int(
                route_ink
            )
        ] = int(
            orig_idx
        )

    if require_source_orig_atom_idx:
        for atom in (
            source_root.GetAtoms()
        ):
            if (
                get_atom_int_prop(
                    atom,
                    ORIG_ATOM_IDX,
                )
                is None
            ):
                raise ValueError(
                    "Source root does not have complete "
                    f"{ORIG_ATOM_IDX} coverage."
                )

    return RootAtomCorrespondence(
        source_root_atom_count=(
            source_root.GetNumAtoms()
        ),
        edited_root_atom_count=(
            edited_root.GetNumAtoms()
        ),
        edited_to_source_atom_idx=(
            edited_to_source
        ),
        source_to_edited_atom_idx=(
            source_to_edited
        ),
        edited_to_orig_atom_idx=(
            edited_to_orig
        ),
        route_ink_to_orig_atom_idx=(
            route_ink_to_orig
        ),
        surviving_route_inks=(
            surviving
        ),
        removed_source_route_inks=(
            removed
        ),
        added_edited_route_inks=(
            added
        ),
    )


__all__ = [
    "RootAtomCorrespondence",
    "UnifiedEditResult",
    "build_root_atom_correspondence",
]
