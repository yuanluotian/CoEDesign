from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

from .coordinate_seed import build_coordinate_seed
from .edited_ligand_3d import (
    complete_edited_ligand_3d,
    save_completed_ligand_npz,
    save_completed_ligand_sdf,
)
from .route import (
    ORIG_ATOM_IDX,
    ROUTE_INK,
    SynthesisRoute,
    get_atom_int_prop,
)


_COMPLETE_MARKER = "_complete.json"


@dataclass(frozen=True)
class Edit3DConfig:
    seed: int = 42

    max_embed_attempts: int = 8
    max_opt_iterations: int = 1000

    local_anchor_radius: int = 2
    local_anchor_max_atoms: int = 12

    min_allowed_heavy_distance: float = 0.50
    min_allowed_added_nonbonded_distance: float = 0.50

    require_force_field: bool = False


def _atomic_write_text(
    path: Path,
    text: str,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp = path.with_name(
        path.name
        + f".tmp.{os.getpid()}"
    )

    tmp.write_text(
        text,
        encoding="utf-8",
    )

    os.replace(
        tmp,
        path,
    )


def atomic_write_json(
    path: str | Path,
    obj: Any,
) -> None:

    _atomic_write_text(
        Path(path),
        json.dumps(
            obj,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        ),
    )


def atomic_write_jsonl(
    path: str | Path,
    records: Iterable[dict],
) -> None:

    lines = [
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
        )
        for record in records
    ]

    _atomic_write_text(
        Path(path),
        (
            "\n".join(lines)
            + ("\n" if lines else "")
        ),
    )


def _sha256_file(
    path: Path,
) -> str:

    digest = hashlib.sha256()

    with path.open(
        "rb",
    ) as f:

        while True:

            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def _file_stat_signature(
    path: Path,
) -> dict:

    stat = path.stat()

    return {
        "path":
            str(
                path.resolve()
            ),
        "size":
            int(
                stat.st_size
            ),
        "mtime_ns":
            int(
                stat.st_mtime_ns
            ),
    }


def stable_edit_seed(
    global_seed: int,
    edit_id: str,
) -> int:

    digest = hashlib.sha256(
        (
            f"{int(global_seed)}|"
            f"{edit_id}"
        ).encode(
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


def _load_json(
    path: Path,
) -> dict:

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def _source_edit_config_fingerprint(
    edit_root: Path,
) -> str | None:

    path = (
        edit_root
        / "generation_config.json"
    )

    if not path.exists():
        return None

    try:
        data = _load_json(
            path
        )
    except Exception:
        return None

    value = data.get(
        "config_fingerprint"
    )

    if value is None:
        return None

    return str(
        value
    )


def build_generation_config(
    *,
    edit_root: str | Path,
    retrosynthesis_root: str | Path,
    config: Edit3DConfig,
) -> dict:
    """
    Semantic configuration for the 3D dataset.

    Runtime controls such as n_jobs, max_edits and edit_offset are deliberately
    excluded so the same output root can be resumed/expanded later.
    """

    edit_root = (
        Path(edit_root)
        .expanduser()
        .resolve()
    )

    retrosynthesis_root = (
        Path(retrosynthesis_root)
        .expanduser()
        .resolve()
    )

    return {
        "schema_version":
            1,

        "edit_root":
            str(
                edit_root
            ),

        "source_edit_config_fingerprint":
            _source_edit_config_fingerprint(
                edit_root
            ),

        "retrosynthesis_root":
            str(
                retrosynthesis_root
            ),

        "edit_3d_config":
            asdict(
                config
            ),
    }


def generation_config_fingerprint(
    config: Mapping[
        str,
        Any,
    ],
) -> str:

    payload = json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False,
        separators=(
            ",",
            ":",
        ),
    )

    digest = hashlib.sha256(
        payload.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "CFG3D_"
        + digest[:24]
    )


def edit_output_dir(
    *,
    output_root: str | Path,
    record: Mapping[
        str,
        Any,
    ],
) -> Path:

    source_route = Path(
        str(
            record[
                "source_route"
            ]
        )
    )

    return (
        Path(
            output_root
        )
        / source_route.parent.name
        / source_route.stem
        / str(
            record[
                "edit_id"
            ]
        )
    )


def completion_marker_path(
    *,
    output_root: str | Path,
    record: Mapping[
        str,
        Any,
    ],
) -> Path:

    return (
        edit_output_dir(
            output_root=(
                output_root
            ),
            record=(
                record
            ),
        )
        / _COMPLETE_MARKER
    )


def build_input_fingerprint(
    record: Mapping[
        str,
        Any,
    ],
    *,
    retrosynthesis_root: str | Path,
) -> str:
    """
    Fingerprint the exact edit inputs used for this 3D structure.

    route.json / metadata.json are content-hashed. The original coordinate file
    uses a stat signature because many edits share the same PDBBind coordinate
    file; this avoids repeatedly hashing the same larger file during resume.
    """

    route_path = Path(
        str(
            record[
                "route_path"
            ]
        )
    )

    metadata_path = Path(
        str(
            record[
                "metadata_path"
            ]
        )
    )

    metadata = _load_json(
        metadata_path
    )

    coordinate_path = (
        Path(
            retrosynthesis_root
        )
        .expanduser()
        .resolve()
        / str(
            metadata[
                "source_pdb_id"
            ]
        )
        / "ligand_coords.npz"
    )

    payload = {
        "edit_id":
            str(
                record[
                    "edit_id"
                ]
            ),
        "route_sha256":
            _sha256_file(
                route_path
            ),
        "metadata_sha256":
            _sha256_file(
                metadata_path
            ),
        "coordinate_file":
            _file_stat_signature(
                coordinate_path
            ),
    }

    digest = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(
                ",",
                ":",
            ),
        ).encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "IN3D_"
        + digest[:24]
    )


def _source_route_ink_to_orig(
    source_route: SynthesisRoute,
    surviving_route_inks,
) -> Dict[
    int,
    int,
]:

    wanted = {
        int(x)
        for x in surviving_route_inks
    }

    result = {}

    for atom in (
        source_route
        .get_root_mol()
        .GetAtoms()
    ):

        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        if (
            route_ink is None
            or int(
                route_ink
            )
            not in wanted
        ):
            continue

        orig_idx = (
            get_atom_int_prop(
                atom,
                ORIG_ATOM_IDX,
            )
        )

        if orig_idx is None:
            raise ValueError(
                "Surviving source root atom is missing ORIG_ATOM_IDX: "
                f"ROUTE_INK={route_ink}"
            )

        result[
            int(
                route_ink
            )
        ] = int(
            orig_idx
        )

    missing = (
        wanted
        - set(
            result
        )
    )

    if missing:
        raise ValueError(
            "Could not reconstruct ROUTE_INK -> ORIG_ATOM_IDX for "
            f"{sorted(missing)}"
        )

    return result


def _route_ink_to_orig_from_metadata(
    metadata: Mapping[
        str,
        Any,
    ],
) -> tuple[
    Dict[int, int],
    str,
]:

    correspondence = (
        metadata[
            "correspondence"
        ]
    )

    persisted = (
        correspondence.get(
            "route_ink_to_orig_atom_idx"
        )
    )

    if persisted is not None:

        return (
            {
                int(k):
                    int(v)
                for k, v
                in persisted.items()
            },
            "metadata",
        )

    source_route = (
        SynthesisRoute.load(
            Path(
                metadata[
                    "source_route"
                ]
            )
        )
    )

    return (
        _source_route_ink_to_orig(
            source_route,
            correspondence[
                "surviving_route_inks"
            ],
        ),
        "reconstructed_from_source_route",
    )


def load_completed_edit(
    *,
    output_root: str | Path,
    record: Mapping[
        str,
        Any,
    ],
    config_fingerprint: str,
    input_fingerprint: str,
) -> dict | None:

    marker = (
        completion_marker_path(
            output_root=(
                output_root
            ),
            record=(
                record
            ),
        )
    )

    if not marker.exists():
        return None

    try:
        data = _load_json(
            marker
        )
    except Exception:
        return None

    if (
        data.get(
            "status"
        )
        != "complete"
    ):
        return None

    if (
        data.get(
            "config_fingerprint"
        )
        != config_fingerprint
    ):
        return None

    if (
        data.get(
            "input_fingerprint"
        )
        != input_fingerprint
    ):
        return None

    if (
        data.get(
            "edit_id"
        )
        != str(
            record[
                "edit_id"
            ]
        )
    ):
        return None

    output = data.get(
        "output",
        {}
    )

    required = (
        "ligand_sdf",
        "ligand_coords_npz",
        "geometry_json",
    )

    for key in required:

        path = output.get(
            key
        )

        if (
            not path
            or not Path(
                path
            ).exists()
        ):
            return None

    return data


def process_edit_task(
    task: Mapping[
        str,
        Any,
    ],
) -> dict:

    record = dict(
        task[
            "record"
        ]
    )

    output_root = Path(
        str(
            task[
                "output_root"
            ]
        )
    )

    retrosynthesis_root = Path(
        str(
            task[
                "retrosynthesis_root"
            ]
        )
    )

    config = Edit3DConfig(
        **dict(
            task[
                "edit_3d_config"
            ]
        )
    )

    config_fingerprint = str(
        task[
            "config_fingerprint"
        ]
    )

    input_fingerprint = str(
        task[
            "input_fingerprint"
        ]
    )

    edit_dir = (
        edit_output_dir(
            output_root=(
                output_root
            ),
            record=(
                record
            ),
        )
    )

    # Any non-resumed directory is treated as partial/stale.
    if edit_dir.exists():
        shutil.rmtree(
            edit_dir
        )

    edit_id = str(
        record[
            "edit_id"
        ]
    )

    try:
        metadata = _load_json(
            Path(
                record[
                    "metadata_path"
                ]
            )
        )

        edited_route = (
            SynthesisRoute.load(
                Path(
                    record[
                        "route_path"
                    ]
                )
            )
        )

        (
            route_ink_to_orig,
            mapping_source,
        ) = (
            _route_ink_to_orig_from_metadata(
                metadata
            )
        )

        source_coordinate_npz = (
            retrosynthesis_root
            / str(
                metadata[
                    "source_pdb_id"
                ]
            )
            / "ligand_coords.npz"
        )

        seed = (
            build_coordinate_seed(
                edited_route,
                source_coordinate_npz,
                route_ink_to_orig_atom_idx=(
                    route_ink_to_orig
                ),
            )
        )

        result = (
            complete_edited_ligand_3d(
                edited_route,
                seed,
                random_seed=(
                    stable_edit_seed(
                        config.seed,
                        edit_id,
                    )
                ),
                max_embed_attempts=(
                    config
                    .max_embed_attempts
                ),
                max_opt_iterations=(
                    config
                    .max_opt_iterations
                ),
                local_anchor_radius=(
                    config
                    .local_anchor_radius
                ),
                local_anchor_max_atoms=(
                    config
                    .local_anchor_max_atoms
                ),
                min_allowed_heavy_distance=(
                    config
                    .min_allowed_heavy_distance
                ),
                min_allowed_added_nonbonded_distance=(
                    config
                    .min_allowed_added_nonbonded_distance
                ),
                require_force_field=(
                    config
                    .require_force_field
                ),
            )
        )

        edit_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        ligand_sdf = (
            edit_dir
            / "ligand.sdf"
        )

        ligand_coords_npz = (
            edit_dir
            / "ligand_coords.npz"
        )

        geometry_json = (
            edit_dir
            / "geometry.json"
        )

        save_completed_ligand_sdf(
            result,
            ligand_sdf,
        )

        save_completed_ligand_npz(
            result,
            ligand_coords_npz,
        )

        geometry = {
            "schema_version":
                1,
            "edit_id":
                edit_id,
            "direction":
                str(
                    record[
                        "direction"
                    ]
                ),
            "source_route":
                str(
                    record[
                        "source_route"
                    ]
                ),
            "source_pdb_id":
                str(
                    metadata[
                        "source_pdb_id"
                    ]
                ),
            "mapping_source":
                mapping_source,
            "geometry":
                result
                .summary_dict(),
        }

        atomic_write_json(
            geometry_json,
            geometry,
        )

        manifest_record = {
            "edit_id":
                edit_id,
            "direction":
                str(
                    record[
                        "direction"
                    ]
                ),
            "source_route":
                str(
                    record[
                        "source_route"
                    ]
                ),
            "source_edit_route":
                str(
                    record[
                        "route_path"
                    ]
                ),
            "source_edit_metadata":
                str(
                    record[
                        "metadata_path"
                    ]
                ),
            "source_pdb_id":
                str(
                    metadata[
                        "source_pdb_id"
                    ]
                ),
            "mapping_source":
                mapping_source,
            "ligand_sdf":
                str(
                    ligand_sdf
                    .resolve()
                ),
            "ligand_coords_npz":
                str(
                    ligand_coords_npz
                    .resolve()
                ),
            "geometry_json":
                str(
                    geometry_json
                    .resolve()
                ),
            **result.summary_dict(),
        }

        complete_record = {
            "status":
                "complete",
            "config_fingerprint":
                config_fingerprint,
            "input_fingerprint":
                input_fingerprint,
            "edit_id":
                edit_id,
            "output": {
                "ligand_sdf":
                    manifest_record[
                        "ligand_sdf"
                    ],
                "ligand_coords_npz":
                    manifest_record[
                        "ligand_coords_npz"
                    ],
                "geometry_json":
                    manifest_record[
                        "geometry_json"
                    ],
            },
            "manifest_record":
                manifest_record,
        }

        atomic_write_json(
            edit_dir
            / _COMPLETE_MARKER,
            complete_record,
        )

        return {
            "status":
                "complete",
            "edit_id":
                edit_id,
            "manifest_record":
                manifest_record,
        }

    except Exception as exc:

        return {
            "status":
                "error",
            "edit_id":
                edit_id,
            "direction":
                str(
                    record.get(
                        "direction",
                        "",
                    )
                ),
            "source_route":
                str(
                    record.get(
                        "source_route",
                        "",
                    )
                ),
            "route_path":
                str(
                    record.get(
                        "route_path",
                        "",
                    )
                ),
            "error_type":
                type(
                    exc
                ).__name__,
            "error":
                str(
                    exc
                ),
        }


__all__ = [
    "Edit3DConfig",
    "atomic_write_json",
    "atomic_write_jsonl",
    "build_generation_config",
    "generation_config_fingerprint",
    "stable_edit_seed",
    "edit_output_dir",
    "completion_marker_path",
    "build_input_fingerprint",
    "load_completed_edit",
    "process_edit_task",
]
