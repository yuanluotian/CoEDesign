from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence

from .edit_dataset import (
    EditDatasetConfig,
    EditDatasetGenerator,
    GeneratedEdit,
)
from .route_edit import EditDirection


_COMPLETE_MARKER = "_complete.json"
_GENERATOR: EditDatasetGenerator | None = None


def _json_canonical(
    obj: Any,
) -> str:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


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
    *,
    indent: int = 2,
) -> None:
    path = Path(path)

    _atomic_write_text(
        path,
        json.dumps(
            obj,
            indent=indent,
            ensure_ascii=False,
            sort_keys=True,
        ),
    )


def atomic_write_jsonl(
    path: str | Path,
    records: Iterable[dict],
) -> None:
    path = Path(path)

    lines = [
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
        )
        for record in records
    ]

    text = (
        "\n".join(lines)
        + ("\n" if lines else "")
    )

    _atomic_write_text(
        path,
        text,
    )


def _file_stat_signature(
    path: Path,
) -> dict | None:
    if not path.exists():
        return None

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


def build_generation_config(
    *,
    route_root: str | Path,
    branch_library_dir: str | Path,
    edit_config: EditDatasetConfig,
    extension_template_route_limit: int | None,
    directions: Sequence[
        EditDirection | str
    ],
) -> dict:
    """
    Semantic generation configuration.

    Runtime controls such as n_jobs/chunksize/max_routes are intentionally
    excluded, so a partial run can later be resumed with a different process
    count or expanded to more routes without changing dataset semantics.
    """

    route_root = (
        Path(route_root)
        .expanduser()
        .resolve()
    )

    branch_library_dir = (
        Path(branch_library_dir)
        .expanduser()
        .resolve()
    )

    sqlite_path = (
        branch_library_dir
        / "branch_library.sqlite3"
    )

    normalized_directions = [
        EditDirection(
            direction
        ).value
        for direction in directions
    ]

    return {
        "schema_version": 1,

        "route_root":
            str(
                route_root
            ),

        "branch_library_dir":
            str(
                branch_library_dir
            ),

        "branch_library_sqlite":
            _file_stat_signature(
                sqlite_path
            ),

        "edit_dataset_config":
            asdict(
                edit_config
            ),

        "extension_template_route_limit":
            (
                None
                if extension_template_route_limit
                is None
                else int(
                    extension_template_route_limit
                )
            ),

        "directions":
            normalized_directions,
    }


def generation_config_fingerprint(
    config: dict,
) -> str:
    digest = hashlib.sha256(
        _json_canonical(
            config
        ).encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "CFG_"
        + digest[:24]
    )


def route_output_dir(
    *,
    output_root: str | Path,
    source_route_path: str | Path,
) -> Path:
    source_route_path = Path(
        source_route_path
    )

    return (
        Path(output_root)
        / source_route_path.parent.name
        / source_route_path.stem
    )


def route_complete_marker(
    *,
    output_root: str | Path,
    source_route_path: str | Path,
) -> Path:
    return (
        route_output_dir(
            output_root=(
                output_root
            ),
            source_route_path=(
                source_route_path
            ),
        )
        / _COMPLETE_MARKER
    )


def generated_edit_to_record(
    item: GeneratedEdit,
) -> dict:
    return {
        "edit_id":
            item.edit_id,
        "source_route":
            item.source_route_path,
        "direction":
            item.direction,
        "site_atom_indices":
            list(
                item.site_atom_indices
            ),
        "source_root_smiles":
            item.source_root_smiles,
        "edited_root_smiles":
            item.edited_root_smiles,
        "branch_uid":
            item.branch_uid,
        "route_path":
            item.route_path,
        "metadata_path":
            item.metadata_path,
    }


def _completion_record_is_valid(
    record: dict,
    *,
    config_fingerprint: str,
    source_route_path: Path,
) -> bool:

    if (
        record.get("status")
        != "complete"
    ):
        return False

    if (
        record.get(
            "config_fingerprint"
        )
        != config_fingerprint
    ):
        return False

    if (
        Path(
            record.get(
                "source_route",
                "",
            )
        ).resolve()
        != source_route_path.resolve()
    ):
        return False

    edits = record.get(
        "edits",
        [],
    )

    if not isinstance(
        edits,
        list,
    ):
        return False

    for edit in edits:
        route_path = edit.get(
            "route_path"
        )
        metadata_path = edit.get(
            "metadata_path"
        )

        if (
            not route_path
            or not metadata_path
        ):
            return False

        if not Path(
            route_path
        ).exists():
            return False

        if not Path(
            metadata_path
        ).exists():
            return False

    return True


def load_completed_route(
    *,
    output_root: str | Path,
    source_route_path: str | Path,
    config_fingerprint: str,
) -> dict | None:

    source_route_path = (
        Path(
            source_route_path
        )
        .expanduser()
        .resolve()
    )

    marker = (
        route_complete_marker(
            output_root=(
                output_root
            ),
            source_route_path=(
                source_route_path
            ),
        )
    )

    if not marker.exists():
        return None

    try:
        record = json.loads(
            marker.read_text(
                encoding="utf-8"
            )
        )
    except Exception:
        return None

    if not (
        _completion_record_is_valid(
            record,
            config_fingerprint=(
                config_fingerprint
            ),
            source_route_path=(
                source_route_path
            ),
        )
    ):
        return None

    return record


def configure_worker_generator(
    generator: EditDatasetGenerator,
) -> None:
    """
    Store the already-built generator in process-global state.

    With Linux/fork multiprocessing, large read-only candidate indexes are
    inherited copy-on-write instead of rebuilt independently in every worker.
    """

    global _GENERATOR
    _GENERATOR = generator


def process_route_task(
    task: dict,
) -> dict:
    """
    Worker-safe processing of ONE source route.

    The route-specific directory is cleaned before a non-resumed recomputation.
    `_complete.json` is written atomically only after all edits are saved.
    Therefore an interrupted/failed route is never mistaken for completed work.
    """

    if _GENERATOR is None:
        raise RuntimeError(
            "Worker generator is not configured."
        )

    source_route_path = (
        Path(
            task[
                "source_route"
            ]
        )
        .expanduser()
        .resolve()
    )

    directions = tuple(
        EditDirection(
            value
        )
        for value in task[
            "directions"
        ]
    )

    config_fingerprint = str(
        task[
            "config_fingerprint"
        ]
    )

    output_root = (
        _GENERATOR.output_root
    )

    route_dir = (
        route_output_dir(
            output_root=(
                output_root
            ),
            source_route_path=(
                source_route_path
            ),
        )
    )

    # Any directory without a valid complete marker is treated as partial.
    # Remove it before deterministic recomputation so stale edit folders cannot
    # survive from an interrupted attempt.
    if route_dir.exists():
        shutil.rmtree(
            route_dir
        )

    try:
        generated = (
            _GENERATOR
            .generate_route(
                source_route_path,
                directions=(
                    directions
                ),
                save=True,
            )
        )

        records = [
            generated_edit_to_record(
                item
            )
            for item in generated
        ]

        records.sort(
            key=lambda item: (
                item[
                    "direction"
                ],
                item[
                    "edit_id"
                ],
            )
        )

        complete_record = {
            "status":
                "complete",
            "config_fingerprint":
                config_fingerprint,
            "source_route":
                str(
                    source_route_path
                ),
            "n_edits":
                len(
                    records
                ),
            "edits":
                records,
        }

        marker = (
            route_complete_marker(
                output_root=(
                    output_root
                ),
                source_route_path=(
                    source_route_path
                ),
            )
        )

        atomic_write_json(
            marker,
            complete_record,
        )

        return {
            "status":
                "complete",
            "source_route":
                str(
                    source_route_path
                ),
            "n_edits":
                len(
                    records
                ),
            "edits":
                records,
        }

    except Exception as exc:
        return {
            "status":
                "error",
            "source_route":
                str(
                    source_route_path
                ),
            "error_type":
                type(exc).__name__,
            "error":
                str(exc),
        }


__all__ = [
    "atomic_write_json",
    "atomic_write_jsonl",
    "build_generation_config",
    "generation_config_fingerprint",
    "route_output_dir",
    "route_complete_marker",
    "load_completed_route",
    "configure_worker_generator",
    "process_route_task",
]
