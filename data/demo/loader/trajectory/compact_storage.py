from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


SCHEMA_VERSION = 1
MANIFEST_NAME = "compact_manifest.json"
OBJECT_PREFIX = "objects/sha256"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _object_member_name(sha256: str) -> str:
    return f"{OBJECT_PREFIX}/{sha256[:2]}/{sha256}"


def _json_bytes(data) -> bytes:
    return (
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _iter_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def _safe_relative_path(path: str | Path) -> Path:
    rel = Path(path)

    if rel.is_absolute():
        raise ValueError(
            f"Archive logical path must be relative, got: {rel}"
        )

    if any(part in ("", ".", "..") for part in rel.parts):
        raise ValueError(
            f"Unsafe archive logical path: {rel}"
        )

    return rel


@dataclass(frozen=True)
class CompactPackSummary:
    pdb_id: str
    archive_path: str
    logical_file_count: int
    unique_object_count: int
    logical_bytes: int
    unique_object_bytes: int
    exact_dedup_bytes_saved: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "pdb_id": self.pdb_id,
            "archive_path": self.archive_path,
            "logical_file_count": int(self.logical_file_count),
            "unique_object_count": int(self.unique_object_count),
            "logical_bytes": int(self.logical_bytes),
            "unique_object_bytes": int(self.unique_object_bytes),
            "exact_dedup_bytes_saved": int(
                self.exact_dedup_bytes_saved
            ),
        }


def build_lossless_manifest(
    ligand_dir: str | Path,
) -> Tuple[
    Dict[str, object],
    Dict[str, Path],
]:
    """
    Build a byte-lossless content-addressed manifest for one ligand directory.

    Every original file is represented by:
        logical relative path -> SHA256 object

    Exact duplicate files are stored only once. Because the original relative
    path, size, SHA256, and exact object bytes are all retained, unpacking can
    reproduce the original ligand directory byte-for-byte.
    """

    ligand_dir = (
        Path(ligand_dir)
        .expanduser()
        .resolve()
    )

    if not ligand_dir.is_dir():
        raise NotADirectoryError(
            f"Ligand directory does not exist: {ligand_dir}"
        )

    pdb_id = ligand_dir.name

    files: List[Dict[str, object]] = []
    objects: Dict[str, Path] = {}
    trajectories: List[str] = []

    logical_bytes = 0

    for path in _iter_files(ligand_dir):
        rel = path.relative_to(ligand_dir)
        rel_text = rel.as_posix()

        size = int(path.stat().st_size)
        sha256 = _sha256_file(path)

        logical_bytes += size
        objects.setdefault(sha256, path)

        files.append(
            {
                "path": rel_text,
                "sha256": sha256,
                "size": size,
                "object": _object_member_name(sha256),
            }
        )

        if (
            path.name == "trajectory.json"
            and "traj_" in rel_text
        ):
            trajectories.append(rel_text)

    unique_object_bytes = sum(
        int(path.stat().st_size)
        for path in objects.values()
    )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "format": "trajectory_ligand_content_addressed",
        "losslessness": "byte_exact",
        "pdb_id": pdb_id,
        "source_directory_name": pdb_id,
        "logical_file_count": len(files),
        "unique_object_count": len(objects),
        "logical_bytes": int(logical_bytes),
        "unique_object_bytes": int(unique_object_bytes),
        "exact_dedup_bytes_saved": int(
            logical_bytes - unique_object_bytes
        ),
        "trajectory_manifests": sorted(trajectories),
        "files": files,
    }

    return manifest, objects


def _add_bytes_to_tar(
    tar: tarfile.TarFile,
    member_name: str,
    data: bytes,
) -> None:
    info = tarfile.TarInfo(
        name=member_name
    )
    info.size = len(data)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""

    tar.addfile(
        info,
        io.BytesIO(data),
    )


def _add_file_to_tar(
    tar: tarfile.TarFile,
    member_name: str,
    source_path: Path,
) -> None:
    info = tar.gettarinfo(
        str(source_path),
        arcname=member_name,
    )

    # Make archive metadata deterministic. File bytes remain unchanged.
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o644

    with source_path.open("rb") as handle:
        tar.addfile(
            info,
            handle,
        )


def pack_ligand_directory(
    ligand_dir: str | Path,
    archive_path: str | Path,
    *,
    compression_level: int = 8,
    overwrite: bool = False,
) -> CompactPackSummary:
    """
    Pack one raw ligand directory into a byte-lossless .tar.zst archive.

    Requires the `zstandard` Python package.

    Storage model:
        compact_manifest.json
        objects/sha256/xx/<sha256>

    Exact duplicate logical files share one object.
    """

    try:
        import zstandard as zstd
    except ImportError as exc:
        raise RuntimeError(
            "Compact .tar.zst storage requires the `zstandard` package. "
            "Install it with: pip install zstandard"
        ) from exc

    ligand_dir = (
        Path(ligand_dir)
        .expanduser()
        .resolve()
    )

    archive_path = (
        Path(archive_path)
        .expanduser()
        .resolve()
    )

    if archive_path.suffixes[-2:] != [".tar", ".zst"]:
        raise ValueError(
            "archive_path must end with .tar.zst"
        )

    if archive_path.exists() and not overwrite:
        raise FileExistsError(
            f"Archive already exists: {archive_path}"
        )

    archive_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest, objects = (
        build_lossless_manifest(
            ligand_dir
        )
    )

    tmp_path = archive_path.with_name(
        archive_path.name + ".tmp"
    )

    if tmp_path.exists():
        tmp_path.unlink()

    compressor = zstd.ZstdCompressor(
        level=int(compression_level),
        threads=0,
        write_checksum=True,
        write_content_size=True,
    )

    try:
        with tmp_path.open("wb") as raw_handle:
            with compressor.stream_writer(
                raw_handle,
                closefd=False,
            ) as compressed_handle:
                with tarfile.open(
                    fileobj=compressed_handle,
                    mode="w|",
                    format=tarfile.PAX_FORMAT,
                ) as tar:
                    _add_bytes_to_tar(
                        tar,
                        MANIFEST_NAME,
                        _json_bytes(manifest),
                    )

                    for sha256 in sorted(objects):
                        _add_file_to_tar(
                            tar,
                            _object_member_name(
                                sha256
                            ),
                            objects[sha256],
                        )

        os.replace(
            tmp_path,
            archive_path,
        )

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return CompactPackSummary(
        pdb_id=str(
            manifest["pdb_id"]
        ),
        archive_path=str(
            archive_path
        ),
        logical_file_count=int(
            manifest["logical_file_count"]
        ),
        unique_object_count=int(
            manifest["unique_object_count"]
        ),
        logical_bytes=int(
            manifest["logical_bytes"]
        ),
        unique_object_bytes=int(
            manifest["unique_object_bytes"]
        ),
        exact_dedup_bytes_saved=int(
            manifest[
                "exact_dedup_bytes_saved"
            ]
        ),
    )


def _read_archive_members(
    archive_path: Path,
):
    try:
        import zstandard as zstd
    except ImportError as exc:
        raise RuntimeError(
            "Reading .tar.zst requires the `zstandard` package. "
            "Install it with: pip install zstandard"
        ) from exc

    raw_handle = archive_path.open("rb")
    decompressor = zstd.ZstdDecompressor()
    stream = decompressor.stream_reader(
        raw_handle
    )
    tar = tarfile.open(
        fileobj=stream,
        mode="r|",
    )

    return raw_handle, stream, tar


def verify_ligand_archive(
    archive_path: str | Path,
) -> Dict[str, object]:
    """
    Verify every content-addressed object against its SHA256 and size.
    """

    archive_path = (
        Path(archive_path)
        .expanduser()
        .resolve()
    )

    manifest = None
    observed_objects: Dict[
        str,
        Tuple[int, str],
    ] = {}

    raw_handle, stream, tar = (
        _read_archive_members(
            archive_path
        )
    )

    try:
        for member in tar:
            if not member.isfile():
                continue

            extracted = tar.extractfile(
                member
            )

            if extracted is None:
                raise RuntimeError(
                    f"Could not read archive member: {member.name}"
                )

            data = extracted.read()

            if member.name == MANIFEST_NAME:
                manifest = json.loads(
                    data.decode("utf-8")
                )
                continue

            if member.name.startswith(
                OBJECT_PREFIX + "/"
            ):
                sha256 = (
                    member.name
                    .rsplit("/", 1)[-1]
                )

                observed_objects[
                    sha256
                ] = (
                    len(data),
                    _sha256_bytes(data),
                )
    finally:
        tar.close()
        stream.close()
        raw_handle.close()

    if manifest is None:
        raise ValueError(
            f"{MANIFEST_NAME} missing from {archive_path}"
        )

    missing = []
    mismatched = []

    expected_objects = {
        str(record["sha256"]):
            int(record["size"])
        for record in manifest[
            "files"
        ]
    }

    for sha256, expected_size in (
        expected_objects.items()
    ):
        observed = observed_objects.get(
            sha256
        )

        if observed is None:
            missing.append(
                sha256
            )
            continue

        observed_size, observed_hash = (
            observed
        )

        if (
            observed_size != expected_size
            or observed_hash != sha256
        ):
            mismatched.append(
                {
                    "sha256": sha256,
                    "expected_size":
                        expected_size,
                    "observed_size":
                        observed_size,
                    "observed_hash":
                        observed_hash,
                }
            )

    extra = sorted(
        set(observed_objects)
        - set(expected_objects)
    )

    ok = (
        not missing
        and not mismatched
        and not extra
    )

    return {
        "ok": bool(ok),
        "archive_path": str(
            archive_path
        ),
        "pdb_id": manifest.get(
            "pdb_id"
        ),
        "logical_file_count": int(
            manifest.get(
                "logical_file_count",
                0,
            )
        ),
        "expected_unique_objects": len(
            expected_objects
        ),
        "observed_unique_objects": len(
            observed_objects
        ),
        "missing_objects": missing,
        "mismatched_objects": mismatched,
        "extra_objects": extra,
    }


def unpack_ligand_archive(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """
    Reconstruct the original ligand directory byte-for-byte from the archive.
    """

    archive_path = (
        Path(archive_path)
        .expanduser()
        .resolve()
    )

    output_dir = (
        Path(output_dir)
        .expanduser()
        .resolve()
    )

    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}"
            )
        shutil.rmtree(
            output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = None
    object_paths: Dict[
        str,
        Path,
    ] = {}

    with tempfile.TemporaryDirectory(
        prefix="trajectory_objects_"
    ) as tmp_name:
        tmp_dir = Path(
            tmp_name
        )

        raw_handle, stream, tar = (
            _read_archive_members(
                archive_path
            )
        )

        try:
            for member in tar:
                if not member.isfile():
                    continue

                extracted = tar.extractfile(
                    member
                )

                if extracted is None:
                    raise RuntimeError(
                        f"Could not read archive member: {member.name}"
                    )

                data = extracted.read()

                if member.name == MANIFEST_NAME:
                    manifest = json.loads(
                        data.decode(
                            "utf-8"
                        )
                    )
                    continue

                if member.name.startswith(
                    OBJECT_PREFIX + "/"
                ):
                    sha256 = (
                        member.name
                        .rsplit("/", 1)[-1]
                    )

                    observed = (
                        _sha256_bytes(
                            data
                        )
                    )

                    if observed != sha256:
                        raise ValueError(
                            "Object checksum mismatch while unpacking: "
                            f"expected={sha256}, observed={observed}"
                        )

                    path = (
                        tmp_dir
                        / sha256
                    )

                    path.write_bytes(
                        data
                    )

                    object_paths[
                        sha256
                    ] = path
        finally:
            tar.close()
            stream.close()
            raw_handle.close()

        if manifest is None:
            raise ValueError(
                f"{MANIFEST_NAME} missing from {archive_path}"
            )

        for record in manifest[
            "files"
        ]:
            rel = _safe_relative_path(
                record["path"]
            )

            sha256 = str(
                record["sha256"]
            )

            source = (
                object_paths.get(
                    sha256
                )
            )

            if source is None:
                raise ValueError(
                    f"Missing object {sha256} required by {rel}"
                )

            destination = (
                output_dir
                / rel
            )

            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            shutil.copyfile(
                source,
                destination,
            )

            if (
                int(
                    destination
                    .stat()
                    .st_size
                )
                != int(
                    record["size"]
                )
            ):
                raise ValueError(
                    f"Size mismatch after reconstruction: {rel}"
                )

            if (
                _sha256_file(
                    destination
                )
                != sha256
            ):
                raise ValueError(
                    f"SHA256 mismatch after reconstruction: {rel}"
                )

    return output_dir


def compare_directory_bytes(
    source_dir: str | Path,
    reconstructed_dir: str | Path,
) -> Dict[str, object]:
    """
    Compare two directory trees by logical path, size, and SHA256.
    """

    source_dir = (
        Path(source_dir)
        .expanduser()
        .resolve()
    )

    reconstructed_dir = (
        Path(reconstructed_dir)
        .expanduser()
        .resolve()
    )

    source = {
        path.relative_to(
            source_dir
        ).as_posix(): (
            int(
                path.stat().st_size
            ),
            _sha256_file(
                path
            ),
        )
        for path in _iter_files(
            source_dir
        )
    }

    reconstructed = {
        path.relative_to(
            reconstructed_dir
        ).as_posix(): (
            int(
                path.stat().st_size
            ),
            _sha256_file(
                path
            ),
        )
        for path in _iter_files(
            reconstructed_dir
        )
    }

    source_paths = set(
        source
    )
    reconstructed_paths = set(
        reconstructed
    )

    missing = sorted(
        source_paths
        - reconstructed_paths
    )

    extra = sorted(
        reconstructed_paths
        - source_paths
    )

    mismatched = [
        path
        for path in sorted(
            source_paths
            & reconstructed_paths
        )
        if source[path]
        != reconstructed[path]
    ]

    return {
        "ok": bool(
            not missing
            and not extra
            and not mismatched
        ),
        "source_file_count": len(
            source
        ),
        "reconstructed_file_count": len(
            reconstructed
        ),
        "missing": missing,
        "extra": extra,
        "mismatched": mismatched,
    }


__all__ = [
    "CompactPackSummary",
    "build_lossless_manifest",
    "pack_ligand_directory",
    "verify_ligand_archive",
    "unpack_ligand_archive",
    "compare_directory_bytes",
]
