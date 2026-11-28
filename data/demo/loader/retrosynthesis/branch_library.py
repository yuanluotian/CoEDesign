# /data/coedesign/dataset_curation/src/retrosynthesis/branch_library.py

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing as mp
import random
import shutil
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

from .branch import (
    branch_root_smiles,
    branch_tree_signature,
    branch_tree_signature_from_node,
    canonicalize_smiles,
    count_reaction_steps_from_node,
    extract_branch,
    is_leaf_only_branch,
    validate_branch,
)
from .route import SynthesisRoute


# ============================================================
# Constants
# ============================================================

BRANCH_UID_PREFIX = "BR"

DEFAULT_MAX_BRANCHES_PER_ROOT = 10
DEFAULT_FREQUENCY_TOP_K = 5
DEFAULT_RANDOM_SEED = 42
DEFAULT_RANDOM_WEIGHT_POWER = 0.5

# Branch-library admission filters.
#
# A branch is retained only when:
#   1) its root molecule has at most DEFAULT_MAX_ROOT_HEAVY_ATOMS heavy atoms;
#   2) its synthesis depth, defined as the maximum number of RxnNodes on any
#      root-to-leaf path, is at most DEFAULT_MAX_BRANCH_DEPTH.
#
# Under this definition a molecule-only branch has depth 0.
DEFAULT_MAX_ROOT_HEAVY_ATOMS = 24
DEFAULT_MAX_BRANCH_DEPTH = 3


# ============================================================
# Stable branch identity
# ============================================================

def make_branch_uid(
    canonical_root_smiles: str,
    branch_signature: str,
) -> str:
    """
    Build a stable branch identifier.

    Unlike selected_branch_id, this identifier does not depend on global
    iteration order.

    Identity is based on:

        canonical root chemical identity
        +
        complete synthesis-tree signature

    Example
    -------
        BR_2ad53f3cfaeaaf923ad63d04
    """

    payload = (
        canonical_root_smiles
        + "|"
        + branch_signature
    )

    digest = hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()

    return (
        f"{BRANCH_UID_PREFIX}_"
        f"{digest[:24]}"
    )


# ============================================================
# Route discovery
# ============================================================

def _route_index_from_path(
    path: Path,
) -> int:
    """
    Parse:

        route_0000.json -> 0
        route_0012.json -> 12

    Falls back to -1 if the name is non-standard.
    """

    stem = path.stem

    if not stem.startswith(
        "route_"
    ):
        return -1

    try:
        return int(
            stem[len("route_"):]
        )

    except Exception:
        return -1


def discover_ligand_directories(
    input_root: str | Path,
):
    """
    Discover immediate ligand result directories.

    Expected input structure
    ------------------------

        processed/retrosynthesis/
        ├── 10gs/
        │   ├── metadata.json
        │   ├── route_0000.json
        │   └── ...
        ├── 1abc/
        │   └── ...
        └── ...

    Only immediate child directories are inspected.

    This prevents branch-library output directories or other nested folders
    from being accidentally scanned as PDBBind ligands.

    Returns
    -------
    all_subdirs
    with_routes
        list[(ligand_dir, route_files)]
    without_routes
    """

    input_root = (
        Path(input_root)
        .expanduser()
        .resolve()
    )

    if not input_root.exists():
        raise FileNotFoundError(
            input_root
        )

    if not input_root.is_dir():
        raise NotADirectoryError(
            input_root
        )

    all_subdirs = sorted(
        path
        for path in input_root.iterdir()
        if path.is_dir()
    )

    with_routes = []
    without_routes = []

    for ligand_dir in (
        all_subdirs
    ):

        route_files = sorted(
            ligand_dir.glob(
                "route_*.json"
            ),
            key=lambda path: (
                _route_index_from_path(
                    path
                ),
                str(path),
            ),
        )

        if route_files:

            with_routes.append(
                (
                    ligand_dir,
                    route_files,
                )
            )

        else:

            without_routes.append(
                ligand_dir
            )

    return (
        all_subdirs,
        with_routes,
        without_routes,
    )


# ============================================================
# SQLite schema
# ============================================================

def initialize_database(
    db_path: str | Path,
) -> sqlite3.Connection:
    """
    Initialize the branch-library audit/index database.

    The SQLite database is the authoritative metadata index.
    Saved branch JSON files contain the actual standalone SynthesisRoute
    objects.
    """

    db_path = Path(
        db_path
    )

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(
        str(db_path)
    )

    conn.execute(
        "PRAGMA journal_mode=WAL"
    )

    conn.execute(
        "PRAGMA synchronous=NORMAL"
    )

    conn.execute(
        "PRAGMA temp_store=FILE"
    )

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS occurrences (
            occurrence_id INTEGER PRIMARY KEY AUTOINCREMENT,

            ligand_id TEXT NOT NULL,

            source_route TEXT NOT NULL,
            source_route_index INTEGER NOT NULL,
            source_root_node TEXT NOT NULL,
            source_root_smiles TEXT NOT NULL,

            canonical_root_smiles TEXT NOT NULL,
            branch_signature TEXT NOT NULL,

            n_nodes INTEGER NOT NULL,
            n_mol_nodes INTEGER NOT NULL,
            n_rxn_nodes INTEGER NOT NULL,

            graph_depth INTEGER NOT NULL,
            reaction_steps INTEGER NOT NULL,

            is_leaf_only INTEGER NOT NULL,
            is_original_full_route INTEGER NOT NULL
        );


        CREATE TABLE IF NOT EXISTS unique_branches (
            canonical_root_smiles TEXT NOT NULL,
            branch_signature TEXT NOT NULL,
            branch_uid TEXT NOT NULL UNIQUE,

            n_occurrences INTEGER NOT NULL,

            representative_ligand_id TEXT NOT NULL,
            representative_source_route TEXT NOT NULL,
            representative_source_root_node TEXT NOT NULL,

            n_nodes INTEGER NOT NULL,
            n_mol_nodes INTEGER NOT NULL,
            n_rxn_nodes INTEGER NOT NULL,

            graph_depth INTEGER NOT NULL,
            reaction_steps INTEGER NOT NULL,
            is_leaf_only INTEGER NOT NULL,

            PRIMARY KEY (
                canonical_root_smiles,
                branch_signature
            )
        );


        CREATE TABLE IF NOT EXISTS source_stats (
            canonical_root_smiles TEXT NOT NULL,
            branch_signature TEXT NOT NULL,

            n_source_routes INTEGER NOT NULL,
            n_source_ligands INTEGER NOT NULL,

            source_ligands TEXT NOT NULL,

            PRIMARY KEY (
                canonical_root_smiles,
                branch_signature
            )
        );


        CREATE TABLE IF NOT EXISTS selected_branches (
            selected_branch_id INTEGER PRIMARY KEY,

            branch_uid TEXT NOT NULL UNIQUE,

            canonical_root_smiles TEXT NOT NULL,
            branch_signature TEXT NOT NULL,

            rank_within_root INTEGER NOT NULL,
            selection_type TEXT NOT NULL,

            n_occurrences INTEGER NOT NULL,
            n_source_routes INTEGER NOT NULL,
            n_source_ligands INTEGER NOT NULL,

            source_ligands TEXT NOT NULL,

            representative_ligand_id TEXT NOT NULL,
            representative_source_route TEXT NOT NULL,
            representative_source_root_node TEXT NOT NULL,

            n_nodes INTEGER NOT NULL,
            n_mol_nodes INTEGER NOT NULL,
            n_rxn_nodes INTEGER NOT NULL,

            graph_depth INTEGER NOT NULL,
            reaction_steps INTEGER NOT NULL,

            is_leaf_only INTEGER NOT NULL,

            branch_file TEXT,

            save_status TEXT NOT NULL,
            save_error TEXT
        );


        CREATE TABLE IF NOT EXISTS errors (
            error_id INTEGER PRIMARY KEY AUTOINCREMENT,

            stage TEXT NOT NULL,

            ligand_id TEXT,
            source_route TEXT,
            source_root_node TEXT,

            error_type TEXT NOT NULL,
            error TEXT NOT NULL
        );


        CREATE INDEX IF NOT EXISTS idx_occ_root_sig
            ON occurrences (
                canonical_root_smiles,
                branch_signature
            );

        CREATE INDEX IF NOT EXISTS idx_occ_route
            ON occurrences (
                source_route
            );

        CREATE INDEX IF NOT EXISTS idx_occ_ligand
            ON occurrences (
                ligand_id
            );

        CREATE INDEX IF NOT EXISTS idx_unique_root
            ON unique_branches (
                canonical_root_smiles
            );

        CREATE INDEX IF NOT EXISTS idx_unique_uid
            ON unique_branches (
                branch_uid
            );

        CREATE INDEX IF NOT EXISTS idx_selected_root
            ON selected_branches (
                canonical_root_smiles
            );

        CREATE INDEX IF NOT EXISTS idx_selected_uid
            ON selected_branches (
                branch_uid
            );
        """
    )

    conn.commit()

    return conn


def _clear_database(
    conn: sqlite3.Connection,
) -> None:

    for table in (
        "occurrences",
        "unique_branches",
        "source_stats",
        "selected_branches",
        "errors",
    ):

        conn.execute(
            f"DELETE FROM {table}"
        )

    conn.commit()


# ============================================================
# Error recording
# ============================================================

def record_error(
    conn: sqlite3.Connection,
    *,
    stage: str,
    ligand_id: str | None,
    source_route: str | None,
    source_root_node: str | None,
    error_type: str,
    error: str,
) -> None:

    conn.execute(
        """
        INSERT INTO errors (
            stage,
            ligand_id,
            source_route,
            source_root_node,
            error_type,
            error
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            stage,
            ligand_id,
            source_route,
            source_root_node,
            error_type,
            error,
        ),
    )


# ============================================================
# Pass 1 worker
# ============================================================

def _pass1_route_worker(
    task,
):
    """
    Scan ONE route file.

    Workers never write SQLite.

    Each worker:
        1. loads one SynthesisRoute;
        2. enumerates eligible MolNode-rooted subtrees;
        3. computes lightweight branch metadata;
        4. returns dictionaries to the parent process.
    """

    (
        input_root_str,
        ligand_id,
        route_index,
        route_path_str,
        include_leaf_only,
        max_root_heavy_atoms,
        max_branch_depth,
    ) = task

    input_root = Path(
        input_root_str
    )

    route_path = Path(
        route_path_str
    )

    try:

        source_route_rel = str(
            route_path.relative_to(
                input_root
            )
        )

    except Exception:

        source_route_rel = str(
            route_path
        )

    output = {
        "source_route":
            source_route_rel,

        "records":
            [],

        "errors":
            [],

        "filter_counts": {
            "root_heavy_atoms": 0,
            "branch_depth": 0,
            "leaf_only": 0,
        },
    }

    try:

        route = (
            SynthesisRoute.load(
                route_path
            )
        )

        route.validate_topology(
            validate_atom_map=True
        )

    except Exception as exc:

        output[
            "errors"
        ].append(
            {
                "stage":
                    "load_source_route",

                "ligand_id":
                    ligand_id,

                "source_route":
                    source_route_rel,

                "source_root_node":
                    None,

                "error_type":
                    type(exc).__name__,

                "error":
                    str(exc),
            }
        )

        return output

    mol_nodes = [
        node
        for node in route.nodes
        if node.is_mol
    ]

    for source_node in (
        mol_nodes
    ):

        source_node_id = (
            source_node.get_id()
        )

        try:

            # ------------------------------------------------
            # Filter 1: branch-root molecular size
            # ------------------------------------------------
            #
            # This is intentionally checked before subtree traversal/signature
            # construction because it is available directly from the candidate
            # root MolNode and can cheaply reject oversized candidates.

            root_heavy_atoms = sum(
                1
                for atom in source_node.GetAtoms()
                if atom.GetAtomicNum() > 1
            )

            if (
                max_root_heavy_atoms is not None
                and root_heavy_atoms
                > int(max_root_heavy_atoms)
            ):

                output[
                    "filter_counts"
                ][
                    "root_heavy_atoms"
                ] += 1

                continue

            descendant_ids = (
                route.get_descendant_ids(
                    source_node_id,
                    include_self=True,
                )
            )

            is_leaf_only = (
                len(descendant_ids)
                == 1
            )

            if (
                is_leaf_only
                and not include_leaf_only
            ):

                output[
                    "filter_counts"
                ][
                    "leaf_only"
                ] += 1

                continue

            # ------------------------------------------------
            # Filter 2: synthesis depth
            # ------------------------------------------------
            #
            # Branch depth is defined as the maximum number of RxnNodes on a
            # root-to-leaf path. Therefore a molecule-only branch has depth 0.

            reaction_steps = int(
                count_reaction_steps_from_node(
                    route,
                    source_node_id,
                )
            )

            if (
                max_branch_depth is not None
                and reaction_steps
                > int(max_branch_depth)
            ):

                output[
                    "filter_counts"
                ][
                    "branch_depth"
                ] += 1

                continue

            canonical_root = (
                canonicalize_smiles(
                    source_node.smi
                )
            )

            signature = (
                branch_tree_signature_from_node(
                    route,
                    source_node_id,
                )
            )

            descendant_nodes = [
                route.get_node_by_id(
                    node_id
                )
                for node_id
                in descendant_ids
            ]

            n_mol_nodes = sum(
                int(
                    node.is_mol
                )
                for node
                in descendant_nodes
            )

            n_rxn_nodes = sum(
                int(
                    node.is_rxn
                )
                for node
                in descendant_nodes
            )

            graph_depth = int(
                route.backpropagation_depth(
                    source_node_id
                )
            )

            is_original_full_route = (
                source_node_id
                == route.get_root_id()
            )

            output[
                "records"
            ].append(
                {
                    "ligand_id":
                        ligand_id,

                    "source_route":
                        source_route_rel,

                    "source_route_index":
                        int(
                            route_index
                        ),

                    "source_root_node":
                        source_node_id,

                    "source_root_smiles":
                        source_node.smi,

                    "canonical_root_smiles":
                        canonical_root,

                    "branch_signature":
                        signature,

                    "n_nodes":
                        len(
                            descendant_nodes
                        ),

                    "n_mol_nodes":
                        int(
                            n_mol_nodes
                        ),

                    "n_rxn_nodes":
                        int(
                            n_rxn_nodes
                        ),

                    "graph_depth":
                        graph_depth,

                    "reaction_steps":
                        reaction_steps,

                    "is_leaf_only":
                        bool(
                            is_leaf_only
                        ),

                    "is_original_full_route":
                        bool(
                            is_original_full_route
                        ),
                }
            )

        except Exception as exc:

            output[
                "errors"
            ].append(
                {
                    "stage":
                        "scan_branch",

                    "ligand_id":
                        ligand_id,

                    "source_route":
                        source_route_rel,

                    "source_root_node":
                        source_node_id,

                    "error_type":
                        type(exc).__name__,

                    "error":
                        str(exc),
                }
            )

    return output


def _iter_pass1_tasks(
    *,
    input_root: Path,
    ligand_entries,
    include_leaf_only: bool,
    max_root_heavy_atoms: int | None,
    max_branch_depth: int | None,
):
    """
    Lazily generate Pass-1 tasks.
    """

    input_root_str = str(
        input_root
    )

    for (
        ligand_dir,
        route_files,
    ) in ligand_entries:

        ligand_id = (
            ligand_dir.name
        )

        for route_path in (
            route_files
        ):

            yield (
                input_root_str,
                ligand_id,
                _route_index_from_path(
                    route_path
                ),
                str(
                    route_path
                ),
                bool(
                    include_leaf_only
                ),
                (
                    None
                    if max_root_heavy_atoms is None
                    else int(
                        max_root_heavy_atoms
                    )
                ),
                (
                    None
                    if max_branch_depth is None
                    else int(
                        max_branch_depth
                    )
                ),
            )


# ============================================================
# Pass 1 SQLite insertion
# ============================================================

def _insert_occurrence_records(
    conn: sqlite3.Connection,
    records: List[
        Dict[str, Any]
    ],
) -> None:

    if not records:
        return

    rows = [
        (
            item[
                "ligand_id"
            ],

            item[
                "source_route"
            ],

            int(
                item[
                    "source_route_index"
                ]
            ),

            item[
                "source_root_node"
            ],

            item[
                "source_root_smiles"
            ],

            item[
                "canonical_root_smiles"
            ],

            item[
                "branch_signature"
            ],

            int(
                item[
                    "n_nodes"
                ]
            ),

            int(
                item[
                    "n_mol_nodes"
                ]
            ),

            int(
                item[
                    "n_rxn_nodes"
                ]
            ),

            int(
                item[
                    "graph_depth"
                ]
            ),

            int(
                item[
                    "reaction_steps"
                ]
            ),

            int(
                bool(
                    item[
                        "is_leaf_only"
                    ]
                )
            ),

            int(
                bool(
                    item[
                        "is_original_full_route"
                    ]
                )
            ),
        )

        for item in records
    ]

    conn.executemany(
        """
        INSERT INTO occurrences (
            ligand_id,
            source_route,
            source_route_index,
            source_root_node,
            source_root_smiles,

            canonical_root_smiles,
            branch_signature,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,

            is_leaf_only,
            is_original_full_route
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def extraction_pass(
    conn: sqlite3.Connection,
    *,
    input_root: Path,
    ligand_entries,
    include_leaf_only: bool,
    max_root_heavy_atoms: int | None = (
        DEFAULT_MAX_ROOT_HEAVY_ATOMS
    ),
    max_branch_depth: int | None = (
        DEFAULT_MAX_BRANCH_DEPTH
    ),
    commit_every: int = 5000,
    n_jobs: int = 1,
    parallel_chunksize: int = 1,
    maxtasksperchild: int | None = 50,
    mp_start_method: str = "fork",
):
    """
    Pass 1: scan every route and record every eligible branch occurrence.

    Parallel design
    ---------------
    Worker processes:
        RDKit
        route loading
        branch signature computation

    Parent process only:
        SQLite writes

    This avoids concurrent SQLite writers.
    """

    tasks = (
        _iter_pass1_tasks(
            input_root=(
                input_root
            ),
            ligand_entries=(
                ligand_entries
            ),
            include_leaf_only=(
                include_leaf_only
            ),
            max_root_heavy_atoms=(
                max_root_heavy_atoms
            ),
            max_branch_depth=(
                max_branch_depth
            ),
        )
    )

    total_routes = sum(
        len(
            route_files
        )
        for _, route_files
        in ligand_entries
    )

    pool = None

    if (
        tqdm is not None
    ):

        progress = tqdm(
            total=total_routes,
            desc="Pass 1: branch scan",
            unit="route",
            dynamic_ncols=True,
        )

    else:

        progress = None

    n_routes = 0
    n_occurrences = 0
    n_errors = 0

    n_filtered_root_heavy_atoms = 0
    n_filtered_branch_depth = 0
    n_filtered_leaf_only = 0

    pending_writes = 0

    try:

        if int(
            n_jobs
        ) <= 1:

            results = map(
                _pass1_route_worker,
                tasks,
            )

        else:

            context = (
                mp.get_context(
                    mp_start_method
                )
            )

            pool = context.Pool(
                processes=int(
                    n_jobs
                ),

                maxtasksperchild=(
                    None
                    if maxtasksperchild
                    is None
                    else int(
                        maxtasksperchild
                    )
                ),
            )

            results = (
                pool.imap_unordered(
                    _pass1_route_worker,
                    tasks,
                    chunksize=int(
                        parallel_chunksize
                    ),
                )
            )

        for result in results:

            records = (
                result[
                    "records"
                ]
            )

            errors = (
                result[
                    "errors"
                ]
            )

            filter_counts = (
                result.get(
                    "filter_counts",
                    {},
                )
            )

            n_filtered_root_heavy_atoms += int(
                filter_counts.get(
                    "root_heavy_atoms",
                    0,
                )
            )

            n_filtered_branch_depth += int(
                filter_counts.get(
                    "branch_depth",
                    0,
                )
            )

            n_filtered_leaf_only += int(
                filter_counts.get(
                    "leaf_only",
                    0,
                )
            )

            _insert_occurrence_records(
                conn,
                records,
            )

            for error in errors:

                record_error(
                    conn,
                    stage=error[
                        "stage"
                    ],
                    ligand_id=error[
                        "ligand_id"
                    ],
                    source_route=error[
                        "source_route"
                    ],
                    source_root_node=error[
                        "source_root_node"
                    ],
                    error_type=error[
                        "error_type"
                    ],
                    error=error[
                        "error"
                    ],
                )

            n_routes += 1

            n_occurrences += len(
                records
            )

            n_errors += len(
                errors
            )

            pending_writes += (
                len(records)
                + len(errors)
            )

            if (
                pending_writes
                >= commit_every
            ):

                conn.commit()

                pending_writes = 0

            if progress is not None:

                progress.update(
                    1
                )

                progress.set_postfix(
                    occurrences=(
                        n_occurrences
                    ),
                    filtered=(
                        n_filtered_root_heavy_atoms
                        + n_filtered_branch_depth
                        + n_filtered_leaf_only
                    ),
                    errors=(
                        n_errors
                    ),
                    jobs=int(
                        n_jobs
                    ),
                )

        conn.commit()

        if pool is not None:

            pool.close()
            pool.join()

            pool = None

    except Exception:

        if pool is not None:

            pool.terminate()
            pool.join()

        raise

    finally:

        if progress is not None:
            progress.close()

    return {
        "n_source_routes":
            int(
                n_routes
            ),

        "n_branch_occurrences":
            int(
                n_occurrences
            ),

        "n_scan_errors":
            int(
                n_errors
            ),

        "n_filtered_root_heavy_atoms":
            int(
                n_filtered_root_heavy_atoms
            ),

        "n_filtered_branch_depth":
            int(
                n_filtered_branch_depth
            ),

        "n_filtered_leaf_only":
            int(
                n_filtered_leaf_only
            ),
    }


# ============================================================
# Aggregate exact unique branches
# ============================================================

def aggregate_unique_branches(
    conn: sqlite3.Connection,
) -> None:
    """
    Convert occurrence-level records into exact unique branch-tree records.

    Unique key
    ----------
        canonical_root_smiles
        +
        branch_signature

    Representative selection
    ------------------------
    Deterministic lexicographically earliest occurrence:

        ligand_id
        source_route_index
        source_route
        source_root_node

    This deliberately avoids depending on multiprocessing completion order.
    """

    conn.execute(
        "DELETE FROM unique_branches"
    )

    conn.execute(
        "DELETE FROM source_stats"
    )

    # --------------------------------------------------------
    # Deterministic representative + occurrence count
    #
    # SQLite window functions are supported by modern SQLite versions.
    # --------------------------------------------------------

    cursor = conn.execute(
        """
        SELECT
            canonical_root_smiles,
            branch_signature,

            ligand_id,
            source_route,
            source_root_node,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,
            is_leaf_only,

            n_occurrences

        FROM (
            SELECT
                o.*,

                COUNT(*) OVER (
                    PARTITION BY
                        canonical_root_smiles,
                        branch_signature
                ) AS n_occurrences,

                ROW_NUMBER() OVER (
                    PARTITION BY
                        canonical_root_smiles,
                        branch_signature

                    ORDER BY
                        ligand_id ASC,
                        source_route_index ASC,
                        source_route ASC,
                        source_root_node ASC
                ) AS representative_rank

            FROM occurrences AS o
        )

        WHERE
            representative_rank = 1

        ORDER BY
            canonical_root_smiles ASC,
            branch_signature ASC
        """
    )

    rows = []

    for row in cursor:

        (
            canonical_root,
            signature,

            representative_ligand,
            representative_route,
            representative_root_node,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,
            is_leaf_only,

            n_occurrences,
        ) = row

        branch_uid = (
            make_branch_uid(
                canonical_root,
                signature,
            )
        )

        rows.append(
            (
                canonical_root,
                signature,
                branch_uid,

                int(
                    n_occurrences
                ),

                representative_ligand,
                representative_route,
                representative_root_node,

                int(
                    n_nodes
                ),

                int(
                    n_mol_nodes
                ),

                int(
                    n_rxn_nodes
                ),

                int(
                    graph_depth
                ),

                int(
                    reaction_steps
                ),

                int(
                    is_leaf_only
                ),
            )
        )

    conn.executemany(
        """
        INSERT INTO unique_branches (
            canonical_root_smiles,
            branch_signature,
            branch_uid,

            n_occurrences,

            representative_ligand_id,
            representative_source_route,
            representative_source_root_node,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,
            is_leaf_only
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )

    # --------------------------------------------------------
    # Source statistics
    # --------------------------------------------------------

    cursor = conn.execute(
        """
        SELECT
            canonical_root_smiles,
            branch_signature,
            ligand_id,
            source_route

        FROM occurrences

        ORDER BY
            canonical_root_smiles ASC,
            branch_signature ASC,
            ligand_id ASC,
            source_route ASC
        """
    )

    grouped = defaultdict(
        lambda: {
            "ligands": set(),
            "routes": set(),
        }
    )

    for (
        canonical_root,
        signature,
        ligand_id,
        source_route,
    ) in cursor:

        key = (
            canonical_root,
            signature,
        )

        grouped[
            key
        ][
            "ligands"
        ].add(
            ligand_id
        )

        grouped[
            key
        ][
            "routes"
        ].add(
            source_route
        )

    source_rows = []

    for (
        canonical_root,
        signature,
    ), stats in sorted(
        grouped.items()
    ):

        source_ligands = sorted(
            stats[
                "ligands"
            ]
        )

        source_rows.append(
            (
                canonical_root,
                signature,

                len(
                    stats[
                        "routes"
                    ]
                ),

                len(
                    source_ligands
                ),

                json.dumps(
                    source_ligands,
                    ensure_ascii=False,
                ),
            )
        )

    conn.executemany(
        """
        INSERT INTO source_stats (
            canonical_root_smiles,
            branch_signature,

            n_source_routes,
            n_source_ligands,
            source_ligands
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        source_rows,
    )

    conn.commit()


# ============================================================
# Branch selection
# ============================================================

def deterministic_root_seed(
    canonical_root: str,
    random_seed: int,
) -> int:
    """
    Generate one deterministic RNG seed per canonical branch root.
    """

    text = (
        f"{int(random_seed)}|"
        f"{canonical_root}"
    )

    digest = hashlib.sha256(
        text.encode(
            "utf-8"
        )
    ).digest()

    return int.from_bytes(
        digest[:8],
        byteorder="big",
        signed=False,
    )


def candidate_sort_key(
    item: Dict[
        str,
        Any,
    ],
):
    """
    Frequency-oriented deterministic ranking.

    Primary criterion:
        occurrence frequency

    Tie breakers:
        source ligand count
        source route count
        reaction depth
        branch size
        signature
    """

    return (
        -int(
            item[
                "n_occurrences"
            ]
        ),

        -int(
            item[
                "n_source_ligands"
            ]
        ),

        -int(
            item[
                "n_source_routes"
            ]
        ),

        -int(
            item[
                "reaction_steps"
            ]
        ),

        -int(
            item[
                "n_nodes"
            ]
        ),

        item[
            "branch_signature"
        ],
    )


def weighted_sample_without_replacement(
    candidates: List[
        Dict[str, Any]
    ],
    *,
    k: int,
    random_seed: int,
    weight_power: float,
):
    """
    Deterministic weighted sampling without replacement.

    Weight:

        max(1, n_occurrences) ** weight_power
    """

    if k <= 0:
        return []

    pool = list(
        candidates
    )

    rng = random.Random(
        int(
            random_seed
        )
    )

    selected = []

    for _ in range(
        min(
            int(k),
            len(pool),
        )
    ):

        weights = [
            max(
                1.0,
                float(
                    item[
                        "n_occurrences"
                    ]
                ),
            )
            ** float(
                weight_power
            )

            for item
            in pool
        ]

        total_weight = sum(
            weights
        )

        threshold = (
            rng.random()
            * total_weight
        )

        cumulative = 0.0
        selected_index = (
            len(pool)
            - 1
        )

        for (
            index,
            weight,
        ) in enumerate(
            weights
        ):

            cumulative += (
                weight
            )

            if (
                cumulative
                >= threshold
            ):

                selected_index = (
                    index
                )

                break

        selected.append(
            pool.pop(
                selected_index
            )
        )

    return selected


def _fetch_unique_candidates(
    conn: sqlite3.Connection,
):
    """
    Yield unique branch candidates in deterministic root-grouped order.
    """

    cursor = conn.execute(
        """
        SELECT
            u.canonical_root_smiles,
            u.branch_signature,
            u.branch_uid,

            u.n_occurrences,

            s.n_source_routes,
            s.n_source_ligands,
            s.source_ligands,

            u.representative_ligand_id,
            u.representative_source_route,
            u.representative_source_root_node,

            u.n_nodes,
            u.n_mol_nodes,
            u.n_rxn_nodes,

            u.graph_depth,
            u.reaction_steps,
            u.is_leaf_only

        FROM unique_branches AS u

        JOIN source_stats AS s
          ON
            s.canonical_root_smiles
                = u.canonical_root_smiles
          AND
            s.branch_signature
                = u.branch_signature

        ORDER BY
            u.canonical_root_smiles ASC,
            u.n_occurrences DESC,
            s.n_source_ligands DESC,
            s.n_source_routes DESC,
            u.reaction_steps DESC,
            u.n_nodes DESC,
            u.branch_signature ASC
        """
    )

    for row in cursor:

        yield {
            "canonical_root_smiles":
                row[0],

            "branch_signature":
                row[1],

            "branch_uid":
                row[2],

            "n_occurrences":
                int(
                    row[3]
                ),

            "n_source_routes":
                int(
                    row[4]
                ),

            "n_source_ligands":
                int(
                    row[5]
                ),

            "source_ligands":
                row[6],

            "representative_ligand_id":
                row[7],

            "representative_source_route":
                row[8],

            "representative_source_root_node":
                row[9],

            "n_nodes":
                int(
                    row[10]
                ),

            "n_mol_nodes":
                int(
                    row[11]
                ),

            "n_rxn_nodes":
                int(
                    row[12]
                ),

            "graph_depth":
                int(
                    row[13]
                ),

            "reaction_steps":
                int(
                    row[14]
                ),

            "is_leaf_only":
                bool(
                    row[15]
                ),
        }


def _insert_selected_branch(
    conn: sqlite3.Connection,
    *,
    selected_branch_id: int,
    rank_within_root: int,
    selection_type: str,
    item: Dict[
        str,
        Any,
    ],
) -> None:

    conn.execute(
        """
        INSERT INTO selected_branches (
            selected_branch_id,
            branch_uid,

            canonical_root_smiles,
            branch_signature,

            rank_within_root,
            selection_type,

            n_occurrences,
            n_source_routes,
            n_source_ligands,

            source_ligands,

            representative_ligand_id,
            representative_source_route,
            representative_source_root_node,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,
            is_leaf_only,

            branch_file,
            save_status,
            save_error
        )
        VALUES (
            ?, ?,
            ?, ?,
            ?, ?,
            ?, ?, ?,
            ?,
            ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?,
            NULL,
            'pending',
            NULL
        )
        """,
        (
            int(
                selected_branch_id
            ),

            item[
                "branch_uid"
            ],

            item[
                "canonical_root_smiles"
            ],

            item[
                "branch_signature"
            ],

            int(
                rank_within_root
            ),

            selection_type,

            int(
                item[
                    "n_occurrences"
                ]
            ),

            int(
                item[
                    "n_source_routes"
                ]
            ),

            int(
                item[
                    "n_source_ligands"
                ]
            ),

            item[
                "source_ligands"
            ],

            item[
                "representative_ligand_id"
            ],

            item[
                "representative_source_route"
            ],

            item[
                "representative_source_root_node"
            ],

            int(
                item[
                    "n_nodes"
                ]
            ),

            int(
                item[
                    "n_mol_nodes"
                ]
            ),

            int(
                item[
                    "n_rxn_nodes"
                ]
            ),

            int(
                item[
                    "graph_depth"
                ]
            ),

            int(
                item[
                    "reaction_steps"
                ]
            ),

            int(
                bool(
                    item[
                        "is_leaf_only"
                    ]
                )
            ),
        ),
    )


def build_global_selection(
    conn: sqlite3.Connection,
    *,
    max_branches_per_root: int = (
        DEFAULT_MAX_BRANCHES_PER_ROOT
    ),
    frequency_top_k: int = (
        DEFAULT_FREQUENCY_TOP_K
    ),
    random_seed: int = (
        DEFAULT_RANDOM_SEED
    ),
    random_weight_power: float = (
        DEFAULT_RANDOM_WEIGHT_POWER
    ),
):
    """
    Globally select branches for each canonical root.

    Rule
    ----
    If unique branches <= max_branches_per_root:

        keep all

    Otherwise:

        1. retain frequency-ranked Top-K;
        2. fill remaining slots with deterministic weighted-random samples.

    Sampling weight:

        n_occurrences ** random_weight_power

    The default weight_power=0.5 corresponds to sqrt-frequency.
    """

    if max_branches_per_root <= 0:
        raise ValueError(
            "max_branches_per_root "
            "must be > 0."
        )

    if frequency_top_k < 0:
        raise ValueError(
            "frequency_top_k "
            "must be >= 0."
        )

    if (
        frequency_top_k
        > max_branches_per_root
    ):
        raise ValueError(
            "frequency_top_k cannot exceed "
            "max_branches_per_root."
        )

    if random_weight_power < 0:
        raise ValueError(
            "random_weight_power "
            "must be >= 0."
        )

    conn.execute(
        "DELETE FROM selected_branches"
    )

    grouped = defaultdict(
        list
    )

    for item in (
        _fetch_unique_candidates(
            conn
        )
    ):

        grouped[
            item[
                "canonical_root_smiles"
            ]
        ].append(
            item
        )

    selected_branch_id = 0

    root_statistics = []

    n_frequency_top = 0
    n_weighted_random = 0
    n_all_unique = 0

    for canonical_root in sorted(
        grouped
    ):

        candidates = sorted(
            grouped[
                canonical_root
            ],
            key=candidate_sort_key,
        )

        n_unique = len(
            candidates
        )

        # ----------------------------------------------------
        # No cap required
        # ----------------------------------------------------

        if (
            n_unique
            <= max_branches_per_root
        ):

            chosen = [
                (
                    item,
                    "all_unique",
                )
                for item
                in candidates
            ]

        # ----------------------------------------------------
        # Frequency Top-K + weighted-random fill
        # ----------------------------------------------------

        else:

            n_top = min(
                int(
                    frequency_top_k
                ),
                int(
                    max_branches_per_root
                ),
                n_unique,
            )

            top_items = (
                candidates[
                    :n_top
                ]
            )

            remaining = (
                candidates[
                    n_top:
                ]
            )

            n_random_slots = (
                int(
                    max_branches_per_root
                )
                - n_top
            )

            random_items = (
                weighted_sample_without_replacement(
                    remaining,
                    k=(
                        n_random_slots
                    ),
                    random_seed=(
                        deterministic_root_seed(
                            canonical_root,
                            random_seed,
                        )
                    ),
                    weight_power=(
                        random_weight_power
                    ),
                )
            )

            chosen = (
                [
                    (
                        item,
                        "frequency_top",
                    )
                    for item
                    in top_items
                ]
                +
                [
                    (
                        item,
                        "weighted_random",
                    )
                    for item
                    in random_items
                ]
            )

        for (
            rank,
            (
                item,
                selection_type,
            ),
        ) in enumerate(
            chosen,
            start=1,
        ):

            _insert_selected_branch(
                conn,
                selected_branch_id=(
                    selected_branch_id
                ),
                rank_within_root=(
                    rank
                ),
                selection_type=(
                    selection_type
                ),
                item=item,
            )

            selected_branch_id += 1

            if (
                selection_type
                == "frequency_top"
            ):
                n_frequency_top += 1

            elif (
                selection_type
                == "weighted_random"
            ):
                n_weighted_random += 1

            else:
                n_all_unique += 1

        root_statistics.append(
            {
                "canonical_root_smiles":
                    canonical_root,

                "n_branch_occurrences":
                    sum(
                        int(
                            item[
                                "n_occurrences"
                            ]
                        )
                        for item
                        in candidates
                    ),

                "n_unique_branch_trees_before_cap":
                    n_unique,

                "n_selected_branch_trees":
                    len(
                        chosen
                    ),

                "n_dropped_branch_trees":
                    max(
                        0,
                        n_unique
                        - len(
                            chosen
                        ),
                    ),
            }
        )

    conn.commit()

    return {
        "n_unique_roots":
            len(
                grouped
            ),

        "n_selected_branches":
            int(
                selected_branch_id
            ),

        "n_frequency_top_selected":
            int(
                n_frequency_top
            ),

        "n_weighted_random_selected":
            int(
                n_weighted_random
            ),

        "n_all_unique_selected":
            int(
                n_all_unique
            ),

        "root_statistics":
            root_statistics,
    }


# ============================================================
# Pass 2: materialize selected standalone branches
# ============================================================

def _iter_selected_source_route_groups(
    conn: sqlite3.Connection,
):
    """
    Group selected branches by representative source route.

    This allows one source route JSON to be loaded once and used to extract
    all selected branches represented by that route.
    """

    cursor = conn.execute(
        """
        SELECT
            selected_branch_id,
            branch_uid,

            canonical_root_smiles,
            branch_signature,

            representative_ligand_id,
            representative_source_route,
            representative_source_root_node

        FROM selected_branches

        ORDER BY
            representative_source_route ASC,
            selected_branch_id ASC
        """
    )

    current_route = None
    rows = []

    for row in cursor:

        source_route = (
            row[5]
        )

        if current_route is None:

            current_route = (
                source_route
            )

        if (
            source_route
            != current_route
        ):

            yield (
                current_route,
                rows,
            )

            current_route = (
                source_route
            )

            rows = []

        rows.append(
            row
        )

    if rows:

        yield (
            current_route,
            rows,
        )


def _pass2_source_route_worker(
    task,
):
    """
    Materialize all selected branches whose representative occurrence
    comes from ONE source route.
    """

    (
        input_root_str,
        branches_dir_str,
        source_route_rel,
        rows,
    ) = task

    input_root = Path(
        input_root_str
    )

    branches_dir = Path(
        branches_dir_str
    )

    source_route_path = (
        input_root
        / source_route_rel
    )

    outputs = []

    try:

        source_route = (
            SynthesisRoute.load(
                source_route_path
            )
        )

        source_route.validate_topology(
            validate_atom_map=True
        )

    except Exception as exc:

        for row in rows:

            (
                selected_branch_id,
                branch_uid,
                _,
                _,
                ligand_id,
                _,
                source_root_node,
            ) = row

            outputs.append(
                {
                    "selected_branch_id":
                        int(
                            selected_branch_id
                        ),

                    "branch_uid":
                        branch_uid,

                    "status":
                        "error",

                    "branch_file":
                        None,

                    "ligand_id":
                        ligand_id,

                    "source_route":
                        source_route_rel,

                    "source_root_node":
                        source_root_node,

                    "error_type":
                        type(
                            exc
                        ).__name__,

                    "error":
                        str(
                            exc
                        ),
                }
            )

        return outputs

    for row in rows:

        (
            selected_branch_id,
            branch_uid,

            expected_root,
            expected_signature,

            ligand_id,
            _,
            source_root_node,
        ) = row

        try:

            branch = (
                extract_branch(
                    source_route,
                    source_root_node,
                )
            )

            validate_branch(
                branch
            )

            observed_root = (
                branch_root_smiles(
                    branch
                )
            )

            observed_signature = (
                branch_tree_signature(
                    branch
                )
            )

            if (
                observed_root
                != expected_root
            ):

                raise ValueError(
                    "Re-extracted branch root "
                    "does not match Pass-1 root.\n"
                    f"Expected: {expected_root}\n"
                    f"Observed: {observed_root}"
                )

            if (
                observed_signature
                != expected_signature
            ):

                raise ValueError(
                    "Re-extracted branch signature "
                    "does not match Pass-1 signature.\n"
                    f"Expected: {expected_signature}\n"
                    f"Observed: {observed_signature}"
                )

            observed_uid = (
                make_branch_uid(
                    observed_root,
                    observed_signature,
                )
            )

            if (
                observed_uid
                != branch_uid
            ):

                raise ValueError(
                    "Branch UID mismatch.\n"
                    f"Expected: {branch_uid}\n"
                    f"Observed: {observed_uid}"
                )

            branch_filename = (
                f"{branch_uid}.json"
            )

            branch_path = (
                branches_dir
                / branch_filename
            )

            branch.save(
                branch_path
            )

            outputs.append(
                {
                    "selected_branch_id":
                        int(
                            selected_branch_id
                        ),

                    "branch_uid":
                        branch_uid,

                    "status":
                        "saved",

                    "branch_file":
                        str(
                            Path(
                                "branches"
                            )
                            / branch_filename
                        ),

                    "ligand_id":
                        ligand_id,

                    "source_route":
                        source_route_rel,

                    "source_root_node":
                        source_root_node,

                    "error_type":
                        None,

                    "error":
                        None,
                }
            )

        except Exception as exc:

            outputs.append(
                {
                    "selected_branch_id":
                        int(
                            selected_branch_id
                        ),

                    "branch_uid":
                        branch_uid,

                    "status":
                        "error",

                    "branch_file":
                        None,

                    "ligand_id":
                        ligand_id,

                    "source_route":
                        source_route_rel,

                    "source_root_node":
                        source_root_node,

                    "error_type":
                        type(
                            exc
                        ).__name__,

                    "error":
                        str(
                            exc
                        ),
                }
            )

    return outputs


def _iter_pass2_tasks(
    conn: sqlite3.Connection,
    *,
    input_root: Path,
    branches_dir: Path,
):

    for (
        source_route_rel,
        rows,
    ) in (
        _iter_selected_source_route_groups(
            conn
        )
    ):

        yield (
            str(
                input_root
            ),

            str(
                branches_dir
            ),

            source_route_rel,

            rows,
        )


def save_selected_branch_library(
    conn: sqlite3.Connection,
    *,
    input_root: Path,
    branches_dir: Path,
    n_jobs: int = 1,
    parallel_chunksize: int = 1,
    maxtasksperchild: int | None = 50,
    mp_start_method: str = "fork",
):
    """
    Pass 2: re-extract selected representatives and save standalone
    SynthesisRoute JSON files.
    """

    tasks = (
        _iter_pass2_tasks(
            conn,
            input_root=(
                input_root
            ),
            branches_dir=(
                branches_dir
            ),
        )
    )

    n_selected = (
        conn.execute(
            """
            SELECT COUNT(*)
            FROM selected_branches
            """
        )
        .fetchone()[0]
    )

    if tqdm is not None:

        progress = tqdm(
            total=n_selected,
            desc="Pass 2: save branches",
            unit="branch",
            dynamic_ncols=True,
        )

    else:

        progress = None

    pool = None

    n_saved = 0
    n_errors = 0
    pending_writes = 0

    try:

        if int(
            n_jobs
        ) <= 1:

            results = map(
                _pass2_source_route_worker,
                tasks,
            )

        else:

            context = (
                mp.get_context(
                    mp_start_method
                )
            )

            pool = context.Pool(
                processes=int(
                    n_jobs
                ),

                maxtasksperchild=(
                    None
                    if maxtasksperchild
                    is None
                    else int(
                        maxtasksperchild
                    )
                ),
            )

            results = (
                pool.imap_unordered(
                    _pass2_source_route_worker,
                    tasks,
                    chunksize=int(
                        parallel_chunksize
                    ),
                )
            )

        for output_group in (
            results
        ):

            for result in (
                output_group
            ):

                selected_branch_id = int(
                    result[
                        "selected_branch_id"
                    ]
                )

                if (
                    result[
                        "status"
                    ]
                    == "saved"
                ):

                    conn.execute(
                        """
                        UPDATE selected_branches

                        SET
                            branch_file = ?,
                            save_status = 'saved',
                            save_error = NULL

                        WHERE
                            selected_branch_id = ?
                        """,
                        (
                            result[
                                "branch_file"
                            ],

                            selected_branch_id,
                        ),
                    )

                    n_saved += 1

                else:

                    conn.execute(
                        """
                        UPDATE selected_branches

                        SET
                            branch_file = NULL,
                            save_status = 'error',
                            save_error = ?

                        WHERE
                            selected_branch_id = ?
                        """,
                        (
                            result[
                                "error"
                            ],

                            selected_branch_id,
                        ),
                    )

                    record_error(
                        conn,
                        stage=(
                            "save_selected_branch"
                        ),
                        ligand_id=(
                            result[
                                "ligand_id"
                            ]
                        ),
                        source_route=(
                            result[
                                "source_route"
                            ]
                        ),
                        source_root_node=(
                            result[
                                "source_root_node"
                            ]
                        ),
                        error_type=(
                            result[
                                "error_type"
                            ]
                        ),
                        error=(
                            result[
                                "error"
                            ]
                        ),
                    )

                    n_errors += 1

                pending_writes += 1

            if (
                pending_writes
                >= 1000
            ):

                conn.commit()

                pending_writes = 0

            if progress is not None:

                progress.update(
                    len(
                        output_group
                    )
                )

                progress.set_postfix(
                    saved=(
                        n_saved
                    ),
                    errors=(
                        n_errors
                    ),
                )

        conn.commit()

        if pool is not None:

            pool.close()
            pool.join()

            pool = None

    except Exception:

        if pool is not None:

            pool.terminate()
            pool.join()

        raise

    finally:

        if progress is not None:
            progress.close()

    return {
        "n_saved_branch_jsons":
            int(
                n_saved
            ),

        "n_save_errors":
            int(
                n_errors
            ),
    }


# ============================================================
# CSV export
# ============================================================

def _write_query_to_csv(
    conn: sqlite3.Connection,
    *,
    query: str,
    output_path: Path,
):

    cursor = (
        conn.execute(
            query
        )
    )

    column_names = [
        column[0]
        for column
        in cursor.description
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(
            f
        )

        writer.writerow(
            column_names
        )

        for row in cursor:
            writer.writerow(
                row
            )


def export_selected_branches_csv(
    conn: sqlite3.Connection,
    output_path: Path,
):

    _write_query_to_csv(
        conn,
        output_path=(
            output_path
        ),
        query=
        """
        SELECT
            selected_branch_id,
            branch_uid,

            canonical_root_smiles,
            branch_signature,

            rank_within_root,
            selection_type,

            n_occurrences,
            n_source_routes,
            n_source_ligands,
            source_ligands,

            representative_ligand_id,
            representative_source_route,
            representative_source_root_node,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,
            is_leaf_only,

            branch_file,
            save_status,
            save_error

        FROM selected_branches

        ORDER BY
            selected_branch_id ASC
        """,
    )


def export_unique_branches_csv(
    conn: sqlite3.Connection,
    output_path: Path,
):

    _write_query_to_csv(
        conn,
        output_path=(
            output_path
        ),
        query=
        """
        SELECT
            u.branch_uid,

            u.canonical_root_smiles,
            u.branch_signature,

            u.n_occurrences,

            s.n_source_routes,
            s.n_source_ligands,
            s.source_ligands,

            u.representative_ligand_id,
            u.representative_source_route,
            u.representative_source_root_node,

            u.n_nodes,
            u.n_mol_nodes,
            u.n_rxn_nodes,

            u.graph_depth,
            u.reaction_steps,
            u.is_leaf_only

        FROM unique_branches AS u

        JOIN source_stats AS s
          ON
            s.canonical_root_smiles
                = u.canonical_root_smiles
          AND
            s.branch_signature
                = u.branch_signature

        ORDER BY
            u.canonical_root_smiles ASC,
            u.n_occurrences DESC,
            u.branch_signature ASC
        """,
    )


def export_occurrences_csv(
    conn: sqlite3.Connection,
    output_path: Path,
):

    _write_query_to_csv(
        conn,
        output_path=(
            output_path
        ),
        query=
        """
        SELECT
            occurrence_id,

            ligand_id,
            source_route,
            source_route_index,
            source_root_node,
            source_root_smiles,

            canonical_root_smiles,
            branch_signature,

            n_nodes,
            n_mol_nodes,
            n_rxn_nodes,

            graph_depth,
            reaction_steps,

            is_leaf_only,
            is_original_full_route

        FROM occurrences

        ORDER BY
            occurrence_id ASC
        """,
    )


def export_errors_csv(
    conn: sqlite3.Connection,
    output_path: Path,
):

    _write_query_to_csv(
        conn,
        output_path=(
            output_path
        ),
        query=
        """
        SELECT
            error_id,
            stage,
            ligand_id,
            source_route,
            source_root_node,
            error_type,
            error

        FROM errors

        ORDER BY
            error_id ASC
        """,
    )


# ============================================================
# Summary
# ============================================================

def _scalar(
    conn: sqlite3.Connection,
    query: str,
):
    return (
        conn.execute(
            query
        )
        .fetchone()[0]
    )


def build_summary(
    conn: sqlite3.Connection,
    *,
    input_root: Path,
    output_dir: Path,

    n_all_subdirs: int,
    n_ligand_dirs_with_routes: int,
    n_ligand_dirs_without_routes: int,

    max_branches_per_root: int,
    frequency_top_k: int,

    random_seed: int,
    random_weight_power: float,

    include_leaf_only: bool,
    max_root_heavy_atoms: int | None,
    max_branch_depth: int | None,
):

    return {
        "input_root":
            str(
                input_root
            ),

        "output_dir":
            str(
                output_dir
            ),

        "n_immediate_subdirectories":
            int(
                n_all_subdirs
            ),

        "n_ligand_dirs_with_routes":
            int(
                n_ligand_dirs_with_routes
            ),

        "n_ligand_dirs_without_routes":
            int(
                n_ligand_dirs_without_routes
            ),

        "n_source_route_files":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(
                        DISTINCT source_route
                    )
                    FROM occurrences
                    """
                )
            ),

        "n_branch_occurrences":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM occurrences
                    """
                )
            ),

        "n_unique_canonical_roots":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(
                        DISTINCT canonical_root_smiles
                    )
                    FROM unique_branches
                    """
                )
            ),

        "n_unique_branch_trees_before_cap":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM unique_branches
                    """
                )
            ),

        "n_selected_branch_trees":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    """
                )
            ),

        "n_saved_branch_jsons":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    WHERE save_status = 'saved'
                    """
                )
            ),

        "n_frequency_top_selected":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    WHERE selection_type = 'frequency_top'
                    """
                )
            ),

        "n_weighted_random_selected":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    WHERE selection_type = 'weighted_random'
                    """
                )
            ),

        "n_all_unique_selected":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    WHERE selection_type = 'all_unique'
                    """
                )
            ),

        "n_leaf_only_occurrences":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM occurrences
                    WHERE is_leaf_only = 1
                    """
                )
            ),

        "n_errors":
            int(
                _scalar(
                    conn,
                    """
                    SELECT COUNT(*)
                    FROM errors
                    """
                )
            ),

        "max_branches_per_root":
            int(
                max_branches_per_root
            ),

        "frequency_top_k":
            int(
                frequency_top_k
            ),

        "random_seed":
            int(
                random_seed
            ),

        "random_weight_power":
            float(
                random_weight_power
            ),

        "include_leaf_only":
            bool(
                include_leaf_only
            ),

        "max_root_heavy_atoms":
            (
                None
                if max_root_heavy_atoms is None
                else int(
                    max_root_heavy_atoms
                )
            ),

        "max_branch_depth":
            (
                None
                if max_branch_depth is None
                else int(
                    max_branch_depth
                )
            ),

        "branch_depth_semantics": (
            "Maximum number of RxnNodes on any root-to-leaf path; "
            "a molecule-only branch has depth 0."
        ),

        "branch_filter_rule": (
            "Retain a branch candidate only when its root heavy-atom count "
            "is <= max_root_heavy_atoms and its synthesis depth is <= "
            "max_branch_depth."
        ),

        "selection_rule": (
            "For each canonical branch root: "
            "keep all unique branch trees when count <= cap; "
            "otherwise retain frequency Top-K and fill remaining slots "
            "using deterministic weighted sampling without replacement, "
            "with weight = n_occurrences ** random_weight_power."
        ),

        "branch_identity": (
            "A unique branch tree is identified by "
            "(canonical_root_smiles, branch_signature). "
            "branch_uid is a deterministic hash of this identity."
        ),

        "material_semantics": (
            "Branch extraction operates only on already generated "
            "SynthesisRoute objects. materials.py is NOT evaluated again."
        ),
    }


# ============================================================
# Main global workflow
# ============================================================

def build_branch_library(
    input_root: str | Path,
    output_dir: str | Path,
    *,
    max_branches_per_root: int = (
        DEFAULT_MAX_BRANCHES_PER_ROOT
    ),
    frequency_top_k: int = (
        DEFAULT_FREQUENCY_TOP_K
    ),
    random_seed: int = (
        DEFAULT_RANDOM_SEED
    ),
    random_weight_power: float = (
        DEFAULT_RANDOM_WEIGHT_POWER
    ),
    max_root_heavy_atoms: int | None = (
        DEFAULT_MAX_ROOT_HEAVY_ATOMS
    ),
    max_branch_depth: int | None = (
        DEFAULT_MAX_BRANCH_DEPTH
    ),
    include_leaf_only: bool = True,
    export_all_occurrences: bool = False,
    overwrite: bool = False,

    commit_every: int = 5000,

    n_jobs: int = 1,
    parallel_chunksize: int = 1,
    maxtasksperchild: int | None = 50,
    mp_start_method: str = "fork",
):
    """
    Build a global synthesis-branch library from PDBBind retrosynthesis
    outputs.

    Input
    -----

        input_root/
        ├── PDB1/
        │   ├── route_0000.json
        │   └── ...
        ├── PDB2/
        │   └── ...
        └── ...

    Output
    ------

        output_dir/
        ├── branch_library.sqlite3
        ├── summary.json
        ├── selected_branches.csv
        ├── all_unique_branches.csv
        ├── errors.csv
        ├── all_branch_occurrences.csv   # optional
        │
        └── branches/
            ├── BR_xxxxxxxxxxxxx.json
            └── ...

    Two-pass strategy
    -----------------
    Pass 1:
        scan every possible MolNode-rooted branch occurrence and retain only
        candidates whose root heavy-atom count and reaction depth satisfy the
        configured branch-library filters.

    Selection:
        group exact unique branch trees by canonical root and cap diversity.

    Pass 2:
        materialize only selected standalone branch routes.
    """

    input_root = (
        Path(input_root)
        .expanduser()
        .resolve()
    )

    output_dir = (
        Path(output_dir)
        .expanduser()
        .resolve()
    )

    if not input_root.exists():
        raise FileNotFoundError(
            input_root
        )

    if not input_root.is_dir():
        raise NotADirectoryError(
            input_root
        )

    if (
        max_branches_per_root
        <= 0
    ):
        raise ValueError(
            "max_branches_per_root "
            "must be > 0."
        )

    if not (
        0
        <= frequency_top_k
        <= max_branches_per_root
    ):
        raise ValueError(
            "frequency_top_k must satisfy "
            "0 <= frequency_top_k <= "
            "max_branches_per_root."
        )

    if (
        max_root_heavy_atoms is not None
        and int(max_root_heavy_atoms) <= 0
    ):
        raise ValueError(
            "max_root_heavy_atoms must be > 0 "
            "or None."
        )

    if (
        max_branch_depth is not None
        and int(max_branch_depth) < 0
    ):
        raise ValueError(
            "max_branch_depth must be >= 0 "
            "or None."
        )

    # --------------------------------------------------------
    # Discover input routes
    # --------------------------------------------------------

    (
        all_subdirs,
        ligand_entries,
        without_routes,
    ) = (
        discover_ligand_directories(
            input_root
        )
    )

    if not ligand_entries:

        raise RuntimeError(
            "No immediate ligand directories "
            "containing route_*.json were found under "
            f"{input_root}"
        )

    # --------------------------------------------------------
    # Prepare output
    # --------------------------------------------------------

    if output_dir.exists():

        if not overwrite:

            raise FileExistsError(
                "Branch-library output already exists:\n"
                f"{output_dir}\n"
                "Set overwrite=True to rebuild it."
            )

        shutil.rmtree(
            output_dir
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    branches_dir = (
        output_dir
        / "branches"
    )

    branches_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    database_path = (
        output_dir
        / "branch_library.sqlite3"
    )

    conn = initialize_database(
        database_path
    )

    _clear_database(
        conn
    )

    try:

        # ----------------------------------------------------
        # Pass 1
        # ----------------------------------------------------

        pass1_stats = (
            extraction_pass(
                conn,
                input_root=(
                    input_root
                ),
                ligand_entries=(
                    ligand_entries
                ),
                include_leaf_only=(
                    include_leaf_only
                ),
                max_root_heavy_atoms=(
                    max_root_heavy_atoms
                ),
                max_branch_depth=(
                    max_branch_depth
                ),
                commit_every=(
                    commit_every
                ),
                n_jobs=(
                    n_jobs
                ),
                parallel_chunksize=(
                    parallel_chunksize
                ),
                maxtasksperchild=(
                    maxtasksperchild
                ),
                mp_start_method=(
                    mp_start_method
                ),
            )
        )

        # ----------------------------------------------------
        # Exact global deduplication
        # ----------------------------------------------------

        aggregate_unique_branches(
            conn
        )

        # ----------------------------------------------------
        # Per-root selection
        # ----------------------------------------------------

        selection_stats = (
            build_global_selection(
                conn,
                max_branches_per_root=(
                    max_branches_per_root
                ),
                frequency_top_k=(
                    frequency_top_k
                ),
                random_seed=(
                    random_seed
                ),
                random_weight_power=(
                    random_weight_power
                ),
            )
        )

        # ----------------------------------------------------
        # Pass 2: materialize selected branches
        # ----------------------------------------------------

        pass2_stats = (
            save_selected_branch_library(
                conn,
                input_root=(
                    input_root
                ),
                branches_dir=(
                    branches_dir
                ),
                n_jobs=(
                    n_jobs
                ),
                parallel_chunksize=(
                    parallel_chunksize
                ),
                maxtasksperchild=(
                    maxtasksperchild
                ),
                mp_start_method=(
                    mp_start_method
                ),
            )
        )

        # ----------------------------------------------------
        # Metadata exports
        # ----------------------------------------------------

        export_selected_branches_csv(
            conn,
            output_dir
            / "selected_branches.csv",
        )

        export_unique_branches_csv(
            conn,
            output_dir
            / "all_unique_branches.csv",
        )

        export_errors_csv(
            conn,
            output_dir
            / "errors.csv",
        )

        if export_all_occurrences:

            export_occurrences_csv(
                conn,
                output_dir
                / "all_branch_occurrences.csv",
            )

        summary = (
            build_summary(
                conn,
                input_root=(
                    input_root
                ),
                output_dir=(
                    output_dir
                ),
                n_all_subdirs=(
                    len(
                        all_subdirs
                    )
                ),
                n_ligand_dirs_with_routes=(
                    len(
                        ligand_entries
                    )
                ),
                n_ligand_dirs_without_routes=(
                    len(
                        without_routes
                    )
                ),
                max_branches_per_root=(
                    max_branches_per_root
                ),
                frequency_top_k=(
                    frequency_top_k
                ),
                random_seed=(
                    random_seed
                ),
                random_weight_power=(
                    random_weight_power
                ),
                include_leaf_only=(
                    include_leaf_only
                ),
                max_root_heavy_atoms=(
                    max_root_heavy_atoms
                ),
                max_branch_depth=(
                    max_branch_depth
                ),
            )
        )

        summary[
            "pass1"
        ] = pass1_stats

        summary[
            "selection"
        ] = selection_stats

        summary[
            "pass2"
        ] = pass2_stats

        with (
            output_dir
            / "summary.json"
        ).open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                summary,
                f,
                indent=2,
                ensure_ascii=False,
            )

        return summary

    finally:

        conn.close()


# ============================================================
# Read-only branch-library interface
# ============================================================

class BranchLibrary:
    """
    Lightweight read-only interface used by later dataset-generation code.

    Example
    -------

        library = BranchLibrary(
            "/data/.../branch_library"
        )

        records = library.find_by_root(
            "CCO..."
        )

        branch = library.load_branch(
            records[0]["branch_uid"]
        )
    """

    def __init__(
        self,
        library_dir: str | Path,
    ):

        self.library_dir = (
            Path(
                library_dir
            )
            .expanduser()
            .resolve()
        )

        self.database_path = (
            self.library_dir
            / "branch_library.sqlite3"
        )

        if not (
            self.database_path.exists()
        ):

            raise FileNotFoundError(
                "branch_library.sqlite3 "
                "not found under "
                f"{self.library_dir}"
            )

    def _connect(
        self,
    ):

        return sqlite3.connect(
            str(
                self.database_path
            )
        )

    def get(
        self,
        branch_uid: str,
    ) -> Optional[
        Dict[str, Any]
    ]:

        with self._connect() as conn:

            cursor = conn.execute(
                """
                SELECT
                    selected_branch_id,
                    branch_uid,
                    canonical_root_smiles,
                    branch_signature,

                    rank_within_root,
                    selection_type,

                    n_occurrences,
                    n_source_routes,
                    n_source_ligands,

                    representative_ligand_id,
                    representative_source_route,
                    representative_source_root_node,

                    n_nodes,
                    n_mol_nodes,
                    n_rxn_nodes,

                    graph_depth,
                    reaction_steps,
                    is_leaf_only,

                    branch_file,
                    save_status

                FROM selected_branches

                WHERE
                    branch_uid = ?
                """,
                (
                    branch_uid,
                ),
            )

            row = (
                cursor.fetchone()
            )

        if row is None:
            return None

        return {
            "selected_branch_id":
                int(
                    row[0]
                ),

            "branch_uid":
                row[1],

            "canonical_root_smiles":
                row[2],

            "branch_signature":
                row[3],

            "rank_within_root":
                int(
                    row[4]
                ),

            "selection_type":
                row[5],

            "n_occurrences":
                int(
                    row[6]
                ),

            "n_source_routes":
                int(
                    row[7]
                ),

            "n_source_ligands":
                int(
                    row[8]
                ),

            "representative_ligand_id":
                row[9],

            "representative_source_route":
                row[10],

            "representative_source_root_node":
                row[11],

            "n_nodes":
                int(
                    row[12]
                ),

            "n_mol_nodes":
                int(
                    row[13]
                ),

            "n_rxn_nodes":
                int(
                    row[14]
                ),

            "graph_depth":
                int(
                    row[15]
                ),

            "reaction_steps":
                int(
                    row[16]
                ),

            "is_leaf_only":
                bool(
                    row[17]
                ),

            "branch_file":
                row[18],

            "save_status":
                row[19],
        }

    def find_by_root(
        self,
        smiles: str,
    ) -> List[
        Dict[str, Any]
    ]:
        """
        Find all selected branches with the same canonical root molecule.
        """

        canonical_root = (
            canonicalize_smiles(
                smiles
            )
        )

        with self._connect() as conn:

            cursor = conn.execute(
                """
                SELECT
                    branch_uid

                FROM selected_branches

                WHERE
                    canonical_root_smiles = ?
                    AND
                    save_status = 'saved'

                ORDER BY
                    rank_within_root ASC,
                    branch_uid ASC
                """,
                (
                    canonical_root,
                ),
            )

            branch_uids = [
                row[0]
                for row
                in cursor
            ]

        return [
            self.get(
                branch_uid
            )
            for branch_uid
            in branch_uids
        ]

    def load_branch(
        self,
        branch_uid: str,
    ) -> SynthesisRoute:
        """
        Load one standalone selected branch.
        """

        record = (
            self.get(
                branch_uid
            )
        )

        if record is None:
            raise KeyError(
                f"Unknown branch UID: "
                f"{branch_uid}"
            )

        if (
            record[
                "save_status"
            ]
            != "saved"
        ):
            raise RuntimeError(
                f"Branch {branch_uid} "
                "was not successfully saved."
            )

        branch_file = (
            record[
                "branch_file"
            ]
        )

        if not branch_file:
            raise RuntimeError(
                f"Branch {branch_uid} "
                "has no branch_file."
            )

        branch_path = (
            self.library_dir
            / branch_file
        )

        branch = (
            SynthesisRoute.load(
                branch_path
            )
        )

        validate_branch(
            branch
        )

        observed_uid = (
            make_branch_uid(
                branch_root_smiles(
                    branch
                ),
                branch_tree_signature(
                    branch
                ),
            )
        )

        if (
            observed_uid
            != branch_uid
        ):

            raise ValueError(
                "Loaded branch content does "
                "not match requested branch UID."
            )

        return branch

    def __len__(
        self,
    ) -> int:

        with self._connect() as conn:

            return int(
                conn.execute(
                    """
                    SELECT COUNT(*)
                    FROM selected_branches
                    WHERE save_status = 'saved'
                    """
                )
                .fetchone()[0]
            )


# ============================================================
# Public API
# ============================================================

__all__ = [
    "BRANCH_UID_PREFIX",
    "DEFAULT_MAX_BRANCHES_PER_ROOT",
    "DEFAULT_FREQUENCY_TOP_K",
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_RANDOM_WEIGHT_POWER",
    "DEFAULT_MAX_ROOT_HEAVY_ATOMS",
    "DEFAULT_MAX_BRANCH_DEPTH",
    "make_branch_uid",
    "discover_ligand_directories",
    "initialize_database",
    "extraction_pass",
    "aggregate_unique_branches",
    "deterministic_root_seed",
    "candidate_sort_key",
    "weighted_sample_without_replacement",
    "build_global_selection",
    "save_selected_branch_library",
    "build_summary",
    "build_branch_library",
    "BranchLibrary",
]