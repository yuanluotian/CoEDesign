# /data/coedesign/dataset_curation/src/retrosynthesis/retrosim.py

from __future__ import annotations

import ast
import math
import os
import time
from functools import lru_cache
from itertools import product as cartesian_product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from rdkit import Chem

from .backend.retro_sim import retrosim_inference
from .ligand import assert_root_index_compatible
from .materials import is_material
from .route import (
    MOL_INK,
    ROUTE_INK,
    MolNode,
    RxnNode,
    SynthesisRoute,
    get_atom_int_prop,
    set_atom_prop,
)


# ============================================================
# Default paths
# ============================================================

# retrosim.py:
#   dataset_curation/src/retrosynthesis/retrosim.py
#
# parents[0] -> retrosynthesis
# parents[1] -> src
# parents[2] -> dataset_curation

DATASET_CURATION_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

DEFAULT_RETROSIM_DATA_DIR = (
    DATASET_CURATION_ROOT
    / "data"
    / "external"
    / "retrosim"
)

DEFAULT_FP_FILE = (
    DEFAULT_RETROSIM_DATA_DIR
    / "fps.npy"
)

DEFAULT_DATASUB_FILE = (
    DEFAULT_RETROSIM_DATA_DIR
    / "datasub.csv"
)


# ============================================================
# RetroSim reference database
# ============================================================

@lru_cache(maxsize=4)
def _load_retro_sim_database_cached(
    fp_npy_file: str,
    datasub_csv_file: str,
) -> pd.DataFrame:
    """
    Internal cached loader.

    Cache is process-local, which is appropriate for an outer
    ligand-level multiprocessing / joblib pipeline.
    """
    fp_path = Path(
        fp_npy_file
    )

    csv_path = Path(
        datasub_csv_file
    )

    if not fp_path.exists():
        raise FileNotFoundError(
            f"RetroSim fingerprint file not found: "
            f"{fp_path}"
        )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"RetroSim reaction table not found: "
            f"{csv_path}"
        )

    fps = list(
        np.load(
            fp_path,
            allow_pickle=True,
        )
    )

    datasub = pd.read_csv(
        csv_path
    )

    if "rxn_smiles" not in datasub.columns:
        raise ValueError(
            "RetroSim datasub.csv must contain "
            "an 'rxn_smiles' column."
        )

    if len(fps) != len(datasub):
        raise ValueError(
            "fps.npy length does not match "
            "datasub.csv length: "
            f"{len(fps)} vs {len(datasub)}"
        )

    datasub = datasub.copy()

    datasub[
        "prod_fp"
    ] = fps

    return datasub


def prepare_retro_sim(
    fp_npy_file: str | Path | None = None,
    datasub_csv_file: str | Path | None = None,
) -> pd.DataFrame:
    """
    Load the RetroSim reference database.

    Parameters
    ----------
    fp_npy_file:
        Product fingerprint database.

        Default:
            data/external/retrosim/fps.npy

    datasub_csv_file:
        Reaction reference table.

        Default:
            data/external/retrosim/datasub.csv

    Returns
    -------
    pandas.DataFrame
        Reaction table with an additional `prod_fp` column.

    Notes
    -----
    The actual cached function uses normalized absolute string paths so
    Path/string aliases do not create unnecessary duplicate cache entries.
    """

    fp_path = Path(
        fp_npy_file
        if fp_npy_file is not None
        else DEFAULT_FP_FILE
    ).expanduser().resolve()

    csv_path = Path(
        datasub_csv_file
        if datasub_csv_file is not None
        else DEFAULT_DATASUB_FILE
    ).expanduser().resolve()

    return (
        _load_retro_sim_database_cached(
            str(fp_path),
            str(csv_path),
        )
    )


# ============================================================
# Single-step RetroSim wrapper
# ============================================================

def retrosim_generate(
    datasub: pd.DataFrame,
    product: str,
    timeout: float = 15.0,
) -> List[Dict[str, Any]]:
    """
    Run ONE serial RetroSim inference.

    The backend is requested to return full reaction metadata.

    Expected fields include:

        precursors
        reactants
        template
        retro_template
        broken_bond
        score
        source_reaction

    `template` is the FORWARD reaction SMARTS:

        precursors >> product

    which can later be stored directly in RxnNode.tpl.
    """

    if timeout <= 0:
        raise ValueError(
            "RetroSim timeout must be > 0."
        )

    results = retrosim_inference(
        datasub,
        product,
        timeout=float(timeout),
        return_metadata=True,
    )

    if results is None:
        return []

    return list(results)


# ============================================================
# Atom-index conversion
# ============================================================

def mapped_to_plain_index_map(
    mapped_smiles: str,
    expected_plain_smiles: str,
) -> Dict[int, int]:
    """
    Convert atom indices from a mapped precursor representation to the
    canonical plain-SMILES representation used by MolNode.

    RetroSim returns child metadata based on:

        mapped_smiles

    whereas SynthesisRoute constructs the child molecule with:

        Chem.MolFromSmiles(expected_plain_smiles)

    RDKit canonicalization can reorder atoms, so the mapping must be
    explicitly reconstructed.

    Returns
    -------
    dict
        mapped representation atom index
            ->
        canonical plain representation atom index
    """

    mapped_mol = Chem.MolFromSmiles(
        mapped_smiles
    )

    if mapped_mol is None:
        raise ValueError(
            "Cannot parse mapped precursor SMILES: "
            f"{mapped_smiles}"
        )

    plain_copy = Chem.Mol(
        mapped_mol
    )

    for atom in (
        plain_copy.GetAtoms()
    ):
        atom.SetAtomMapNum(0)
        atom.SetIsotope(0)

    generated_plain_smiles = (
        Chem.MolToSmiles(
            plain_copy,
            isomericSmiles=False,
            canonical=True,
        )
    )

    expected_mol = Chem.MolFromSmiles(
        expected_plain_smiles
    )

    if expected_mol is None:
        raise ValueError(
            "Cannot parse expected plain "
            "precursor SMILES: "
            f"{expected_plain_smiles}"
        )

    expected_canonical = (
        Chem.MolToSmiles(
            expected_mol,
            isomericSmiles=False,
            canonical=True,
        )
    )

    if (
        generated_plain_smiles
        != expected_canonical
    ):
        raise ValueError(
            "Mapped/plain precursor mismatch:\n"
            f"mapped -> {generated_plain_smiles}\n"
            f"plain  -> {expected_canonical}"
        )

    # Calling MolToSmiles above populates this RDKit property.
    if not plain_copy.HasProp(
        "_smilesAtomOutputOrder"
    ):
        raise RuntimeError(
            "RDKit did not provide "
            "_smilesAtomOutputOrder."
        )

    try:
        output_order = list(
            ast.literal_eval(
                plain_copy.GetProp(
                    "_smilesAtomOutputOrder"
                )
            )
        )

    except Exception as exc:
        raise RuntimeError(
            "Cannot parse RDKit "
            "_smilesAtomOutputOrder."
        ) from exc

    if (
        len(output_order)
        != plain_copy.GetNumAtoms()
    ):
        raise RuntimeError(
            "Invalid _smilesAtomOutputOrder "
            "length."
        )

    if (
        len(set(output_order))
        != plain_copy.GetNumAtoms()
    ):
        raise RuntimeError(
            "_smilesAtomOutputOrder is not "
            "a valid atom permutation."
        )

    # RDKit convention:
    #
    #   output_order[new_idx] = old_idx
    #
    # We need:
    #
    #   old_idx -> new_idx

    return {
        int(old_idx): int(new_idx)
        for new_idx, old_idx
        in enumerate(output_order)
    }


# Backward-compatible private alias
_mapped_to_plain_index_map = (
    mapped_to_plain_index_map
)


# ============================================================
# Search-tree -> SynthesisRoute
# ============================================================

def tree_to_synthesis_route(
    tree: Dict[str, Any] | None,
    root_mol: Chem.Mol | None = None,
) -> SynthesisRoute | None:
    """
    Convert one COMPLETE retrosynthetic search tree into SynthesisRoute.

    Final representation conventions
    --------------------------------
    RxnNode.tpl:
        forward SMARTS

            precursor(s) >> product

    RxnNode.broken_bond:
        ROUTE_INK representation.

        It is converted here from the local atom-index representation
        returned by the RetroSim backend.

    Root MolNode:
        If root_mol is provided, the coordinate-bearing PDBBind heavy-atom
        molecule is copied into the root.

        Its:
            - experimental coordinates
            - ORIG_ATOM_IDX

        are therefore preserved.

    Child MolNodes:
        Constructed from canonical plain SMILES.

        They contain topology + atom lineage but do NOT receive generated
        3D coordinates in this preprocessing stage.

    Atom identity
    -------------
    MOL_INK:
        local atom identity inside one MolNode.

    ROUTE_INK:
        route-global atom lineage.

        Parent-derived precursor atoms inherit the parent's ROUTE_INK.
        Precursor-only atoms receive new ROUTE_INK values.
    """

    if tree is None:
        return None

    if "smiles" not in tree:
        raise ValueError(
            "Search tree root is missing 'smiles'."
        )

    route = SynthesisRoute()

    route_nodes: List[
        MolNode | RxnNode
    ] = []

    p2c: Dict[
        str,
        List[str],
    ] = {}

    c2p: Dict[
        str,
        Optional[str],
    ] = {}

    atom_map_info: Dict[
        int,
        List[
            Tuple[str, int]
        ],
    ] = {}

    next_route_ink = 1

    # --------------------------------------------------------
    # Atom map helper
    # --------------------------------------------------------

    def add_atom_to_map_info(
        node: MolNode,
        atom: Chem.Atom,
    ) -> None:

        route_ink = (
            get_atom_int_prop(
                atom,
                ROUTE_INK,
            )
        )

        mol_ink = (
            get_atom_int_prop(
                atom,
                MOL_INK,
            )
        )

        if (
            route_ink is None
            or mol_ink is None
        ):
            raise ValueError(
                f"{node.get_id()} atom "
                f"{atom.GetIdx()} is missing "
                "ROUTE_INK or MOL_INK."
            )

        atom_map_info.setdefault(
            route_ink,
            [],
        ).append(
            (
                node.get_id(),
                mol_ink,
            )
        )

    # --------------------------------------------------------
    # Root MolNode
    # --------------------------------------------------------

    def create_root_mol_node(
        smiles: str,
    ) -> MolNode:

        nonlocal next_route_ink

        if root_mol is None:

            mol = Chem.MolFromSmiles(
                smiles
            )

        else:

            # Copy so assigning route atom properties does not mutate the
            # PreparedLigand object held by the caller.
            mol = Chem.Mol(
                root_mol
            )

            assert_root_index_compatible(
                mol,
                smiles,
            )

        if mol is None:
            raise ValueError(
                "Cannot create root molecule: "
                f"{smiles}"
            )

        node = MolNode.init_from(
            smi=smiles,
            mol=mol,
            index=len(route_nodes),
        )

        route_nodes.append(
            node
        )

        p2c[
            node.get_id()
        ] = []

        for atom in (
            node.GetAtoms()
        ):

            mol_ink = (
                atom.GetIdx()
                + 1
            )

            route_ink = (
                next_route_ink
            )

            next_route_ink += 1

            set_atom_prop(
                atom,
                MOL_INK,
                mol_ink,
            )

            set_atom_prop(
                atom,
                ROUTE_INK,
                route_ink,
            )

            add_atom_to_map_info(
                node,
                atom,
            )

        return node

    # --------------------------------------------------------
    # Child precursor MolNode
    # --------------------------------------------------------

    def create_child_mol_node(
        reactant_info: Dict[str, Any],
        parent_node: MolNode,
    ) -> Tuple[
        MolNode,
        Dict[int, int],
    ]:

        nonlocal next_route_ink

        smiles = (
            reactant_info.get(
                "smiles"
            )
        )

        mapped_smiles = (
            reactant_info.get(
                "mapped_smiles"
            )
        )

        source_map_to_idx = (
            reactant_info.get(
                "source_map_to_idx",
                {},
            )
        )

        if not smiles:
            raise ValueError(
                "RetroSim reactant metadata "
                "is missing plain SMILES."
            )

        if not mapped_smiles:
            raise ValueError(
                "RetroSim reactant metadata "
                "is missing mapped_smiles."
            )

        # This is exactly the representation that will be supplied back to
        # RetroSim if this precursor is recursively expanded.
        mol = Chem.MolFromSmiles(
            smiles
        )

        if mol is None:
            raise ValueError(
                "Cannot parse child precursor: "
                f"{smiles}"
            )

        node = MolNode.init_from(
            smi=smiles,
            mol=mol,
            index=len(route_nodes),
        )

        route_nodes.append(
            node
        )

        p2c[
            node.get_id()
        ] = []

        # mapped representation atom index
        #       ->
        # canonical plain representation atom index
        old_to_new = (
            mapped_to_plain_index_map(
                mapped_smiles,
                smiles,
            )
        )

        source_map_to_old_idx = {
            int(source_map): int(old_idx)
            for source_map, old_idx
            in source_map_to_idx.items()
        }

        assigned_child_indices = (
            set()
        )

        # ----------------------------------------------------
        # Parent-derived atoms inherit ROUTE_INK.
        #
        # RetroSim convention:
        #
        #     source_map = parent atom index + 1
        # ----------------------------------------------------

        for (
            source_map,
            old_child_idx,
        ) in (
            source_map_to_old_idx.items()
        ):

            parent_atom_idx = (
                source_map - 1
            )

            # 900+ temporary RDChiral isotope labels should already have
            # been removed by the backend. Keep this defensive guard.
            if not (
                0
                <= parent_atom_idx
                < parent_node.mol.GetNumAtoms()
            ):
                continue

            if (
                old_child_idx
                not in old_to_new
            ):
                raise ValueError(
                    "Mapped child atom index "
                    "cannot be converted to "
                    "canonical child index: "
                    f"{old_child_idx}"
                )

            child_atom_idx = (
                old_to_new[
                    old_child_idx
                ]
            )

            if (
                child_atom_idx
                in assigned_child_indices
            ):
                raise ValueError(
                    "Child atom received multiple "
                    "parent atom identities: "
                    f"child_idx={child_atom_idx}"
                )

            parent_atom = (
                parent_node.mol
                .GetAtomWithIdx(
                    parent_atom_idx
                )
            )

            child_atom = (
                mol.GetAtomWithIdx(
                    child_atom_idx
                )
            )

            # Strong chemistry check.
            if (
                parent_atom.GetAtomicNum()
                != child_atom.GetAtomicNum()
            ):
                raise ValueError(
                    "Parent/child mapped atom "
                    "element mismatch: "
                    f"parent_idx={parent_atom_idx}, "
                    f"child_idx={child_atom_idx}, "
                    f"parent={parent_atom.GetSymbol()}, "
                    f"child={child_atom.GetSymbol()}"
                )

            route_ink = (
                get_atom_int_prop(
                    parent_atom,
                    ROUTE_INK,
                )
            )

            if route_ink is None:
                raise ValueError(
                    "Parent atom is missing "
                    "ROUTE_INK."
                )

            set_atom_prop(
                child_atom,
                ROUTE_INK,
                route_ink,
            )

            assigned_child_indices.add(
                child_atom_idx
            )

        # ----------------------------------------------------
        # Precursor-only atoms obtain new ROUTE_INK values.
        # ----------------------------------------------------

        for atom in (
            mol.GetAtoms()
        ):

            atom_idx = (
                atom.GetIdx()
            )

            if (
                atom_idx
                not in assigned_child_indices
            ):
                set_atom_prop(
                    atom,
                    ROUTE_INK,
                    next_route_ink,
                )

                next_route_ink += 1

            set_atom_prop(
                atom,
                MOL_INK,
                atom_idx + 1,
            )

            add_atom_to_map_info(
                node,
                atom,
            )

        return (
            node,
            old_to_new,
        )

    # --------------------------------------------------------
    # Reaction node
    # --------------------------------------------------------

    def create_rxn_node(
        template: str,
        broken_bond=None,
    ) -> RxnNode:

        node = RxnNode.init_from(
            tpl=template,
            index=len(route_nodes),
            broken_bond=broken_bond,
        )

        route_nodes.append(
            node
        )

        p2c[
            node.get_id()
        ] = []

        return node

    # --------------------------------------------------------
    # Recursive tree conversion
    # --------------------------------------------------------

    def build_branch(
        tree_node: Dict[str, Any],
        product_node: MolNode,
    ) -> None:

        if tree_node.get(
            "is_material",
            False,
        ):
            return

        reaction_data = (
            tree_node.get(
                "reaction_data"
            )
        )

        if reaction_data is None:
            raise ValueError(
                "Non-material tree node is "
                "missing reaction_data."
            )

        template = (
            reaction_data.get(
                "template"
            )
        )

        if not template:
            raise ValueError(
                "RetroSim route is missing "
                "forward reaction template."
            )

        reactant_infos = (
            reaction_data.get(
                "reactants",
                [],
            )
        )

        child_trees = (
            tree_node.get(
                "reactants",
                [],
            )
        )

        if (
            len(reactant_infos)
            != len(child_trees)
        ):
            raise ValueError(
                "Mismatch between RetroSim "
                "reactant metadata and child "
                "route trees."
            )

        if len(reactant_infos) != 2:
            raise ValueError(
                "Current SynthesisRoute pipeline "
                "requires exactly two precursor "
                "molecules per reaction."
            )

        rxn_node = (
            create_rxn_node(
                template=template,
                broken_bond=None,
            )
        )

        p2c[
            product_node.get_id()
        ].append(
            rxn_node.get_id()
        )

        c2p[
            rxn_node.get_id()
        ] = (
            product_node.get_id()
        )

        child_nodes = []
        old_to_new_maps = []

        for (
            reactant_info,
            child_tree,
        ) in zip(
            reactant_infos,
            child_trees,
        ):

            (
                child_node,
                old_to_new,
            ) = create_child_mol_node(
                reactant_info,
                product_node,
            )

            child_nodes.append(
                child_node
            )

            old_to_new_maps.append(
                old_to_new
            )

            p2c[
                rxn_node.get_id()
            ].append(
                child_node.get_id()
            )

            c2p[
                child_node.get_id()
            ] = (
                rxn_node.get_id()
            )

        # ----------------------------------------------------
        # Convert RetroSim local broken-bond atom indices into
        # final route-wide ROUTE_INK representation.
        # ----------------------------------------------------

        local_broken_bond = (
            reaction_data.get(
                "broken_bond"
            )
        )

        if local_broken_bond is None:
            raise ValueError(
                "Accepted RetroSim reaction "
                "is missing broken_bond."
            )

        (
            (product_a, product_b),
            (child0_old, child1_old),
        ) = local_broken_bond

        child0_old = int(
            child0_old
        )

        child1_old = int(
            child1_old
        )

        if (
            child0_old
            not in old_to_new_maps[0]
        ):
            raise ValueError(
                "broken_bond child-0 atom "
                "cannot be remapped."
            )

        if (
            child1_old
            not in old_to_new_maps[1]
        ):
            raise ValueError(
                "broken_bond child-1 atom "
                "cannot be remapped."
            )

        child0_idx = (
            old_to_new_maps[0][
                child0_old
            ]
        )

        child1_idx = (
            old_to_new_maps[1][
                child1_old
            ]
        )

        product_a = int(
            product_a
        )

        product_b = int(
            product_b
        )

        parent_route_a = (
            get_atom_int_prop(
                product_node.mol
                .GetAtomWithIdx(
                    product_a
                ),
                ROUTE_INK,
            )
        )

        parent_route_b = (
            get_atom_int_prop(
                product_node.mol
                .GetAtomWithIdx(
                    product_b
                ),
                ROUTE_INK,
            )
        )

        child_route_a = (
            get_atom_int_prop(
                child_nodes[0].mol
                .GetAtomWithIdx(
                    child0_idx
                ),
                ROUTE_INK,
            )
        )

        child_route_b = (
            get_atom_int_prop(
                child_nodes[1].mol
                .GetAtomWithIdx(
                    child1_idx
                ),
                ROUTE_INK,
            )
        )

        if None in {
            parent_route_a,
            parent_route_b,
            child_route_a,
            child_route_b,
        }:
            raise ValueError(
                "ROUTE_INK missing while "
                "converting broken_bond."
            )

        if {
            parent_route_a,
            parent_route_b,
        } != {
            child_route_a,
            child_route_b,
        }:
            raise ValueError(
                "ROUTE_INK mismatch while "
                "converting broken_bond: "
                f"parent="
                f"{(parent_route_a, parent_route_b)}, "
                f"children="
                f"{(child_route_a, child_route_b)}"
            )

        rxn_node.broken_bond = (
            (
                parent_route_a,
                parent_route_b,
            ),
            (
                child_route_a,
                child_route_b,
            ),
        )

        # ----------------------------------------------------
        # Continue recursively into non-material precursors.
        # ----------------------------------------------------

        for (
            child_tree,
            child_node,
        ) in zip(
            child_trees,
            child_nodes,
        ):
            build_branch(
                child_tree,
                child_node,
            )

    # --------------------------------------------------------
    # Build root + complete route
    # --------------------------------------------------------

    root_node = (
        create_root_mol_node(
            tree["smiles"]
        )
    )

    c2p[
        root_node.get_id()
    ] = None

    build_branch(
        tree,
        root_node,
    )

    route.nodes = (
        route_nodes
    )

    route.root_index = 0

    route.p2c = p2c
    route.c2p = c2p

    route.atom_map_info = (
        atom_map_info
    )

    route.processed_smiles = (
        tree["smiles"]
    )

    # Recompute depth / root / leaf flags and atom_map_info from the actual
    # route representation.
    route.refresh_metadata()

    # Generic structural validation.
    route.validate_topology(
        validate_atom_map=True
    )

    # Reaction-specific constraints used by this preprocessing pipeline.
    for node in (
        route.iter_rxn_nodes()
    ):

        child_ids = (
            route.p2c[
                node.get_id()
            ]
        )

        if len(child_ids) != 2:
            raise ValueError(
                f"{node.get_id()} must have "
                "exactly two precursor children."
            )

        if node.broken_bond is None:
            raise ValueError(
                f"{node.get_id()} is missing "
                "ROUTE_INK broken_bond."
            )

    return route


# ============================================================
# Process memory helper
# ============================================================

def _get_process_rss_mb() -> Optional[float]:
    """
    Return current process RSS in MiB on Linux.

    `/proc/self/statm` is used to avoid an additional psutil dependency.

    If unavailable, return None. In that case the search simply runs
    without RSS-based early stopping.
    """

    try:

        page_size = os.sysconf(
            "SC_PAGE_SIZE"
        )

        with open(
            "/proc/self/statm",
            "r",
            encoding="utf-8",
        ) as f:

            fields = (
                f.read()
                .split()
            )

        rss_pages = int(
            fields[1]
        )

        return (
            rss_pages
            * page_size
            / (1024.0 ** 2)
        )

    except Exception:
        return None


# ============================================================
# Multi-step retrosynthesis
# ============================================================

def retrosynthesis(
    datasub: pd.DataFrame,
    target_smiles: str,
    max_depth: int = 4,
    mode: str = "all",
    root_mol: Chem.Mol | None = None,
    retrosim_timeout: float = 15.0,
    max_reactions_per_node: int = 12,
    max_routes_per_node: int = 80,
    max_total_expansions: int = 1500,
    max_complete_routes: int = 300,
    max_combinations_per_reaction: int = 150,
    adaptive_search: bool = True,
    max_search_seconds: float | None = None,
    max_search_memory_mb: float | None = 1024.0,
    memory_check_interval: int = 25,
    return_search_stats: bool = False,
):
    """
    Serial bounded multi-step retrosynthesis for ONE target molecule.

    Search termination
    ------------------
    A branch terminates successfully when every precursor eventually
    satisfies:

        is_material(smiles) == True

    Search modes
    ------------
    mode="all":
        return multiple complete synthesis routes.

    mode="first":
        return the first complete route according to RetroSim ranking.

    Important
    ---------
    This function does NOT perform multiprocessing.

    Parallelism should be introduced only at the PDBBind ligand level by
    the outer batch script.

    Search bounds
    -------------
    max_reactions_per_node:
        Maximum ranked RetroSim reactions expanded for one molecule.

    max_routes_per_node:
        Maximum complete subroutes retained for an intermediate molecule.

    max_total_expansions:
        Maximum non-material molecule expansions for the target.

    max_complete_routes:
        Maximum complete routes retained at the target root.

    max_combinations_per_reaction:
        Maximum Cartesian-product combinations for one reaction.

    adaptive_search:
        Narrow the reaction beam automatically at deeper nodes / under
        high expansion-budget pressure.

    max_search_seconds:
        Optional total wall-clock limit for the whole molecule.

    max_search_memory_mb:
        Optional SOFT limit on additional process RSS relative to the
        beginning of this search.

    return_search_stats:
        If True, return:

            (route_result, stats)

        instead of route_result alone.
    """

    # --------------------------------------------------------
    # Validate configuration
    # --------------------------------------------------------

    if mode not in {
        "all",
        "first",
    }:
        raise ValueError(
            "mode must be 'all' or 'first'."
        )

    if max_depth < 0:
        raise ValueError(
            "max_depth must be >= 0."
        )

    integer_limits = {
        "max_reactions_per_node":
            max_reactions_per_node,
        "max_routes_per_node":
            max_routes_per_node,
        "max_total_expansions":
            max_total_expansions,
        "max_complete_routes":
            max_complete_routes,
        "max_combinations_per_reaction":
            max_combinations_per_reaction,
        "memory_check_interval":
            memory_check_interval,
    }

    for (
        name,
        value,
    ) in integer_limits.items():

        if int(value) <= 0:
            raise ValueError(
                f"{name} must be > 0."
            )

    if (
        max_search_seconds is not None
        and max_search_seconds <= 0
    ):
        raise ValueError(
            "max_search_seconds must be "
            "> 0 or None."
        )

    if (
        max_search_memory_mb is not None
        and max_search_memory_mb <= 0
    ):
        raise ValueError(
            "max_search_memory_mb must be "
            "> 0 or None."
        )

    target_mol = (
        Chem.MolFromSmiles(
            target_smiles
        )
    )

    if target_mol is None:
        raise ValueError(
            "Invalid target SMILES: "
            f"{target_smiles}"
        )

    if root_mol is not None:

        assert_root_index_compatible(
            root_mol,
            target_smiles,
        )

    # --------------------------------------------------------
    # Per-target caches
    # --------------------------------------------------------

    reaction_cache: Dict[
        str,
        List[Dict[str, Any]],
    ] = {}

    material_cache: Dict[
        str,
        bool,
    ] = {}

    # --------------------------------------------------------
    # Search statistics
    # --------------------------------------------------------

    search_start = (
        time.monotonic()
    )

    baseline_rss_mb = (
        _get_process_rss_mb()
    )

    search_stats = {
        "search_truncated":
            False,

        "truncate_reasons":
            [],

        "expanded_nodes":
            0,

        "generated_route_trees":
            0,

        "combination_attempts":
            0,

        "reaction_nodes_considered":
            0,

        "reaction_nodes_pruned":
            0,

        "route_lists_truncated":
            0,

        "max_observed_branching":
            0,

        "max_observed_routes_at_node":
            0,

        "root_reactions_available":
            None,

        "root_reactions_selected":
            None,

        "baseline_rss_mb":
            baseline_rss_mb,

        "peak_rss_mb":
            baseline_rss_mb,

        "final_rss_mb":
            None,

        "elapsed_seconds":
            None,

        "returned_routes":
            0,

        "search_config": {
            "max_depth":
                int(max_depth),

            "mode":
                mode,

            "retrosim_timeout":
                float(
                    retrosim_timeout
                ),

            "max_reactions_per_node":
                int(
                    max_reactions_per_node
                ),

            "max_routes_per_node":
                int(
                    max_routes_per_node
                ),

            "max_total_expansions":
                int(
                    max_total_expansions
                ),

            "max_complete_routes":
                int(
                    max_complete_routes
                ),

            "max_combinations_per_reaction":
                int(
                    max_combinations_per_reaction
                ),

            "adaptive_search":
                bool(
                    adaptive_search
                ),

            "max_search_seconds":
                (
                    None
                    if max_search_seconds
                    is None
                    else float(
                        max_search_seconds
                    )
                ),

            "max_search_memory_mb":
                (
                    None
                    if max_search_memory_mb
                    is None
                    else float(
                        max_search_memory_mb
                    )
                ),

            "memory_check_interval":
                int(
                    memory_check_interval
                ),
        },
    }

    # --------------------------------------------------------
    # Global budget helpers
    # --------------------------------------------------------

    def mark_truncated(
        reason: str,
    ) -> None:

        search_stats[
            "search_truncated"
        ] = True

        if (
            reason
            not in search_stats[
                "truncate_reasons"
            ]
        ):
            search_stats[
                "truncate_reasons"
            ].append(
                reason
            )

    def update_rss():

        rss = (
            _get_process_rss_mb()
        )

        if rss is not None:

            peak = search_stats[
                "peak_rss_mb"
            ]

            if (
                peak is None
                or rss > peak
            ):
                search_stats[
                    "peak_rss_mb"
                ] = rss

        return rss

    def global_stop_requested(
        force_memory_check: bool = False,
    ) -> bool:

        # Total wall-clock limit
        if (
            max_search_seconds
            is not None
        ):

            elapsed = (
                time.monotonic()
                - search_start
            )

            if (
                elapsed
                >= max_search_seconds
            ):
                mark_truncated(
                    "max_search_seconds"
                )
                return True

        # Process memory soft limit
        should_check_memory = (
            force_memory_check
            or (
                search_stats[
                    "expanded_nodes"
                ] > 0
                and
                search_stats[
                    "expanded_nodes"
                ]
                % memory_check_interval
                == 0
            )
        )

        if (
            should_check_memory
            and
            max_search_memory_mb
            is not None
        ):

            rss = update_rss()

            if (
                rss is not None
                and
                baseline_rss_mb
                is not None
            ):

                if (
                    rss
                    - baseline_rss_mb
                    >= max_search_memory_mb
                ):
                    mark_truncated(
                        "max_search_memory_mb"
                    )
                    return True

        # Expansion count limit
        if (
            search_stats[
                "expanded_nodes"
            ]
            >= max_total_expansions
        ):
            mark_truncated(
                "max_total_expansions"
            )
            return True

        return False

    def begin_expansion() -> bool:

        if global_stop_requested():
            return False

        search_stats[
            "expanded_nodes"
        ] += 1

        if (
            search_stats[
                "expanded_nodes"
            ]
            % memory_check_interval
            == 0
        ):

            if global_stop_requested(
                force_memory_check=True
            ):
                return False

        return True

    # --------------------------------------------------------
    # Material cache
    # --------------------------------------------------------

    def is_terminal_material(
        smiles: str,
    ) -> bool:

        if (
            smiles
            not in material_cache
        ):
            material_cache[
                smiles
            ] = bool(
                is_material(
                    smiles
                )
            )

        return (
            material_cache[
                smiles
            ]
        )

    # --------------------------------------------------------
    # Single-step reaction proposals
    # --------------------------------------------------------

    def get_reactions(
        product_smiles: str,
    ) -> List[
        Dict[str, Any]
    ]:
        """
        Get score-ranked structurally compatible RetroSim proposals.

        The low-level backend already performs chemical precursor-set
        deduplication.

        This layer additionally enforces the representation assumptions
        required by the current SynthesisRoute / branch pipeline:

            1. forward reaction template exists;
            2. exactly two precursor molecules;
            3. exactly one unambiguous broken product bond.
        """

        if (
            product_smiles
            in reaction_cache
        ):
            return (
                reaction_cache[
                    product_smiles
                ]
            )

        results = (
            retrosim_generate(
                datasub=datasub,
                product=product_smiles,
                timeout=(
                    retrosim_timeout
                ),
            )
        )

        valid = []
        seen = set()

        for result in results:

            template = (
                result.get(
                    "template"
                )
            )

            reactants = (
                result.get(
                    "reactants",
                    [],
                )
            )

            broken_bond = (
                result.get(
                    "broken_bond"
                )
            )

            if not template:
                continue

            # Current branch representation is intentionally restricted to
            # binary bond-disconnection reactions.
            if len(reactants) != 2:
                continue

            if broken_bond is None:
                continue

            precursors = (
                result.get(
                    "precursors"
                )
            )

            if not precursors:
                continue

            key = (
                precursors,
                template,
                tuple(
                    tuple(x)
                    for x
                    in broken_bond
                ),
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            valid.append(
                result
            )

        reaction_cache[
            product_smiles
        ] = valid

        return valid

    # --------------------------------------------------------
    # Adaptive reaction beam
    # --------------------------------------------------------

    def select_reactions(
        product_smiles: str,
        depth_left: int,
        is_root: bool = False,
    ) -> List[
        Dict[str, Any]
    ]:

        all_reactions = (
            get_reactions(
                product_smiles
            )
        )

        n_available = len(
            all_reactions
        )

        search_stats[
            "max_observed_branching"
        ] = max(
            search_stats[
                "max_observed_branching"
            ],
            n_available,
        )

        if is_root:
            search_stats[
                "root_reactions_available"
            ] = n_available

        limit = int(
            max_reactions_per_node
        )

        if (
            adaptive_search
            and max_depth > 0
        ):

            depth_from_root = (
                max_depth
                - depth_left
            )

            # Deeper nodes receive narrower reaction beams.
            if depth_from_root > 0:

                limit = max(
                    1,
                    int(
                        math.ceil(
                            limit
                            / (
                                depth_from_root
                                + 1
                            )
                        )
                    ),
                )

            pressure = (
                search_stats[
                    "expanded_nodes"
                ]
                / float(
                    max_total_expansions
                )
            )

            if pressure >= 0.80:

                limit = max(
                    1,
                    min(
                        limit,
                        2,
                    ),
                )

            elif pressure >= 0.60:

                limit = max(
                    1,
                    int(
                        math.ceil(
                            limit
                            / 2.0
                        )
                    ),
                )

        selected = (
            all_reactions[
                :limit
            ]
        )

        if (
            n_available
            > len(selected)
        ):

            search_stats[
                "reaction_nodes_pruned"
            ] += (
                n_available
                - len(selected)
            )

            if (
                adaptive_search
                and limit
                < max_reactions_per_node
            ):
                mark_truncated(
                    "adaptive_reaction_limit"
                )

            else:
                mark_truncated(
                    "max_reactions_per_node"
                )

        if is_root:

            search_stats[
                "root_reactions_selected"
            ] = len(
                selected
            )

        return selected

    # --------------------------------------------------------
    # Temporary search-tree representation
    # --------------------------------------------------------

    def material_node(
        smiles: str,
    ) -> Dict[str, Any]:

        return {
            "smiles":
                smiles,

            "is_material":
                True,
        }

    def reaction_node(
        product_smiles: str,
        reaction_data: Dict[str, Any],
        reactant_nodes: List[
            Dict[str, Any]
        ],
    ) -> Dict[str, Any]:

        return {
            "smiles":
                product_smiles,

            "product":
                product_smiles,

            "is_material":
                False,

            "reaction_data":
                reaction_data,

            "reactants":
                reactant_nodes,
        }

    # ========================================================
    # Search all complete routes
    # ========================================================

    def search_all(
        product_smiles: str,
        depth_left: int,
        path: set[str],
        is_root: bool = False,
    ) -> List[
        Dict[str, Any]
    ]:

        # Terminal material.
        if is_terminal_material(
            product_smiles
        ):
            return [
                material_node(
                    product_smiles
                )
            ]

        # No search depth remains.
        if depth_left <= 0:
            return []

        # Avoid cycles:
        #
        # A -> B -> A
        if (
            product_smiles
            in path
        ):
            return []

        if not begin_expansion():
            return []

        current_path = (
            path
            | {
                product_smiles
            }
        )

        complete_routes = []

        route_cap = (
            int(
                max_complete_routes
            )
            if is_root
            else int(
                max_routes_per_node
            )
        )

        reactions = (
            select_reactions(
                product_smiles,
                depth_left,
                is_root=is_root,
            )
        )

        for reaction_data in reactions:

            if global_stop_requested():
                break

            search_stats[
                "reaction_nodes_considered"
            ] += 1

            reactant_infos = (
                reaction_data[
                    "reactants"
                ]
            )

            reactant_route_options = []

            reaction_is_valid = True

            # Each of the two precursors must independently have at least one
            # complete path to terminal materials.
            for reactant_info in (
                reactant_infos
            ):

                reactant = (
                    reactant_info[
                        "smiles"
                    ]
                )

                if is_terminal_material(
                    reactant
                ):

                    options = [
                        material_node(
                            reactant
                        )
                    ]

                else:

                    child_routes = (
                        search_all(
                            product_smiles=(
                                reactant
                            ),
                            depth_left=(
                                depth_left
                                - 1
                            ),
                            path=(
                                current_path
                            ),
                            is_root=False,
                        )
                    )

                    if not child_routes:

                        reaction_is_valid = (
                            False
                        )

                        break

                    if (
                        len(child_routes)
                        > max_routes_per_node
                    ):

                        child_routes = (
                            child_routes[
                                :max_routes_per_node
                            ]
                        )

                        search_stats[
                            "route_lists_truncated"
                        ] += 1

                        mark_truncated(
                            "max_routes_per_node"
                        )

                    options = (
                        child_routes
                    )

                reactant_route_options.append(
                    options
                )

            if not reaction_is_valid:
                continue

            combination_count = 0

            # Combine the complete route choices for precursor A and B.
            for route_combination in (
                cartesian_product(
                    *reactant_route_options
                )
            ):

                if (
                    combination_count
                    >= max_combinations_per_reaction
                ):

                    mark_truncated(
                        "max_combinations_per_reaction"
                    )

                    break

                if (
                    len(complete_routes)
                    >= route_cap
                ):

                    search_stats[
                        "route_lists_truncated"
                    ] += 1

                    mark_truncated(
                        "max_complete_routes"
                        if is_root
                        else "max_routes_per_node"
                    )

                    break

                # Cartesian products can be the fastest-growing part of the
                # search tree, so periodically check RSS here too.
                if (
                    combination_count > 0
                    and
                    combination_count
                    % memory_check_interval
                    == 0
                ):

                    if global_stop_requested(
                        force_memory_check=True
                    ):
                        break

                combination_count += 1

                search_stats[
                    "combination_attempts"
                ] += 1

                complete_routes.append(
                    reaction_node(
                        product_smiles=(
                            product_smiles
                        ),
                        reaction_data=(
                            reaction_data
                        ),
                        reactant_nodes=list(
                            route_combination
                        ),
                    )
                )

                search_stats[
                    "generated_route_trees"
                ] += 1

            if (
                len(complete_routes)
                >= route_cap
            ):
                break

            if global_stop_requested():
                break

        search_stats[
            "max_observed_routes_at_node"
        ] = max(
            search_stats[
                "max_observed_routes_at_node"
            ],
            len(
                complete_routes
            ),
        )

        return complete_routes

    # ========================================================
    # Search first complete route
    # ========================================================

    def search_first(
        product_smiles: str,
        depth_left: int,
        path: set[str],
        is_root: bool = False,
    ) -> Optional[
        Dict[str, Any]
    ]:

        if is_terminal_material(
            product_smiles
        ):
            return material_node(
                product_smiles
            )

        if depth_left <= 0:
            return None

        if (
            product_smiles
            in path
        ):
            return None

        if not begin_expansion():
            return None

        current_path = (
            path
            | {
                product_smiles
            }
        )

        for reaction_data in (
            select_reactions(
                product_smiles,
                depth_left,
                is_root=is_root,
            )
        ):

            if global_stop_requested():
                return None

            search_stats[
                "reaction_nodes_considered"
            ] += 1

            reactant_nodes = []
            reaction_is_valid = True

            for reactant_info in (
                reaction_data[
                    "reactants"
                ]
            ):

                reactant = (
                    reactant_info[
                        "smiles"
                    ]
                )

                if is_terminal_material(
                    reactant
                ):

                    child_route = (
                        material_node(
                            reactant
                        )
                    )

                else:

                    child_route = (
                        search_first(
                            product_smiles=(
                                reactant
                            ),
                            depth_left=(
                                depth_left
                                - 1
                            ),
                            path=(
                                current_path
                            ),
                            is_root=False,
                        )
                    )

                    if child_route is None:

                        reaction_is_valid = (
                            False
                        )

                        break

                reactant_nodes.append(
                    child_route
                )

            if reaction_is_valid:

                search_stats[
                    "generated_route_trees"
                ] += 1

                return reaction_node(
                    product_smiles=(
                        product_smiles
                    ),
                    reaction_data=(
                        reaction_data
                    ),
                    reactant_nodes=(
                        reactant_nodes
                    ),
                )

        return None

    # ========================================================
    # Execute search
    # ========================================================

    if mode == "all":

        trees = search_all(
            product_smiles=(
                target_smiles
            ),
            depth_left=(
                max_depth
            ),
            path=set(),
            is_root=True,
        )

        route_result = []

        for tree in trees:

            route = (
                tree_to_synthesis_route(
                    tree,
                    root_mol=root_mol,
                )
            )

            if route is not None:
                route_result.append(
                    route
                )

    else:

        tree = search_first(
            product_smiles=(
                target_smiles
            ),
            depth_left=(
                max_depth
            ),
            path=set(),
            is_root=True,
        )

        if tree is None:

            route_result = None

        else:

            route_result = (
                tree_to_synthesis_route(
                    tree,
                    root_mol=root_mol,
                )
            )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    final_rss = (
        update_rss()
    )

    search_stats[
        "final_rss_mb"
    ] = final_rss

    search_stats[
        "elapsed_seconds"
    ] = (
        time.monotonic()
        - search_start
    )

    if mode == "all":

        search_stats[
            "returned_routes"
        ] = len(
            route_result
        )

    else:

        search_stats[
            "returned_routes"
        ] = (
            0
            if route_result is None
            else 1
        )

    if return_search_stats:

        return (
            route_result,
            search_stats,
        )

    return route_result


# ============================================================
# Route persistence
# ============================================================

def save_routes(
    routes: List[
        SynthesisRoute
    ],
    output_dir: str | Path,
) -> List[str]:
    """
    Save synthesis routes as:

        route_0000.json
        route_0001.json
        ...

    Existing route_*.json files in the same ligand directory are removed
    first to avoid stale results from a previous run.
    """

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for old_file in (
        output_dir.glob(
            "route_*.json"
        )
    ):
        old_file.unlink(
            missing_ok=True
        )

    paths = []

    for index, route in (
        enumerate(routes)
    ):

        if not isinstance(
            route,
            SynthesisRoute,
        ):
            raise TypeError(
                "save_routes expects "
                "SynthesisRoute objects."
            )

        path = (
            output_dir
            / f"route_{index:04d}.json"
        )

        route.save(
            path
        )

        paths.append(
            str(path)
        )

    return paths


# ============================================================
# Public API
# ============================================================

__all__ = [
    "DEFAULT_RETROSIM_DATA_DIR",
    "DEFAULT_FP_FILE",
    "DEFAULT_DATASUB_FILE",
    "prepare_retro_sim",
    "retrosim_generate",
    "mapped_to_plain_index_map",
    "tree_to_synthesis_route",
    "retrosynthesis",
    "save_routes",
]