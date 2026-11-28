from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from rdkit import Chem

from .edit_api import (
    apply_extension,
    apply_removal,
    apply_replacement,
)
from .extension_candidates import (
    ExtensionCandidateIndex,
)
from .replacement_candidates import (
    ReplacementCandidateIndex,
)
from .route import SynthesisRoute
from .route_edit import (
    EditDirection,
    locate_removal_nodes,
    locate_replacement_nodes,
)
from .site_sampling import (
    EditSiteSupport,
    build_edit_site_support,
    sample_edit_sites,
)


def _canonical_smiles(
    mol: Chem.Mol,
) -> str:
    return Chem.MolToSmiles(
        mol,
        canonical=True,
        isomericSmiles=True,
    )


def _stable_seed(
    global_seed: int,
    value: str,
) -> int:
    digest = hashlib.sha256(
        (
            f"{int(global_seed)}|{value}"
        ).encode(
            "utf-8"
        )
    ).hexdigest()

    return int(
        digest[:16],
        16,
    )


def _stable_edit_id(
    *,
    source_route_rel: str,
    direction: EditDirection,
    site_atom_indices: Sequence[int],
    edited_root_smiles: str,
) -> str:
    payload = {
        "source_route":
            str(
                source_route_rel
            ),
        "direction":
            direction.value,
        "site_atom_indices":
            [
                int(x)
                for x in site_atom_indices
            ],
        "edited_root_smiles":
            str(
                edited_root_smiles
            ),
    }

    raw = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(
            ",",
            ":",
        ),
    )

    digest = hashlib.sha256(
        raw.encode(
            "utf-8"
        )
    ).hexdigest()

    return (
        "ED_"
        + digest[:24]
    )


@dataclass(frozen=True)
class EditDatasetConfig:
    sites_per_route: int = 4

    max_outputs_per_direction: int = 4

    # REMOVAL
    removal_max_products_per_reaction: int = 4
    removal_max_variants_per_node: int = 8

    # REPLACEMENT
    replacement_top_k_roots: int = 50
    replacement_max_candidates_per_leaf: int = 10
    replacement_branches_per_root: int = 1
    replacement_min_similarity: float = 0.10
    replacement_max_heavy_atom_delta: int | None = 8
    replacement_max_reaction_steps: int | None = 3
    replacement_max_leaves_per_site: int = 2
    replacement_max_products_per_reaction: int = 4
    replacement_max_variants_per_leaf: int = 8

    # EXTENSION
    extension_max_templates: int = 30
    extension_max_branch_root_matches_per_template: int = 50
    extension_max_candidates_per_site: int = 20
    extension_max_reaction_steps: int | None = 3
    extension_max_products: int = 8

    seed: int = 42


@dataclass
class GeneratedEdit:
    edit_id: str
    source_route_path: str
    output_dir: str
    route_path: str
    metadata_path: str
    direction: str
    site_atom_indices: Tuple[int, ...]
    source_root_smiles: str
    edited_root_smiles: str
    branch_uid: str | None


class EditDatasetGenerator:
    """
    Deterministic serial generator for route-aware molecular edits.

    This is intentionally the first production layer, not yet the final
    parallel/resume implementation.  Its job is to freeze dataset semantics:

        source SynthesisRoute
          -> sample root atom sites
          -> REMOVAL / REPLACEMENT / EXTENSION
          -> UnifiedEditResult
          -> deduplicate by edited root chemistry
          -> save route.json + metadata.json

    The source route itself is never mutated.
    """

    def __init__(
        self,
        *,
        route_root: str | Path,
        branch_library_dir: str | Path,
        output_root: str | Path,
        config: EditDatasetConfig | None = None,
        extension_template_route_limit: int | None = None,
    ) -> None:

        self.route_root = (
            Path(route_root)
            .expanduser()
            .resolve()
        )

        self.branch_library_dir = (
            Path(branch_library_dir)
            .expanduser()
            .resolve()
        )

        self.output_root = (
            Path(output_root)
            .expanduser()
            .resolve()
        )

        self.config = (
            config
            if config is not None
            else EditDatasetConfig()
        )

        self.replacement_index = (
            ReplacementCandidateIndex(
                self.branch_library_dir
            )
        )

        self.extension_index = (
            ExtensionCandidateIndex(
                self.route_root,
                self.branch_library_dir,
                max_route_files=(
                    extension_template_route_limit
                ),
            )
        )

    # --------------------------------------------------------
    # Site sampling
    # --------------------------------------------------------

    def build_site_support(
        self,
        route: SynthesisRoute,
        *,
        directions: Sequence[
            EditDirection | str
        ],
    ) -> Tuple[
        EditSiteSupport,
        ...
    ]:
        return build_edit_site_support(
            route,
            extension_index=(
                self.extension_index
            ),
            requested_directions=(
                directions
            ),
        )

    def sample_sites(
        self,
        route: SynthesisRoute,
        source_route_rel: str,
        *,
        directions: Sequence[
            EditDirection | str
        ],
    ) -> Tuple[
        EditSiteSupport,
        ...
    ]:
        supports = (
            self.build_site_support(
                route,
                directions=directions,
            )
        )

        return sample_edit_sites(
            supports,
            n_sites=(
                self.config
                .sites_per_route
            ),
            requested_directions=(
                directions
            ),
            seed=(
                self.config.seed
            ),
            route_key=(
                source_route_rel
            ),
        )

    # --------------------------------------------------------
    # Direction-specific generation
    # --------------------------------------------------------

    def _generate_removal(
        self,
        route: SynthesisRoute,
        atom_idx: int,
    ):
        if not locate_removal_nodes(
            route,
            [
                atom_idx
            ],
        ):
            return []

        try:
            return apply_removal(
                route,
                [
                    atom_idx
                ],
                max_products_per_reaction=(
                    self.config
                    .removal_max_products_per_reaction
                ),
                max_variants_per_node=(
                    self.config
                    .removal_max_variants_per_node
                ),
                require_valid=True,
            )
        except Exception:
            return []

    def _generate_replacement(
        self,
        route: SynthesisRoute,
        atom_idx: int,
    ):
        leaf_ids = list(
            dict.fromkeys(
                locate_replacement_nodes(
                    route,
                    [
                        atom_idx
                    ],
                )
            )
        )

        leaf_ids = [
            leaf_id
            for leaf_id in leaf_ids
            if (
                leaf_id
                != route.get_root_id()
            )
        ]

        leaf_ids = leaf_ids[
            :
            self.config
            .replacement_max_leaves_per_site
        ]

        outputs = []

        for leaf_id in leaf_ids:

            leaf = (
                route.get_node_by_id(
                    leaf_id
                )
            )

            target_smiles = (
                leaf.smi
                or _canonical_smiles(
                    leaf.mol
                )
            )

            try:
                candidates = (
                    self
                    .replacement_index
                    .select_branches(
                        target_smiles,
                        top_k_roots=(
                            self.config
                            .replacement_top_k_roots
                        ),
                        branches_per_root=(
                            self.config
                            .replacement_branches_per_root
                        ),
                        max_candidates=(
                            self.config
                            .replacement_max_candidates_per_leaf
                        ),
                        min_similarity=(
                            self.config
                            .replacement_min_similarity
                        ),
                        max_heavy_atom_delta=(
                            self.config
                            .replacement_max_heavy_atom_delta
                        ),
                        max_reaction_steps=(
                            self.config
                            .replacement_max_reaction_steps
                        ),
                    )
                )

            except Exception:
                continue

            for candidate in candidates:

                try:
                    branch = (
                        self
                        .replacement_index
                        .library
                        .load_branch(
                            candidate
                            .branch_uid
                        )
                    )

                    branch_results = (
                        apply_replacement(
                            route,
                            [
                                atom_idx
                            ],
                            branch,
                            branch_uid=(
                                candidate
                                .branch_uid
                            ),
                            replacement_leaf_node_ids=[
                                leaf_id
                            ],
                            max_products_per_reaction=(
                                self.config
                                .replacement_max_products_per_reaction
                            ),
                            max_variants_per_leaf=(
                                self.config
                                .replacement_max_variants_per_leaf
                            ),
                            require_valid=True,
                        )
                    )

                except Exception:
                    continue

                for result in (
                    branch_results
                ):
                    result.operation_metadata.update(
                        {
                            "candidate_similarity":
                                float(
                                    candidate
                                    .similarity
                                ),
                            "candidate_branch_root_smiles":
                                candidate
                                .canonical_root_smiles,
                            "candidate_branch_reaction_steps":
                                int(
                                    candidate
                                    .reaction_steps
                                ),
                            "candidate_branch_occurrences":
                                int(
                                    candidate
                                    .n_occurrences
                                ),
                        }
                    )

                    outputs.append(
                        result
                    )

                if len(outputs) >= (
                    self.config
                    .max_outputs_per_direction
                ):
                    return outputs[
                        :
                        self.config
                        .max_outputs_per_direction
                    ]

        return outputs[
            :
            self.config
            .max_outputs_per_direction
        ]

    def _generate_extension(
        self,
        route: SynthesisRoute,
        atom_idx: int,
    ):

        try:
            candidates = (
                self
                .extension_index
                .select(
                    route.get_root_mol(),
                    [
                        atom_idx
                    ],
                    max_templates=(
                        self.config
                        .extension_max_templates
                    ),
                    max_branch_root_matches_per_template=(
                        self.config
                        .extension_max_branch_root_matches_per_template
                    ),
                    branches_per_root=1,
                    max_candidates=(
                        self.config
                        .extension_max_candidates_per_site
                    ),
                    max_reaction_steps=(
                        self.config
                        .extension_max_reaction_steps
                    ),
                )
            )

        except Exception:
            return []

        outputs = []

        for candidate in candidates:

            try:
                branch = (
                    self
                    .extension_index
                    .library
                    .load_branch(
                        candidate
                        .branch_uid
                    )
                )

                candidate_results = (
                    apply_extension(
                        route,
                        [
                            atom_idx
                        ],
                        branch,
                        candidate.template,
                        branch_uid=(
                            candidate
                            .branch_uid
                        ),
                        max_products=(
                            self.config
                            .extension_max_products
                        ),
                        require_valid=True,
                        require_growth=True,
                    )
                )

            except Exception:
                continue

            for result in (
                candidate_results
            ):
                result.operation_metadata.update(
                    {
                        "candidate_template_frequency":
                            int(
                                candidate
                                .template_frequency
                            ),
                        "candidate_source_reactant_slot":
                            int(
                                candidate
                                .source_reactant_slot
                            ),
                        "candidate_branch_root_smiles":
                            candidate
                            .branch_root_smiles,
                        "candidate_branch_reaction_steps":
                            int(
                                candidate
                                .branch_reaction_steps
                            ),
                        "candidate_branch_occurrences":
                            int(
                                candidate
                                .branch_n_occurrences
                            ),
                    }
                )

                outputs.append(
                    result
                )

            if len(outputs) >= (
                self.config
                .max_outputs_per_direction
            ):
                break

        return outputs[
            :
            self.config
            .max_outputs_per_direction
        ]

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    def _save_result(
        self,
        *,
        result,
        source_route_path: Path,
        source_route_rel: str,
        source_root_smiles: str,
    ) -> GeneratedEdit:

        edited_root_smiles = (
            _canonical_smiles(
                result
                .route
                .get_root_mol()
            )
        )

        edit_id = (
            _stable_edit_id(
                source_route_rel=(
                    source_route_rel
                ),
                direction=(
                    result.direction
                ),
                site_atom_indices=(
                    result
                    .site
                    .root_atom_indices
                ),
                edited_root_smiles=(
                    edited_root_smiles
                ),
            )
        )

        pdb_id = (
            source_route_path
            .parent
            .name
        )

        route_stem = (
            source_route_path
            .stem
        )

        edit_dir = (
            self.output_root
            / pdb_id
            / route_stem
            / edit_id
        )

        edit_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        route_path = (
            edit_dir
            / "route.json"
        )

        metadata_path = (
            edit_dir
            / "metadata.json"
        )

        result.route.save(
            route_path
        )

        metadata = (
            result
            .to_metadata_dict()
        )

        metadata.update(
            {
                "edit_id":
                    edit_id,
                "source_route":
                    str(
                        source_route_path
                    ),
                "source_route_rel":
                    str(
                        source_route_rel
                    ),
                "source_pdb_id":
                    str(
                        pdb_id
                    ),
                "source_route_name":
                    str(
                        route_stem
                    ),
                "source_root_smiles":
                    str(
                        source_root_smiles
                    ),
                "edited_root_smiles":
                    str(
                        edited_root_smiles
                    ),
                "route_file":
                    "route.json",
            }
        )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        return GeneratedEdit(
            edit_id=edit_id,
            source_route_path=(
                str(
                    source_route_path
                )
            ),
            output_dir=str(
                edit_dir
            ),
            route_path=str(
                route_path
            ),
            metadata_path=str(
                metadata_path
            ),
            direction=(
                result.direction.value
            ),
            site_atom_indices=(
                result
                .site
                .root_atom_indices
            ),
            source_root_smiles=(
                source_root_smiles
            ),
            edited_root_smiles=(
                edited_root_smiles
            ),
            branch_uid=(
                result.branch_uid
            ),
        )

    # --------------------------------------------------------
    # Public route-level generation
    # --------------------------------------------------------

    def generate_route(
        self,
        source_route_path: str | Path,
        *,
        directions: Sequence[
            EditDirection | str
        ] = (
            EditDirection.REMOVAL,
            EditDirection.REPLACEMENT,
            EditDirection.EXTENSION,
        ),
        save: bool = True,
    ) -> List[
        GeneratedEdit
    ]:

        source_route_path = (
            Path(
                source_route_path
            )
            .expanduser()
            .resolve()
        )

        try:
            source_route_rel = str(
                source_route_path
                .relative_to(
                    self.route_root
                )
            )
        except ValueError:
            source_route_rel = str(
                source_route_path
            )

        route = (
            SynthesisRoute.load(
                source_route_path
            )
        )

        route.validate_topology(
            validate_atom_map=True
        )

        source_root_smiles = (
            _canonical_smiles(
                route.get_root_mol()
            )
        )

        directions = tuple(
            EditDirection(
                direction
            )
            for direction
            in directions
        )

        sites = self.sample_sites(
            route,
            source_route_rel,
            directions=(
                directions
            ),
        )

        generated = []

        # Per-source-route quotas. Step 6A effectively applied this cap at
        # each site; from Step 6B onward the name means what it says:
        # at most N saved outputs of each direction for one source route.
        direction_counts = {
            direction: 0
            for direction in directions
        }

        # Same edited ligand from the same source route is retained only once,
        # regardless of how many candidate branches/templates produced it.
        seen_edited_root_smiles = set()

        for site_support in sites:

            atom_idx = int(
                site_support.atom_idx
            )

            supported_directions = set(
                site_support.directions
            )

            for direction in directions:

                if (
                    direction
                    not in supported_directions
                ):
                    continue

                if (
                    direction_counts[
                        direction
                    ]
                    >= self.config
                    .max_outputs_per_direction
                ):
                    continue

                if (
                    direction
                    == EditDirection.REMOVAL
                ):
                    results = (
                        self
                        ._generate_removal(
                            route,
                            atom_idx,
                        )
                    )

                elif (
                    direction
                    == EditDirection.REPLACEMENT
                ):
                    results = (
                        self
                        ._generate_replacement(
                            route,
                            atom_idx,
                        )
                    )

                elif (
                    direction
                    == EditDirection.EXTENSION
                ):
                    results = (
                        self
                        ._generate_extension(
                            route,
                            atom_idx,
                        )
                    )

                else:
                    raise ValueError(
                        f"Unsupported direction: {direction}"
                    )

                # Deterministic chemistry-level dedup.
                results = sorted(
                    results,
                    key=lambda result: (
                        _canonical_smiles(
                            result
                            .route
                            .get_root_mol()
                        ),
                        result.branch_uid
                        or "",
                    ),
                )

                remaining_direction_quota = (
                    self.config
                    .max_outputs_per_direction
                    - direction_counts[
                        direction
                    ]
                )

                if (
                    remaining_direction_quota
                    <= 0
                ):
                    continue

                kept_this_direction = 0

                for result in results:

                    result.operation_metadata.update(
                        {
                            "site_support":
                                site_support
                                .to_dict(),
                        }
                    )

                    edited_root_smiles = (
                        _canonical_smiles(
                            result
                            .route
                            .get_root_mol()
                        )
                    )

                    if (
                        edited_root_smiles
                        in seen_edited_root_smiles
                    ):
                        continue

                    seen_edited_root_smiles.add(
                        edited_root_smiles
                    )

                    if save:
                        generated.append(
                            self._save_result(
                                result=result,
                                source_route_path=(
                                    source_route_path
                                ),
                                source_route_rel=(
                                    source_route_rel
                                ),
                                source_root_smiles=(
                                    source_root_smiles
                                ),
                            )
                        )

                    else:
                        # Keep a lightweight in-memory record while still
                        # exercising the entire edit pipeline.
                        generated.append(
                            GeneratedEdit(
                                edit_id=(
                                    _stable_edit_id(
                                        source_route_rel=(
                                            source_route_rel
                                        ),
                                        direction=(
                                            result.direction
                                        ),
                                        site_atom_indices=(
                                            result
                                            .site
                                            .root_atom_indices
                                        ),
                                        edited_root_smiles=(
                                            edited_root_smiles
                                        ),
                                    )
                                ),
                                source_route_path=(
                                    str(
                                        source_route_path
                                    )
                                ),
                                output_dir="",
                                route_path="",
                                metadata_path="",
                                direction=(
                                    result
                                    .direction
                                    .value
                                ),
                                site_atom_indices=(
                                    result
                                    .site
                                    .root_atom_indices
                                ),
                                source_root_smiles=(
                                    source_root_smiles
                                ),
                                edited_root_smiles=(
                                    edited_root_smiles
                                ),
                                branch_uid=(
                                    result
                                    .branch_uid
                                ),
                            )
                        )

                    kept_this_direction += 1

                    direction_counts[
                        direction
                    ] += 1

                    if (
                        kept_this_direction
                        >= remaining_direction_quota
                    ):
                        break

        return generated


__all__ = [
    "EditDatasetConfig",
    "GeneratedEdit",
    "EditDatasetGenerator",
]
