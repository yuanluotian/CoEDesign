from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from rdkit import Chem
from rdkit.Chem import rdChemReactions, rdSubstructLibrary

from .branch_library import BranchLibrary
from .route import SynthesisRoute


@dataclass(frozen=True)
class ExtensionTemplateRecord:
    template: str
    frequency: int
    reactant0_smarts: str
    reactant1_smarts: str


@dataclass(frozen=True)
class ExtensionCandidate:
    template: str
    template_frequency: int
    source_reactant_slot: int

    branch_uid: str
    branch_root_smiles: str
    branch_reaction_steps: int
    branch_is_leaf_only: bool
    branch_n_occurrences: int
    branch_rank_within_root: int


class ExtensionCandidateIndex:
    """
    Chemically filtered candidate generator for EXTENSION.

    Search strategy
    ---------------
    1. Build a catalog of observed 2-reactant forward templates from current
       processed synthesis routes.
    2. For a selected atom site on the current ligand root, keep only template
       reactant slots that substructure-match the source molecule at that site.
    3. Use the complementary reactant SMARTS to substructure-search the
       branch-library root molecules.
    4. Return concrete (template, branch_uid) pairs.
    5. `extend_at_site()` remains the final exact execution / site-anchor
       filter.

    This is intentionally more constrained than:
        random reaction template x random branch.
    """

    def __init__(
        self,
        route_root: str | Path,
        library_dir: str | Path,
        *,
        max_route_files: int | None = None,
        use_chirality: bool = False,
    ) -> None:

        self.route_root = (
            Path(route_root)
            .expanduser()
            .resolve()
        )

        self.library = BranchLibrary(
            library_dir
        )

        self.use_chirality = bool(
            use_chirality
        )

        self.template_records = (
            self._build_template_catalog(
                max_route_files=(
                    max_route_files
                )
            )
        )

        (
            self._branch_root_smiles,
            self._branch_root_library,
        ) = self._build_branch_root_library()

        if not self.template_records:
            raise RuntimeError(
                "No usable binary forward templates "
                "were found in processed routes."
            )

        if not self._branch_root_smiles:
            raise RuntimeError(
                "No saved branch-library roots were found."
            )

    # --------------------------------------------------------
    # Template catalog
    # --------------------------------------------------------

    def _discover_route_files(
        self,
    ) -> List[Path]:
        return sorted(
            self.route_root.glob(
                "*/route_*.json"
            )
        )

    def _build_template_catalog(
        self,
        *,
        max_route_files: int | None,
    ) -> Tuple[
        ExtensionTemplateRecord,
        ...
    ]:

        route_files = (
            self._discover_route_files()
        )

        if (
            max_route_files
            is not None
        ):
            route_files = route_files[
                :int(max_route_files)
            ]

        counts = Counter()

        for route_path in route_files:
            try:
                route = (
                    SynthesisRoute.load(
                        route_path
                    )
                )
            except Exception:
                continue

            for rxn_node in (
                route.iter_rxn_nodes()
            ):
                template = (
                    rxn_node.tpl
                )

                if not template:
                    continue

                counts[
                    str(template)
                ] += 1

        records = []

        for template, frequency in (
            counts.items()
        ):
            try:
                rxn = (
                    rdChemReactions
                    .ReactionFromSmarts(
                        template
                    )
                )

                if rxn is None:
                    continue

                rxn.Initialize()

                if (
                    rxn.GetNumReactantTemplates()
                    != 2
                ):
                    continue

                if (
                    rxn.GetNumProductTemplates()
                    < 1
                ):
                    continue

                reactant0 = (
                    rxn.GetReactantTemplate(
                        0
                    )
                )

                reactant1 = (
                    rxn.GetReactantTemplate(
                        1
                    )
                )

                records.append(
                    ExtensionTemplateRecord(
                        template=template,
                        frequency=int(
                            frequency
                        ),
                        reactant0_smarts=(
                            Chem.MolToSmarts(
                                reactant0
                            )
                        ),
                        reactant1_smarts=(
                            Chem.MolToSmarts(
                                reactant1
                            )
                        ),
                    )
                )

            except Exception:
                continue

        records.sort(
            key=lambda record: (
                -record.frequency,
                record.template,
            )
        )

        return tuple(records)

    # --------------------------------------------------------
    # Branch root index
    # --------------------------------------------------------

    def _connect(
        self,
    ) -> sqlite3.Connection:
        return sqlite3.connect(
            str(
                self.library.database_path
            )
        )

    def _build_branch_root_library(
        self,
    ):
        with self._connect() as conn:
            rows = list(
                conn.execute(
                    """
                    SELECT DISTINCT
                        canonical_root_smiles
                    FROM selected_branches
                    WHERE save_status = 'saved'
                    ORDER BY canonical_root_smiles ASC
                    """
                )
            )

        root_smiles = []
        library = (
            rdSubstructLibrary
            .SubstructLibrary()
        )

        for (
            canonical_root_smiles,
        ) in rows:
            mol = Chem.MolFromSmiles(
                canonical_root_smiles
            )

            if mol is None:
                continue

            library.AddMol(
                mol
            )

            root_smiles.append(
                str(
                    canonical_root_smiles
                )
            )

        return (
            tuple(root_smiles),
            library,
        )

    # --------------------------------------------------------
    # Source-site template matching
    # --------------------------------------------------------

    @staticmethod
    def _cross_reactant_center_maps(
        rxn,
    ) -> Dict[int, Tuple[int, ...]] | None:
        """
        Identify the atom-map number at the NEW bond endpoint for each
        reactant slot.

        EXTENSION requires exactly one bond connecting atoms that originate
        from different reactants.  Templates with no such bond or multiple
        cross-reactant bonds are not useful for the current binary-extension
        semantics.
        """

        map_to_slots: Dict[
            int,
            set,
        ] = {}

        for slot in range(
            rxn.GetNumReactantTemplates()
        ):
            reactant = (
                rxn.GetReactantTemplate(
                    slot
                )
            )

            for atom in (
                reactant.GetAtoms()
            ):
                map_num = int(
                    atom.GetAtomMapNum()
                )

                if map_num <= 0:
                    continue

                map_to_slots.setdefault(
                    map_num,
                    set(),
                ).add(
                    int(slot)
                )

        cross_bonds = []

        for product_idx in range(
            rxn.GetNumProductTemplates()
        ):
            product = (
                rxn.GetProductTemplate(
                    product_idx
                )
            )

            for bond in (
                product.GetBonds()
            ):
                begin_map = int(
                    bond
                    .GetBeginAtom()
                    .GetAtomMapNum()
                )

                end_map = int(
                    bond
                    .GetEndAtom()
                    .GetAtomMapNum()
                )

                if (
                    begin_map <= 0
                    or end_map <= 0
                ):
                    continue

                begin_slots = (
                    map_to_slots.get(
                        begin_map,
                        set(),
                    )
                )

                end_slots = (
                    map_to_slots.get(
                        end_map,
                        set(),
                    )
                )

                pairs = []

                for begin_slot in (
                    begin_slots
                ):
                    for end_slot in (
                        end_slots
                    ):
                        if (
                            begin_slot
                            == end_slot
                        ):
                            continue

                        pairs.append(
                            (
                                int(begin_slot),
                                int(begin_map),
                                int(end_slot),
                                int(end_map),
                            )
                        )

                for pair in pairs:
                    reverse = (
                        pair[2],
                        pair[3],
                        pair[0],
                        pair[1],
                    )

                    if (
                        pair not in cross_bonds
                        and reverse not in cross_bonds
                    ):
                        cross_bonds.append(
                            pair
                        )

        if len(cross_bonds) != 1:
            return None

        (
            slot_a,
            map_a,
            slot_b,
            map_b,
        ) = cross_bonds[0]

        return {
            int(slot_a): (
                int(map_a),
            ),
            int(slot_b): (
                int(map_b),
            ),
        }

    def _source_slot_matches_site(
        self,
        source_mol: Chem.Mol,
        query: Chem.Mol,
        selected_atom_indices: Sequence[int],
        *,
        reaction_center_maps: Sequence[int],
        require_all_selected: bool,
    ) -> bool:
        """
        Require the selected source atom to correspond to the actual
        cross-reactant reaction-center atom in the template.

        The previous implementation only required the selected atom to occur
        anywhere inside the reactant SMARTS match.  For a pattern such as

            C-C-O-[C:1]

        selecting one of the C-C-O context atoms could therefore pass
        candidate generation even though the new bond is formed at [C:1].
        `extend_at_site()` would correctly reject it later, producing avoidable
        zero-output attempts.
        """

        selected = {
            int(x)
            for x in selected_atom_indices
        }

        if not selected:
            return False

        center_maps = {
            int(x)
            for x in reaction_center_maps
        }

        if not center_maps:
            return False

        center_query_indices = [
            atom.GetIdx()
            for atom in query.GetAtoms()
            if int(
                atom.GetAtomMapNum()
            ) in center_maps
        ]

        if not center_query_indices:
            return False

        matches = (
            source_mol.GetSubstructMatches(
                query,
                useChirality=(
                    self.use_chirality
                ),
                uniquify=True,
            )
        )

        for match in matches:
            matched_center_atoms = {
                int(
                    match[
                        query_atom_idx
                    ]
                )
                for query_atom_idx
                in center_query_indices
            }

            if require_all_selected:
                if selected.issubset(
                    matched_center_atoms
                ):
                    return True
            else:
                if selected & (
                    matched_center_atoms
                ):
                    return True

        return False

    def find_reaction_center_sites(
        self,
        source_mol: Chem.Mol,
    ) -> Dict[int, int]:
        """
        Return root atom_idx -> number of observed binary forward templates
        whose SOURCE-side cross-reactant reaction center can match that atom.

        This scans each template against the molecule once and is intended for
        route-level site sampling. Branch-library retrieval is deferred until
        after a site is selected.
        """

        site_counts: Dict[int, int] = {}

        for record in self.template_records:
            try:
                rxn = (
                    rdChemReactions
                    .ReactionFromSmarts(
                        record.template
                    )
                )

                if rxn is None:
                    continue

                center_maps_by_slot = (
                    self._cross_reactant_center_maps(
                        rxn
                    )
                )

                if center_maps_by_slot is None:
                    continue

                matched_site_atoms = set()

                for source_slot in (0, 1):
                    source_query = (
                        rxn.GetReactantTemplate(
                            source_slot
                        )
                    )

                    center_maps = set(
                        int(x)
                        for x in (
                            center_maps_by_slot.get(
                                int(source_slot),
                                (),
                            )
                        )
                    )

                    if not center_maps:
                        continue

                    center_query_indices = [
                        atom.GetIdx()
                        for atom
                        in source_query.GetAtoms()
                        if int(
                            atom.GetAtomMapNum()
                        ) in center_maps
                    ]

                    if not center_query_indices:
                        continue

                    matches = (
                        source_mol
                        .GetSubstructMatches(
                            source_query,
                            useChirality=(
                                self.use_chirality
                            ),
                            uniquify=True,
                        )
                    )

                    for match in matches:
                        for query_atom_idx in (
                            center_query_indices
                        ):
                            matched_site_atoms.add(
                                int(
                                    match[
                                        query_atom_idx
                                    ]
                                )
                            )

                for atom_idx in matched_site_atoms:
                    site_counts[
                        atom_idx
                    ] = (
                        site_counts.get(
                            atom_idx,
                            0,
                        )
                        + 1
                    )

            except Exception:
                continue

        return site_counts

    def find_site_templates(
        self,
        source_mol: Chem.Mol,
        selected_atom_indices: Sequence[int],
        *,
        max_templates: int = 100,
        require_all_selected: bool = False,
    ) -> List[
        Tuple[
            ExtensionTemplateRecord,
            int,
            Chem.Mol,
        ]
    ]:
        """
        Return:
            (template_record, source_slot, complementary_branch_query)
        """

        if max_templates < 1:
            return []

        results = []

        for record in (
            self.template_records
        ):
            rxn = (
                rdChemReactions
                .ReactionFromSmarts(
                    record.template
                )
            )

            if rxn is None:
                continue

            center_maps_by_slot = (
                self._cross_reactant_center_maps(
                    rxn
                )
            )

            if center_maps_by_slot is None:
                continue

            for source_slot in (
                0,
                1,
            ):
                source_query = (
                    rxn.GetReactantTemplate(
                        source_slot
                    )
                )

                reaction_center_maps = (
                    center_maps_by_slot.get(
                        int(source_slot),
                        (),
                    )
                )

                if not (
                    self._source_slot_matches_site(
                        source_mol,
                        source_query,
                        selected_atom_indices,
                        reaction_center_maps=(
                            reaction_center_maps
                        ),
                        require_all_selected=(
                            require_all_selected
                        ),
                    )
                ):
                    continue

                branch_slot = (
                    1 - source_slot
                )

                branch_query = (
                    Chem.Mol(
                        rxn.GetReactantTemplate(
                            branch_slot
                        )
                    )
                )

                results.append(
                    (
                        record,
                        source_slot,
                        branch_query,
                    )
                )

                if len(results) >= (
                    max_templates
                ):
                    return results

        return results

    # --------------------------------------------------------
    # Concrete branch candidate retrieval
    # --------------------------------------------------------

    def _branch_records_for_roots(
        self,
        roots: Sequence[str],
        *,
        max_reaction_steps: int | None,
    ) -> Dict[
        str,
        List[dict],
    ]:

        if not roots:
            return {}

        # SQLite commonly defaults to <=999 bind variables.
        roots = list(
            dict.fromkeys(
                roots
            )
        )[:900]

        placeholders = ",".join(
            "?"
            for _ in roots
        )

        params = list(
            roots
        )

        sql = f"""
            SELECT
                branch_uid,
                canonical_root_smiles,
                reaction_steps,
                is_leaf_only,
                n_occurrences,
                rank_within_root
            FROM selected_branches
            WHERE
                save_status = 'saved'
                AND canonical_root_smiles
                    IN ({placeholders})
        """

        if (
            max_reaction_steps
            is not None
        ):
            sql += (
                "\nAND reaction_steps <= ?"
            )
            params.append(
                int(
                    max_reaction_steps
                )
            )

        sql += """
            ORDER BY
                n_occurrences DESC,
                rank_within_root ASC,
                branch_uid ASC
        """

        grouped: Dict[
            str,
            List[dict],
        ] = {}

        with self._connect() as conn:
            for row in conn.execute(
                sql,
                params,
            ):
                (
                    branch_uid,
                    root_smiles,
                    reaction_steps,
                    is_leaf_only,
                    n_occurrences,
                    rank_within_root,
                ) = row

                grouped.setdefault(
                    str(root_smiles),
                    [],
                ).append(
                    {
                        "branch_uid":
                            str(
                                branch_uid
                            ),
                        "reaction_steps":
                            int(
                                reaction_steps
                            ),
                        "is_leaf_only":
                            bool(
                                is_leaf_only
                            ),
                        "n_occurrences":
                            int(
                                n_occurrences
                            ),
                        "rank_within_root":
                            int(
                                rank_within_root
                            ),
                    }
                )

        return grouped

    def select(
        self,
        source_mol: Chem.Mol,
        selected_atom_indices: Sequence[int],
        *,
        max_templates: int = 50,
        max_branch_root_matches_per_template: int = 100,
        branches_per_root: int = 1,
        max_candidates: int = 100,
        max_reaction_steps: int | None = 3,
        require_all_selected: bool = False,
    ) -> List[
        ExtensionCandidate
    ]:

        if branches_per_root < 1:
            return []

        if max_candidates < 1:
            return []

        site_templates = (
            self.find_site_templates(
                source_mol,
                selected_atom_indices,
                max_templates=(
                    max_templates
                ),
                require_all_selected=(
                    require_all_selected
                ),
            )
        )

        candidates = []
        seen = set()

        for (
            template_record,
            source_slot,
            branch_query,
        ) in site_templates:

            try:
                params = Chem.SubstructMatchParameters()
                params.useChirality = (
                    self.use_chirality
                )
                params.uniquify = True

                match_indices = list(
                    self._branch_root_library
                    .GetMatches(
                        branch_query,
                        0,
                        len(
                            self._branch_root_smiles
                        ),
                        params,
                        -1,
                        int(
                            max_branch_root_matches_per_template
                        ),
                    )
                )

            except Exception:
                continue

            matched_roots = [
                self._branch_root_smiles[
                    int(index)
                ]
                for index in match_indices
            ]

            branch_records = (
                self._branch_records_for_roots(
                    matched_roots,
                    max_reaction_steps=(
                        max_reaction_steps
                    ),
                )
            )

            # Preserve the SubstructLibrary match order.
            for root_smiles in matched_roots:
                records = branch_records.get(
                    root_smiles,
                    [],
                )

                for record in (
                    records[
                        :branches_per_root
                    ]
                ):
                    key = (
                        template_record.template,
                        int(source_slot),
                        record["branch_uid"],
                    )

                    if key in seen:
                        continue

                    seen.add(
                        key
                    )

                    candidates.append(
                        ExtensionCandidate(
                            template=(
                                template_record
                                .template
                            ),
                            template_frequency=(
                                template_record
                                .frequency
                            ),
                            source_reactant_slot=(
                                int(
                                    source_slot
                                )
                            ),
                            branch_uid=(
                                record[
                                    "branch_uid"
                                ]
                            ),
                            branch_root_smiles=(
                                root_smiles
                            ),
                            branch_reaction_steps=(
                                record[
                                    "reaction_steps"
                                ]
                            ),
                            branch_is_leaf_only=(
                                record[
                                    "is_leaf_only"
                                ]
                            ),
                            branch_n_occurrences=(
                                record[
                                    "n_occurrences"
                                ]
                            ),
                            branch_rank_within_root=(
                                record[
                                    "rank_within_root"
                                ]
                            ),
                        )
                    )

        # Prefer:
        #   frequent observed reaction classes,
        #   frequently observed branches,
        #   shorter branch synthesis,
        #   deterministic identifiers.
        candidates.sort(
            key=lambda item: (
                -item.template_frequency,
                -item.branch_n_occurrences,
                item.branch_reaction_steps,
                item.branch_rank_within_root,
                item.branch_uid,
                item.template,
            )
        )

        return candidates[
            :max_candidates
        ]


__all__ = [
    "ExtensionTemplateRecord",
    "ExtensionCandidate",
    "ExtensionCandidateIndex",
]
