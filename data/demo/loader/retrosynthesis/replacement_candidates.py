from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from rdkit import Chem, DataStructs

try:
    from rdkit.Chem import rdFingerprintGenerator
except ImportError:
    rdFingerprintGenerator = None

from rdkit.Chem import AllChem

from .branch import canonicalize_smiles
from .branch_library import BranchLibrary


@dataclass(frozen=True)
class SimilarRoot:
    canonical_root_smiles: str
    similarity: float
    heavy_atoms: int


@dataclass(frozen=True)
class ReplacementBranchCandidate:
    branch_uid: str
    canonical_root_smiles: str
    similarity: float
    reaction_steps: int
    is_leaf_only: bool
    n_occurrences: int
    rank_within_root: int


class ReplacementCandidateIndex:
    """
    Read-only similarity index over UNIQUE branch-library root molecules.

    Important
    ---------
    The branch library may contain many synthesis routes for the same root
    molecule.  Fingerprints are therefore built only once per unique root.
    Branch variants are looked up from SQLite only after similar roots have
    been selected.

    This keeps replacement retrieval separate from route editing:
        candidate selection -> branch loading -> replace_leaf_with_branch()
    """

    def __init__(
        self,
        library_dir: str | Path,
        *,
        radius: int = 2,
        fp_size: int = 2048,
    ) -> None:

        self.library = BranchLibrary(
            library_dir
        )

        self.library_dir = (
            self.library.library_dir
        )

        self.database_path = (
            self.library.database_path
        )

        self.radius = int(
            radius
        )

        self.fp_size = int(
            fp_size
        )

        if self.radius < 0:
            raise ValueError(
                "radius must be >= 0."
            )

        if self.fp_size < 1:
            raise ValueError(
                "fp_size must be >= 1."
            )

        self._morgan_generator = (
            rdFingerprintGenerator
            .GetMorganGenerator(
                radius=self.radius,
                fpSize=self.fp_size,
            )
            if rdFingerprintGenerator
            is not None
            else None
        )

        self._root_smiles: List[
            str
        ] = []

        self._root_fps = []

        self._root_heavy_atoms: List[
            int
        ] = []

        self._build_root_index()

    def _connect(
        self,
    ) -> sqlite3.Connection:
        return sqlite3.connect(
            str(
                self.database_path
            )
        )

    def _fingerprint(
        self,
        mol: Chem.Mol,
    ):
        if (
            self._morgan_generator
            is not None
        ):
            return (
                self._morgan_generator
                .GetFingerprint(
                    mol
                )
            )

        return (
            AllChem
            .GetMorganFingerprintAsBitVect(
                mol,
                self.radius,
                nBits=self.fp_size,
            )
        )

    @staticmethod
    def _heavy_atoms(
        mol: Chem.Mol,
    ) -> int:
        return sum(
            1
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() > 1
        )

    def _build_root_index(
        self,
    ) -> None:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT
                    canonical_root_smiles
                FROM selected_branches
                WHERE save_status = 'saved'
                ORDER BY canonical_root_smiles ASC
                """
            )

            for (
                canonical_root_smiles,
            ) in rows:

                mol = Chem.MolFromSmiles(
                    canonical_root_smiles
                )

                if mol is None:
                    continue

                self._root_smiles.append(
                    str(
                        canonical_root_smiles
                    )
                )

                self._root_fps.append(
                    self._fingerprint(
                        mol
                    )
                )

                self._root_heavy_atoms.append(
                    self._heavy_atoms(
                        mol
                    )
                )

        if not self._root_smiles:
            raise RuntimeError(
                "No valid saved branch roots "
                "were found in the library."
            )

    def __len__(
        self,
    ) -> int:
        return len(
            self._root_smiles
        )

    def find_similar_roots(
        self,
        target_smiles: str,
        *,
        top_k: int = 50,
        min_similarity: float = 0.0,
        exclude_same: bool = True,
        max_heavy_atom_delta: int | None = None,
    ) -> List[
        SimilarRoot
    ]:
        """
        Rank alternative branch roots by Morgan-fingerprint Tanimoto similarity.

        `exclude_same=True` is important for molecular editing: an alternative
        synthesis route to exactly the same molecule is not a molecular
        replacement.
        """

        if top_k < 1:
            return []

        target_canonical = (
            canonicalize_smiles(
                target_smiles
            )
        )

        target_mol = (
            Chem.MolFromSmiles(
                target_canonical
            )
        )

        if target_mol is None:
            raise ValueError(
                "Cannot parse replacement target "
                f"SMILES: {target_smiles}"
            )

        target_fp = (
            self._fingerprint(
                target_mol
            )
        )

        target_heavy = (
            self._heavy_atoms(
                target_mol
            )
        )

        similarities = (
            DataStructs
            .BulkTanimotoSimilarity(
                target_fp,
                self._root_fps,
            )
        )

        candidates = []

        for (
            root_smiles,
            similarity,
            heavy_atoms,
        ) in zip(
            self._root_smiles,
            similarities,
            self._root_heavy_atoms,
        ):

            similarity = float(
                similarity
            )

            if (
                exclude_same
                and root_smiles
                == target_canonical
            ):
                continue

            if (
                similarity
                < min_similarity
            ):
                continue

            if (
                max_heavy_atom_delta
                is not None
                and abs(
                    int(heavy_atoms)
                    - target_heavy
                )
                > int(
                    max_heavy_atom_delta
                )
            ):
                continue

            candidates.append(
                SimilarRoot(
                    canonical_root_smiles=(
                        root_smiles
                    ),
                    similarity=(
                        similarity
                    ),
                    heavy_atoms=int(
                        heavy_atoms
                    ),
                )
            )

        candidates.sort(
            key=lambda x: (
                -x.similarity,
                abs(
                    x.heavy_atoms
                    - target_heavy
                ),
                x.canonical_root_smiles,
            )
        )

        return candidates[
            :top_k
        ]

    def select_branches(
        self,
        target_smiles: str,
        *,
        top_k_roots: int = 50,
        branches_per_root: int = 1,
        max_candidates: int = 50,
        min_similarity: float = 0.0,
        max_heavy_atom_delta: int | None = None,
        max_reaction_steps: int | None = 3,
    ) -> List[
        ReplacementBranchCandidate
    ]:
        """
        Select concrete branch-library entries for a replacement target.

        Selection policy:
          1. rank DISTINCT alternative root molecules by fingerprint similarity;
          2. for each root, prefer branch-library rank_within_root;
          3. retain up to `branches_per_root` synthesis histories for that root.

        The reaction template itself remains the final compatibility filter.
        """

        if branches_per_root < 1:
            return []

        if max_candidates < 1:
            return []

        roots = (
            self.find_similar_roots(
                target_smiles,
                top_k=top_k_roots,
                min_similarity=(
                    min_similarity
                ),
                exclude_same=True,
                max_heavy_atom_delta=(
                    max_heavy_atom_delta
                ),
            )
        )

        if not roots:
            return []

        root_similarity = {
            root.canonical_root_smiles:
                root.similarity
            for root in roots
        }

        root_order = {
            root.canonical_root_smiles:
                i
            for i, root in enumerate(
                roots
            )
        }

        placeholders = ",".join(
            "?"
            for _ in roots
        )

        params = [
            root.canonical_root_smiles
            for root in roots
        ]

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
                canonical_root_smiles ASC,
                rank_within_root ASC,
                branch_uid ASC
        """

        grouped: Dict[
            str,
            List[
                ReplacementBranchCandidate
            ],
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
                    root_smiles,
                    [],
                ).append(
                    ReplacementBranchCandidate(
                        branch_uid=str(
                            branch_uid
                        ),
                        canonical_root_smiles=str(
                            root_smiles
                        ),
                        similarity=float(
                            root_similarity[
                                root_smiles
                            ]
                        ),
                        reaction_steps=int(
                            reaction_steps
                        ),
                        is_leaf_only=bool(
                            is_leaf_only
                        ),
                        n_occurrences=int(
                            n_occurrences
                        ),
                        rank_within_root=int(
                            rank_within_root
                        ),
                    )
                )

        selected = []

        for root_smiles in sorted(
            grouped,
            key=lambda smi: (
                root_order[
                    smi
                ],
                smi,
            ),
        ):
            selected.extend(
                grouped[
                    root_smiles
                ][
                    :branches_per_root
                ]
            )

            if (
                len(selected)
                >= max_candidates
            ):
                break

        return selected[
            :max_candidates
        ]


__all__ = [
    "SimilarRoot",
    "ReplacementBranchCandidate",
    "ReplacementCandidateIndex",
]
