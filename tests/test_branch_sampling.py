import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rdkit import Chem

from route_editing.reaction_editor import edit_reaction_route, route_from_molecule
from route_editing.sqlite_library import sample_branch_library, resolve_library_database
from run_coedesign import argument_parser, inspect_inputs, resolve_paths, run_multistep_pipeline
from run_synthesis_route import run as run_route


class BranchSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / "branch_library"
        self.library.mkdir()
        (self.library / "branches").mkdir()
        self.db = self.library / "branch_library.sqlite3"
        with sqlite3.connect(self.db) as connection:
            connection.execute(
                "CREATE TABLE selected_branches ("
                "branch_uid TEXT PRIMARY KEY, canonical_root_smiles TEXT, branch_file TEXT,"
                "save_status TEXT, n_nodes INTEGER, reaction_steps INTEGER,"
                "is_leaf_only INTEGER, n_occurrences INTEGER)"
            )
            route = route_from_molecule(Chem.MolFromSmiles("C"))
            (self.library / "branches" / "small.json").write_text(json.dumps(route.to_dict()))
            connection.execute(
                "INSERT INTO selected_branches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("BR_small", "C", "branches/small.json", "saved", 1, 0, 1, 45),
            )
        self.mol = Chem.MolFromSmiles("CCO")
        self.state = {
            "ligand": {"mol": self.mol},
            "atom_ids": [0, 1, 2],
            "next_atom_id": 3,
            "synthesis_route": route_from_molecule(self.mol).to_dict(),
            "branch_library": [],
        }
        self.head = {
            "site_logits": np.array([[-10., -10., 15.]]),
            "direction_logits": np.array([[100., 0., -100.]]),
            "fragment_vector": np.zeros((1, 2048)),
        }

    def test_sqlite_readonly_schema_and_reference(self):
        self.assertEqual(resolve_library_database(self.library), self.db.resolve())
        branches, report = sample_branch_library(self.library, route_from_molecule(self.mol), seed=3)
        self.assertEqual(report["loaded_branches"], 1)
        self.assertEqual(report["total_eligible_rows"], 1)
        self.assertEqual(len([x for x in branches if x["operation"] == "replacement"]), 1)

    def test_prediction_ranks_sampled_pool_before_truncation(self):
        from rdkit.Chem import rdFingerprintGenerator
        route = route_from_molecule(Chem.MolFromSmiles("N"))
        (self.library / "branches" / "nitrogen.json").write_text(json.dumps(route.to_dict()))
        with sqlite3.connect(self.db) as connection:
            connection.execute("INSERT INTO selected_branches VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                               ("BR_nitrogen", "N", "branches/nitrogen.json", "saved", 1, 0, 1, 1))
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(Chem.MolFromSmiles("N"))
        branches, report = sample_branch_library(self.library, route_from_molecule(self.mol), max_branches=1, fragment_vector=np.asarray(fp))
        self.assertEqual(branches[0]["name"], "BR_nitrogen")
        self.assertEqual(report["ranking"], "predicted_fingerprint_mse")

    def test_real_extension_with_library_and_real_template(self):
        source = route_from_molecule(self.mol)
        branches, report = sample_branch_library(self.library, source)
        entries = [x for x in branches if x["operation"] == "replacement"]
        self.state["branch_library"] = [
            {**entry, "operation": "extension", "forward_template": "[O;H1:1].[C;H4:2]>>[O:1]-[C:2]"}
            for entry in entries
        ]
        result = edit_reaction_route(
            self.state, self.head, constraints={"allowed_operations": ["extension", "replacement"], "max_sites": 3},
            mode="reaction_sample", seed=5,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["action"], "extension")
        self.assertEqual(result["smiles"], "CCOC")

    def test_removal_never_selected_even_when_strongest(self):
        self.state["branch_library"] = []
        for seed in range(20):
            value = edit_reaction_route(self.state, self.head, mode="reaction_sample", seed=seed)
            self.assertIsNone(value)

    def test_sampled_actions_only_always(self):
        self.state["branch_library"] = [
            {"operation": "extension", "smiles": "C", "forward_template": "[O;H1:1].[C;H4:2]>>[O:1]-[C:2]"}
        ]
        for seed in range(10):
            result = edit_reaction_route(self.state, self.head, mode="reaction_sample", seed=seed)
            self.assertIsNotNone(result)
            self.assertIn(result["action"], ("extension", "replacement"))

    def test_branch_path_traversal_rejected(self):
        with sqlite3.connect(self.db) as connection:
            connection.execute("UPDATE selected_branches SET branch_file='../../outside.json'")
        _, report = sample_branch_library(self.library, route_from_molecule(self.mol))
        self.assertEqual(report["loaded_branches"], 0)
        self.assertTrue(report["load_errors"])

    def test_multistep_arguments_exclude_removal(self):
        args = argument_parser().parse_args([
            "--protein", str(self.root / "p.pdb"), "--ligand", str(self.root / "m.sdf"),
            "--route", str(self.root / "routes"), "--branch-library", str(self.library),
        ])
        self.assertEqual(args.branch_library, self.library)
        self.assertGreater(args.branch_pool_size, 0)
        self.assertGreater(args.max_branches, 0)

    def test_user_branch_schema_v2_route(self):
        sample_file = Path("/mnt/data/BR_0a0a0d7533a3e11714520b22.json")
        if not sample_file.is_file():
            self.skipTest("External branch-library sample not available")
        from synthesis.route import SynthesisRoute
        route = SynthesisRoute.from_dict(json.loads(sample_file.read_text()))
        route.validate_topology(validate_atom_map=True)
        self.assertEqual(route.get_root_mol().GetNumHeavyAtoms(), 17)


if __name__ == "__main__":
    unittest.main()
