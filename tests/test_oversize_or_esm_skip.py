import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import DataLoader

from models.guidance import ModificationGuidanceNetwork
from train_guidance import run_epoch
from training.online_dataset import GuidanceOnlineDataset, collate_guidance


class MockRoute:
    def __init__(self, mol):
        self.mol = mol

    def get_root_mol(self):
        return self.mol


class MockRuntime:
    def __init__(self, error=None):
        self.error = error
        self.model = torch.nn.Linear(1, 1)
        self.device = torch.device("cpu")
        self.config = object()
        self.calls = 0

    def load_initial_state(self, protein, ligand, sample_id=None):
        mol = Chem.SDMolSupplier(str(ligand), removeHs=False)[0]
        xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        return {"ligand": {"mol": mol}, "pose_xyz": xyz, "atom_ids": list(range(len(xyz)))}

    def build_graph(self, state):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return {}


class MockUniMol:
    def encode(self, protein, molecule, pose_xyz=None, return_details=True):
        n = molecule.GetNumAtoms()
        return {
            "atom_features": torch.ones((1, n, 512)),
            "atom_mask": torch.ones((1, n), dtype=torch.bool),
        }


def fake_evolve(state, **kwargs):
    n = len(state["atom_ids"])
    return {
        "pose_xyz": state["pose_xyz"],
        "trajectory_features": {
            "global_feature_sequence": np.ones((1, 5, 18), dtype=np.float32),
            "torsion_updates": np.empty((1, 5, 0), dtype=np.float32),
            "rotatable_bond_indices": np.empty((1, 0, 2), dtype=np.int64),
            "rotation_mask": np.empty((1, 0, n), dtype=bool),
            "bond_mask": np.empty((1, 0), dtype=bool),
            "atom_displacements": np.zeros((1, 5, n, 3), dtype=np.float32),
            "atom_mask": np.ones((1, n), dtype=bool),
        },
    }


class SkipOversizedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "big_protein.pdb").write_text("HEADER\n")
        (self.root / "ok_protein.pdb").write_text("HEADER\n")
        mol = Chem.MolFromSmiles("CCO")
        frame = SimpleNamespace(
            traj_atom_id=np.array([1, 2, 3], dtype=np.int64),
            coords=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.float32),
        )
        self.loaded = SimpleNamespace(states=[SimpleNamespace(route=MockRoute(mol))], frames=[frame])
        self.rows = []
        for pdb_id in ("big", "ok"):
            self.rows.append({
                "pdb_id": pdb_id, "split": "train",
                "trajectory_dir": str(self.root / pdb_id), "state_index": 0,
                "traj_atom_ids": [1, 2, 3], "atomic_numbers": [6, 6, 8],
                "site_target": [0, 1, 0], "operation_target": 2,
                "branch_smiles": "CCO",
            })
        self.runtime = MockRuntime()
        self.dataset = GuidanceOnlineDataset(
            self.root / "unused.jsonl", "train", self.runtime, MockUniMol(),
            loader_root=None,
            protein_pattern=str(self.root / "{pdb_id}_protein.pdb"),
            loader=lambda _: self.loaded,
            rows=self.rows,
        )

    def test_big_receptor_is_skipped_and_counted(self):
        self.runtime.error = ValueError("The receptor is too large 3381")
        with patch("pose.evolution.evolve_binding_pose", side_effect=AssertionError("should not run")):
            self.assertIsNone(self.dataset[0])
        self.assertEqual(self.dataset.skipped_oversized_receptors, 1)
        self.dataset.set_epoch(2)
        self.assertEqual(self.dataset.skipped_oversized_receptors, 0)

    def test_esm_overlength_is_skipped_and_counted(self):
        self.runtime.error = ValueError("Protein chain 0 has 1706 residues; ESM2 limit is 1022")
        with patch("pose.evolution.evolve_binding_pose", side_effect=AssertionError("should not run")):
            self.assertIsNone(self.dataset[0])
        self.assertEqual(self.dataset.skipped_esm_overlength, 1)
        self.assertEqual(self.dataset.skipped_oversized_receptors, 0)
        self.dataset.set_epoch(2)
        self.assertEqual(self.dataset.skipped_esm_overlength, 0)

    def test_esm_overlength_mixed_batch_training(self):
        def maybe_long(state):
            self.runtime.calls += 1
            if self.runtime.calls == 1:
                raise ValueError("Protein chain 0 has 1706 residues; ESM2 limit is 1022")
            return {}

        self.runtime.build_graph = maybe_long
        loader = DataLoader(self.dataset, batch_size=2, collate_fn=collate_guidance, num_workers=0)
        model = ModificationGuidanceNetwork()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        with patch("pose.evolution.evolve_binding_pose", side_effect=fake_evolve):
            metrics = run_epoch(model, loader, "cpu", optimizer)
        self.assertEqual(metrics["samples"], 1)
        self.assertEqual(metrics["skipped_esm_overlength"], 1)
        self.assertEqual(metrics["skipped_oversized_receptors"], 0)
        self.assertTrue(np.isfinite(metrics["total"]))

    def test_esm_error_that_does_not_match_is_not_silenced(self):
        self.runtime.error = ValueError("ESM2 embedding shape mismatch")
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            self.dataset[0]
        self.assertEqual(self.dataset.skipped_esm_overlength, 0)

    def test_other_errors_are_not_silenced(self):
        self.runtime.error = ValueError("The receptor has invalid coordinates")
        with self.assertRaisesRegex(ValueError, "invalid coordinates"):
            self.dataset[0]
        self.assertEqual(self.dataset.skipped_oversized_receptors, 0)

    def test_empty_batch_is_skipped(self):
        self.assertIsNone(collate_guidance([None, None]))
        self.runtime.error = ValueError("The receptor is too large 3381")
        loader = DataLoader(self.dataset, batch_size=2, collate_fn=collate_guidance, num_workers=0)
        with self.assertRaisesRegex(ValueError, "zero samples"):
            run_epoch(ModificationGuidanceNetwork(), loader, "cpu")
        self.assertEqual(self.dataset.skipped_oversized_receptors, 2)

    def test_mixed_batch_completes_one_optimizer_step(self):
        def maybe_big(state):
            self.runtime.calls += 1
            if self.runtime.calls == 1:
                raise ValueError("The receptor is too large 3381")
            return {}

        self.runtime.build_graph = maybe_big
        loader = DataLoader(self.dataset, batch_size=2, collate_fn=collate_guidance, num_workers=0)
        model = ModificationGuidanceNetwork()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001)
        with patch("pose.evolution.evolve_binding_pose", side_effect=fake_evolve):
            metrics = run_epoch(model, loader, "cpu", optimizer)
        self.assertEqual(metrics["samples"], 1)
        self.assertEqual(metrics["skipped_oversized_receptors"], 1)
        self.assertEqual(metrics["skipped_empty_batches"], 0)
        self.assertTrue(np.isfinite(metrics["total"]))


if __name__ == "__main__":
    unittest.main()
