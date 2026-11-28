import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from rdkit import Chem

from train_guidance import compute_losses, run_epoch
from train_guidance import group_safety, argument_parser
from training.online_dataset import collate_guidance
from training.online_dataset import GuidanceOnlineDataset
from models.guidance import ModificationGuidanceNetwork


class FakeRoute:
    def __init__(self, molecule):
        self.molecule = molecule

    def get_root_mol(self):
        return self.molecule


class FakeRuntime:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1)
        self.device = torch.device("cpu")
        self.config = object()
        self.seen_initial = []

    def load_initial_state(self, protein, ligand, sample_id=None):
        mol = Chem.SDMolSupplier(str(ligand), removeHs=False)[0]
        xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        self.seen_initial.append((mol.GetNumAtoms(), xyz.copy(), str(sample_id)))
        return {"ligand": {"mol": mol}, "pose_xyz": xyz, "atom_ids": list(range(len(xyz)))}

    def build_graph(self, state):
        return {"atoms": len(state["atom_ids"])}


class FakeUniMol:
    def __init__(self):
        self.seen = []

    def encode(self, protein, molecule, pose_xyz=None, return_details=True):
        n = molecule.GetNumAtoms()
        self.seen.append((n, np.asarray(pose_xyz).copy()))
        return {
            "atom_features": torch.ones((1, n, 512)),
            "atom_mask": torch.ones((1, n), dtype=torch.bool),
        }


class OnlineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.protein = self.root / "test_protein.pdb"
        self.protein.write_text("HEADER TEST\n")
        mol = Chem.MolFromSmiles("CCO")
        self.frame = SimpleNamespace(
            traj_atom_id=np.array([3, 4, 5], dtype=np.int64),
            atomic_num=np.array([6, 6, 8], dtype=np.int16),
            coords=np.array([[0, 0, 0], [1, 0, 0], [2, 0.1, 0]], dtype=np.float32),
        )
        self.loaded = SimpleNamespace(
            states=[SimpleNamespace(route=FakeRoute(mol))],
            frames=[self.frame],
        )
        self.row = {
            "pdb_id": "test", "split": "train",
            "direction": "reverse", "trajectory_dir": str(self.root / "traj_0000"),
            "transition_index": 0, "state_index": 0,
            "traj_atom_ids": [3, 4, 5], "atomic_numbers": [6, 6, 8],
            "site_target": [0, 1, 0], "operation_target": 2,
            "branch_smiles": "CCO",
        }
        self.index = self.root / "index.jsonl"
        self.index.write_text(json.dumps(self.row) + "\n")
        self.runtime = FakeRuntime()
        self.unimol = FakeUniMol()
        self.dataset = GuidanceOnlineDataset(
            self.index, "train", self.runtime, self.unimol,
            loader_root=None, protein_pattern=str(self.root / "{pdb_id}_protein.pdb"),
            loader=lambda _: self.loaded,
        )
        self.seeds = []

    def fake_evolve(self, state, **kwargs):
        self.seeds.append(kwargs["seed"])
        n = len(state["atom_ids"])
        xyz = state["pose_xyz"].copy()
        return {"pose_xyz": xyz, "trajectory_features": {
            "global_feature_sequence": np.ones((1, 5, 18), dtype=np.float32),
            "torsion_updates": np.empty((1, 5, 0), dtype=np.float32),
            "rotatable_bond_indices": np.empty((1, 0, 2), dtype=np.int64),
            "rotation_mask": np.empty((1, 0, n), dtype=bool),
            "bond_mask": np.empty((1, 0), dtype=bool),
            "atom_displacements": np.zeros((1, 5, n, 3), dtype=np.float32),
            "atom_mask": np.ones((1, n), dtype=bool),
            "valid_step_mask": np.array([[True, True, True, False, False]]),
        }}

    def test_real_loader_identity_and_online_forward(self):
        with patch("pose.evolution.evolve_binding_pose", side_effect=self.fake_evolve):
            self.dataset.set_epoch(1)
            sample = self.dataset[0]
        self.assertEqual(sample["atom_features"].shape, (3, 512))
        self.assertEqual(sample["site_target"].tolist(), [0, 1, 0])
        np.testing.assert_allclose(self.runtime.seen_initial[0][1], self.frame.coords, atol=0.0002)
        self.assertEqual(self.unimol.seen[0][0], 3)
        self.assertTrue(sample["fragment_valid"])
        self.assertEqual(sample["trajectory"]["valid_step_mask"].tolist(), [[True, True, True, False, False]])
        self.assertEqual(list(self.root.glob("coedesign_online_*")), [])

    def test_seeds_change_for_train_epochs(self):
        with patch("pose.evolution.evolve_binding_pose", side_effect=self.fake_evolve):
            self.dataset.set_epoch(1)
            self.dataset[0]
            self.dataset.set_epoch(2)
            self.dataset[0]
            self.dataset.set_epoch(1)
            self.dataset[0]
        self.assertNotEqual(self.seeds[0], self.seeds[1])
        self.assertEqual(self.seeds[0], self.seeds[2])

    def test_batch_and_guidance_gradient(self):
        with patch("pose.evolution.evolve_binding_pose", side_effect=self.fake_evolve):
            batch = collate_guidance([self.dataset[0]])
        model = ModificationGuidanceNetwork()
        prediction = model(batch["atom_features"], batch["trajectory"], atom_mask=batch["atom_mask"])
        loss = compute_losses(prediction, batch)["total"]
        loss.backward()
        self.assertIsNotNone(model.site_head[0].weight.grad)
        self.assertTrue(bool(torch.isfinite(loss)))

    def test_missing_protein_is_fatal(self):
        self.protein.unlink()
        with self.assertRaises(FileNotFoundError):
            self.dataset[0]

    def test_group_safety(self):
        group_safety([self.row])
        with self.assertRaisesRegex(ValueError, "leakage"):
            group_safety([self.row, dict(self.row, split="val")])
        with self.assertRaisesRegex(ValueError, "Invalid reverse modification action"):
            group_safety([dict(self.row, operation_target=3)])


if __name__ == "__main__":
    unittest.main()

class OnlineMainTests(OnlineTests):
    def test_online_epoch_saves_inference_compatible_checkpoint(self):
        from unittest.mock import patch
        import sys
        import train_guidance
        other = dict(self.row, pdb_id="test2", split="val")
        (self.root / "test2_protein.pdb").write_text("HEADER TEST\n")
        self.index.write_text(json.dumps(self.row) + "\n" + json.dumps(other) + "\n")
        output = self.root / "trained"
        argv = [
            "train_guidance.py",
            "--index", str(self.index),
            "--output", str(output),
            "--epochs", "1", "--batch-size", "1",
            "--feature-device", "cpu", "--train-device", "cpu",
            "--protein-pattern", str(self.root / "{pdb_id}_protein.pdb"),
        ]
        runtime_instances = []
        unimol_instances = []
        class FakeRuntimeAdapter(FakeRuntime):
            def __init__(inner, *a, **kw):
                super().__init__()
                runtime_instances.append(inner)
        class FakeUniMolAdapter(FakeUniMol):
            def __init__(inner, *a, **kw):
                super().__init__()
                inner.model = torch.nn.Linear(1, 1)
                unimol_instances.append(inner)
        with patch.object(sys, "argv", argv), patch.object(train_guidance, "DiffDockRuntime", FakeRuntimeAdapter), patch.object(train_guidance, "UniMolDockingV2FeatureExtractor", FakeUniMolAdapter), patch.object(train_guidance, "get_official_loader", return_value=lambda _: self.loaded), patch("pose.evolution.evolve_binding_pose", side_effect=self.fake_evolve):
            train_guidance.main()
        self.assertEqual(len(runtime_instances), 1)
        self.assertEqual(len(unimol_instances), 1)
        for extractor in (runtime_instances[0], unimol_instances[0]):
            self.assertFalse(extractor.model.training)
            self.assertTrue(all(not p.requires_grad for p in extractor.model.parameters()))
        checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        self.assertEqual(checkpoint["training_config"]["training_direction"], "reverse")
        self.assertEqual(checkpoint["training_config"]["feature_mode"], "online_diffdock_unimol")
        self.assertEqual(checkpoint["epoch"], 1)
        model = ModificationGuidanceNetwork()
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.assertTrue((output / "history.json").exists())


class OnlineOnlyConfigurationTests(unittest.TestCase):
    def test_cli_rejects_cached_mode(self):
        parser = argument_parser()
        self.assertIsNone(parser.get_default("cache_root"))
        self.assertNotIn("--cache-root", parser._option_string_actions)
        self.assertNotIn("--feature-mode", parser._option_string_actions)

    def test_feature_extractor_no_grad(self):
        fixture = OnlineTests("test_real_loader_identity_and_online_forward")
        fixture.setUp()
        try:
            grad_modes = []
            original = fixture.fake_evolve
            def probe(state, **kwargs):
                grad_modes.append(torch.is_grad_enabled())
                return original(state, **kwargs)
            with patch("pose.evolution.evolve_binding_pose", side_effect=probe):
                fixture.dataset[0]
            self.assertEqual(grad_modes, [False])
        finally:
            fixture.doCleanups()
