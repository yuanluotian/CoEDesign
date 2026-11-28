import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from models.guidance import ModificationGuidanceNetwork
from pose.evolution import assemble_trajectory_features
from run_diffdock_pose import save_pose_result
from tests.test_trajectory_features import synthetic_records


class TrajectoryPaddingTests(unittest.TestCase):
    @staticmethod
    def make_features(count, atom_count=7, torsion_count=2):
        records = synthetic_records(atom_count, torsion_count)[-count:] if count else []
        bonds = np.array([[index, index + 1] for index in range(torsion_count)], dtype=np.int64).reshape(-1, 2)
        masks = np.zeros((torsion_count, atom_count), dtype=bool)
        for index in range(torsion_count):
            masks[index, index + 1:] = True
        initial = np.arange(atom_count * 3, dtype=np.float32).reshape(atom_count, 3) * 0.01
        result = assemble_trajectory_features(
            records,
            atom_count=atom_count,
            rotatable_bond_indices=bonds,
            rotation_mask=masks,
            initial_pose_xyz=initial,
            allow_partial=True,
        )
        return records, initial, result

    def test_repeat_last_update_when_three_accepted(self):
        records, _, result = self.make_features(3)
        np.testing.assert_array_equal(result["valid_step_mask"], [[True, True, True, False, False]])
        self.assertEqual(result["accepted_feature_steps"].tolist(), [3])
        np.testing.assert_allclose(result["global_feature_sequence"][0, 2], result["global_feature_sequence"][0, 3])
        np.testing.assert_allclose(result["global_feature_sequence"][0, 2], result["global_feature_sequence"][0, 4])
        np.testing.assert_allclose(result["torsion_updates"][0, 2], result["torsion_updates"][0, 4])
        np.testing.assert_allclose(result["atom_displacements"][0, 2], result["atom_displacements"][0, 4])
        np.testing.assert_allclose(result["final_pose_xyz"][0], records[-1]["pose_xyz"])
        np.testing.assert_array_equal(result["step_indices"][-2:], [-1, -1])
        self.assertEqual(result["feature_sequence"].shape, (1, 5, 23))

    def test_zero_updates_have_all_false_mask_and_original_pose(self):
        _, initial, result = self.make_features(0)
        np.testing.assert_array_equal(result["valid_step_mask"], [[False] * 5])
        self.assertEqual(result["accepted_feature_steps"].tolist(), [0])
        np.testing.assert_allclose(result["final_pose_xyz"][0], initial)
        np.testing.assert_allclose(result["previous_pose_xyz"][0], np.repeat(initial[None], 5, axis=0))
        for key in ("feature_sequence", "global_feature_sequence", "torsion_updates", "atom_displacements", "translation", "rotation", "score_head_features"):
            self.assertTrue(np.all(result[key] == 0), key)
        self.assertTrue(np.all(result["atom_mask"]))
        self.assertTrue(np.all(result["step_indices"] == -1))
        self.assertTrue(np.all(result["diffusion_times"] == 0))
        self.assertEqual(result["torsion_updates"].shape, (1, 5, 2))

    def test_single_update_and_zero_rotatable_bonds(self):
        records, _, result = self.make_features(1, torsion_count=0)
        np.testing.assert_array_equal(result["valid_step_mask"], [[True, False, False, False, False]])
        self.assertEqual(result["torsion_updates"].shape, (1, 5, 0))
        np.testing.assert_allclose(result["global_feature_sequence"][0], np.repeat(result["global_feature_sequence"][:, :1], 5, axis=1)[0])
        np.testing.assert_allclose(result["final_pose_xyz"][0], records[-1]["pose_xyz"])

    def test_five_updates_unchanged(self):
        records, _, result = self.make_features(5)
        self.assertTrue(np.all(result["valid_step_mask"]))
        self.assertEqual(result["accepted_feature_steps"].tolist(), [5])
        np.testing.assert_allclose(result["global_feature_sequence"][0, -1, :3], records[-1]["translation"])

    def test_zero_updates_require_initial_pose(self):
        with self.assertRaisesRegex(ValueError, "initial_pose_xyz"):
            assemble_trajectory_features([], atom_count=7, allow_partial=True)

    def test_invalid_real_history_is_rejected(self):
        records = synthetic_records(7, 0)[-3:]
        records[-1]["time"] = records[-2]["time"] + 0.1
        with self.assertRaisesRegex(ValueError, "decreasing"):
            assemble_trajectory_features(records, atom_count=7, allow_partial=True)

    def test_guidance_accepts_zero_and_partial_updates(self):
        torch.manual_seed(13)
        network = ModificationGuidanceNetwork().eval()
        atom_features = torch.zeros((1, 7, 512))
        for count in (0, 1, 3, 5):
            with self.subTest(count=count), torch.inference_mode():
                _, _, trajectory = self.make_features(count)
                prediction = network(atom_features, trajectory)
                self.assertEqual(tuple(prediction["site_logits"].shape), (1, 7))
                self.assertEqual(tuple(prediction["direction_logits"].shape), (1, 3))
                self.assertEqual(tuple(prediction["fragment_vector"].shape), (1, 2048))
                self.assertTrue(torch.isfinite(prediction["fragment_vector"]).all())

    def test_archive_preserves_mask(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=42), 0)
        molecule = Chem.RemoveHs(molecule)
        atom_count = molecule.GetNumAtoms()
        initial = np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float32)
        features = assemble_trajectory_features(
            [],
            atom_count=atom_count,
            allow_partial=True,
            initial_pose_xyz=initial,
            rotatable_bond_indices=np.zeros((0, 2), dtype=np.int64),
            rotation_mask=np.zeros((0, atom_count), dtype=bool),
        )
        state = {"ligand": {"mol": molecule}, "receptor": {"path": "protein.pdb"}, "atom_ids": list(range(atom_count))}
        result = {"pose_xyz": initial, "trajectory_features": features, "accepted_updates": 0, "stop_reason": "no_accepted_updates", "trajectory_quality": "masked_no_accepted_updates", "sampling_history": []}
        runtime = SimpleNamespace(checkpoint_root=Path("/checkpoints"), weights_path=Path("/checkpoints/score_model/model.pt"), parameters_path=Path("/checkpoints/score_model/params.yml"), device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            summary = save_pose_result(result, state, Path(directory), runtime)
            self.assertEqual(summary["accepted_feature_steps"], 0)
            self.assertEqual(summary["trajectory_quality"], "masked_no_accepted_updates")
            with np.load(Path(directory) / "trajectory_features.npz", allow_pickle=False) as archive:
                self.assertTrue(np.all(archive["valid_step_mask"] == 0))
                self.assertEqual(archive["global_feature_sequence"].shape, (1, 5, 18))


if __name__ == "__main__":
    unittest.main()
