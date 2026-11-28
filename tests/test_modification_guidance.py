import unittest

import numpy as np
import torch
from torch.nn import functional as F

from models.guidance import ModificationGuidanceNetwork, predict_modification
from pose.evolution import evolve_binding_pose


class ModificationGuidanceTests(unittest.TestCase):
    @staticmethod
    def make_inputs(atom_count=19, bond_count=2, batch_size=1, seed=42):
        generator = np.random.default_rng(seed)
        features = generator.standard_normal((batch_size, atom_count, 512)).astype(np.float32)
        rotation_mask = np.zeros((batch_size, bond_count, atom_count), dtype=bool)
        indices = np.zeros((batch_size, bond_count, 2), dtype=np.int64)
        for bond in range(bond_count):
            indices[:, bond] = [bond, bond + 1]
            rotation_mask[:, bond, bond + 1:] = True
        trajectory = {
            "global_feature_sequence": generator.standard_normal((batch_size, 5, 18)).astype(np.float32),
            "torsion_updates": generator.standard_normal((batch_size, 5, bond_count)).astype(np.float32),
            "rotatable_bond_indices": indices,
            "rotation_mask": rotation_mask,
            "bond_mask": np.ones((batch_size, bond_count), dtype=bool),
            "atom_displacements": generator.standard_normal((batch_size, 5, atom_count, 3)).astype(np.float32) * 0.1,
            "atom_mask": np.ones((batch_size, atom_count), dtype=bool),
        }
        return features, trajectory

    def setUp(self):
        torch.manual_seed(12)
        self.network = ModificationGuidanceNetwork()
        self.network.eval()

    def test_real_pose_dimensions(self):
        features, trajectory = self.make_inputs(19, 2)
        with torch.no_grad():
            output = self.network(features, trajectory, return_embeddings=True)
        self.assertEqual(tuple(output["site_logits"].shape), (1, 19))
        self.assertEqual(tuple(output["direction_logits"].shape), (1, 3))
        self.assertEqual(tuple(output["fragment_vector"].shape), (1, 2048))
        self.assertEqual(tuple(output["bond_trajectory_embeddings"].shape), (1, 2, 128))
        self.assertEqual(tuple(output["fused_atom_features"].shape), (1, 19, 512))
        self.assertTrue(torch.isfinite(output["fragment_vector"]).all())

    def test_variable_rotatable_bond_count(self):
        for bond_count in (0, 1, 3, 8):
            with self.subTest(bond_count=bond_count):
                features, trajectory = self.make_inputs(19, bond_count)
                with torch.no_grad():
                    output = self.network(features, trajectory, return_embeddings=True)
                self.assertEqual(tuple(output["bond_trajectory_embeddings"].shape), (1, bond_count, 128))
                self.assertEqual(tuple(output["site_logits"].shape), (1, 19))
                self.assertTrue(torch.isfinite(output["direction_logits"]).all())

    def test_padding_and_ignored_bonds(self):
        features, trajectory = self.make_inputs(7, 3, 2)
        trajectory["atom_mask"][1, 4:] = False
        trajectory["bond_mask"][1, 1:] = False
        trajectory["rotatable_bond_indices"][1, 1:] = -1
        trajectory["rotation_mask"][1, 1:] = False
        trajectory["rotation_mask"][1, 0, 4:] = False
        features[1, 4:] = 0
        with torch.no_grad():
            output = self.network(features, trajectory, return_embeddings=True)
        self.assertTrue((output["site_logits"][1, 4:] == -1e4).all())
        self.assertTrue((output["fused_atom_features"][1, 4:] == 0).all())
        self.assertTrue((output["bond_trajectory_embeddings"][1, 1:] == 0).all())
        altered_features = features.copy()
        altered_features[1, 4:] = 50
        altered_trajectory = {key: value.copy() for key, value in trajectory.items()}
        altered_trajectory["torsion_updates"][1, :, 1:] += 300
        with torch.no_grad():
            altered = self.network(altered_features, altered_trajectory)
        torch.testing.assert_close(output["site_logits"], altered["site_logits"])
        torch.testing.assert_close(output["direction_logits"], altered["direction_logits"])
        torch.testing.assert_close(output["fragment_vector"], altered["fragment_vector"])

    def test_rotation_mask_changes_atom_conditioning(self):
        features, trajectory = self.make_inputs(7, 1)
        shifted = {key: value.copy() for key, value in trajectory.items()}
        shifted["rotation_mask"][0, 0] = np.array([False, False, False, False, True, True, True])
        with torch.no_grad():
            first = self.network(features, trajectory)["site_logits"]
            second = self.network(features, shifted)["site_logits"]
        self.assertGreater(float(torch.max(torch.abs(first - second))), 1e-7)

    def test_gradients_reach_three_encoders(self):
        features, trajectory = self.make_inputs(8, 3, batch_size=2)
        features = torch.tensor(features, requires_grad=True)
        self.network.train()
        output = self.network(features, trajectory)
        site_targets = torch.zeros_like(output["site_logits"])
        site_targets[:, 2] = 1
        direction_targets = torch.tensor([1, 2])
        fingerprint_targets = torch.zeros_like(output["fragment_vector"])
        loss = F.binary_cross_entropy_with_logits(output["site_logits"], site_targets)
        loss = loss + F.cross_entropy(output["direction_logits"], direction_targets)
        loss = loss + F.mse_loss(output["fragment_vector"], fingerprint_targets)
        loss.backward()
        for prefix in ("global_encoder", "bond_encoder", "motion_encoder", "fusion_network", "site_head", "direction_head", "fragment_head"):
            grads = [param.grad for name, param in self.network.named_parameters() if name.startswith(prefix)]
            self.assertTrue(any(grad is not None and bool(torch.isfinite(grad).all()) and grad.abs().sum() > 0 for grad in grads), prefix)
        self.assertIsNotNone(features.grad)
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_invalid_bond_indices(self):
        features, trajectory = self.make_inputs(7, 1)
        trajectory["rotatable_bond_indices"][0, 0, 0] = 99
        with self.assertRaisesRegex(ValueError, "invalid atom"):
            self.network(features, trajectory)

    def test_inconsistent_atom_count(self):
        features, trajectory = self.make_inputs(7, 1)
        with self.assertRaisesRegex(ValueError, "atom mask dimensions"):
            self.network(features[:, :6], trajectory)

    def test_nonfinite_rejected(self):
        features, trajectory = self.make_inputs(7, 1)
        trajectory["torsion_updates"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            self.network(features, trajectory)




if __name__ == "__main__":
    unittest.main()
