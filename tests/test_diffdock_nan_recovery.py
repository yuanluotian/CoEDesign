import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from pose.evolution import _pose_model_output, recover_diffdock_model_output, _evolve_with_diffdock


class FakeFinalConv:
    def register_forward_hook(self, callback):
        self.callback = callback
        return types.SimpleNamespace(remove=lambda: setattr(self, "callback", None))


class FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(()))
        self.final_conv = FakeFinalConv()
        self.calls = 0

    def forward(self, graph):
        index = self.calls
        self.calls += 1
        features = torch.zeros((1, 12), dtype=torch.float32)
        if index == 0:
            features[0, 0] = float("nan")
            translation = torch.tensor([[float("nan"), 0.2, float("inf")]])
            rotation = torch.tensor([[0.1, float("-inf"), 0.0]])
        else:
            translation = torch.tensor([[0.2, 0.1, 0.0]])
            rotation = torch.zeros((1, 3))
        self.final_conv.callback(None, None, features)
        return translation, rotation, torch.empty((0,)), torch.empty(())


class FakeLigand:
    def __init__(self, pos):
        self.pos = pos
        self.edge_mask = torch.zeros((0,), dtype=torch.bool)


class FakeGraph:
    def __init__(self, pos):
        self.data = {"ligand": FakeLigand(pos.clone())}
        self.original_center = torch.zeros((3,), dtype=torch.float32)

    def __getitem__(self, key):
        return self.data[key]

    def to(self, device):
        self.data["ligand"].pos = self.data["ligand"].pos.to(device)
        return self

    def to_data_list(self):
        return [self]


class FakeBatch:
    @staticmethod
    def from_data_list(items):
        return items[0]


def make_modules(skip_first_pose=False):
    pyg = types.ModuleType("torch_geometric")
    pyg_data = types.ModuleType("torch_geometric.data")
    pyg_data.Batch = FakeBatch
    diffdock = types.ModuleType("diffdock")
    dd_utils = types.ModuleType("diffdock.utils")
    diffusion = types.ModuleType("diffdock.utils.diffusion_utils")
    diffusion.get_t_schedule = lambda **kwargs: [1.0, 0.8, 0.6, 0.4, 0.2]
    diffusion.set_time = lambda *args, **kwargs: None
    diffusion.t_to_sigma = lambda *args, **kwargs: (0.5, 0.5, 0.5)
    record = {"calls": 0}

    def modify_conformer_batch(current, graph, translation, rotation, torsion, mask):
        record["calls"] += 1
        assert torch.isfinite(translation).all()
        assert torch.isfinite(rotation).all()
        if skip_first_pose and record["calls"] == 1:
            return torch.full_like(current, float("nan"))
        return current + torch.tensor([0.4, 0.0, 0.0])

    diffusion.modify_conformer_batch = modify_conformer_batch
    utils = types.ModuleType("diffdock.utils.utils")
    utils.crop_beyond = lambda *args, **kwargs: None
    runtime = types.ModuleType("pose.diffdock_runtime")
    runtime.extract_rotatable_bond_metadata = lambda graph: {
        "rotation_mask": np.zeros((0, graph["ligand"].pos.shape[0]), dtype=bool),
        "rotatable_bond_indices": np.zeros((0, 2), dtype=np.int64),
    }
    modules = {
        "torch_geometric": pyg,
        "torch_geometric.data": pyg_data,
        "diffdock": diffdock,
        "diffdock.utils": dd_utils,
        "diffdock.utils.diffusion_utils": diffusion,
        "diffdock.utils.utils": utils,
        "pose.diffdock_runtime": runtime,
    }
    return modules, record


class NaNRecoveryTests(unittest.TestCase):
    def test_preserves_finite_values_and_repairs_nan_inf(self):
        scores, report = recover_diffdock_model_output(
            torch.tensor([[float("nan"), 2.0, float("inf")]]),
            torch.tensor([[float("-inf"), -4.0, 0.0]]),
            torch.tensor([float("nan"), 5.0]),
            torch.tensor([[float("nan"), float("inf"), -3.0]]),
        )
        self.assertEqual(report, {"translation": 2, "rotation": 1, "torsion": 1, "feature": 2, "total": 6})
        self.assertTrue(all(torch.isfinite(x).all() for x in scores))
        self.assertAlmostEqual(scores[0][0, 0].item(), 0.02, places=6)
        self.assertAlmostEqual(scores[0][0, 2].item(), 0.02, places=6)
        self.assertAlmostEqual(scores[1][0, 0].item(), -0.02, places=6)
        self.assertAlmostEqual(scores[2][0].item(), 0.05, places=6)
        self.assertAlmostEqual(scores[0][0, 1].item(), 2.0, places=6)
        self.assertAlmostEqual(scores[3][0, 2].item(), -3.0, places=6)
        self.assertEqual(scores[3][0, 0].item(), 0.0)

    def test_all_nonfinite_score_uses_finite_epsilon(self):
        scores, report = recover_diffdock_model_output(
            torch.full((1, 3), float("nan")),
            torch.full((1, 3), float("inf")),
            torch.empty((0,)),
            torch.zeros((1, 12)),
        )
        self.assertEqual(report["translation"], 3)
        self.assertEqual(report["rotation"], 3)
        self.assertEqual(report["torsion"], 0)
        self.assertTrue(all(torch.isfinite(x).all() for x in scores))
        self.assertTrue(torch.allclose(scores[0], torch.full((1, 3), 1e-6)))

    def test_no_change_for_clean_output(self):
        original = [torch.tensor([[0.2, -0.3, 0.4]]), torch.zeros((1, 3)), torch.empty(0), torch.ones((1, 12))]
        restored, report = recover_diffdock_model_output(*original)
        self.assertEqual(report["total"], 0)
        for first, second in zip(original, restored):
            self.assertIs(first, second)

    def test_model_forward_allows_nonfinite_before_recovery(self):
        model = FakeModel()
        raw = _pose_model_output(model, None)
        self.assertFalse(torch.isfinite(raw[0]).all())
        restored, report = recover_diffdock_model_output(*raw)
        self.assertTrue(all(torch.isfinite(x).all() for x in restored))
        self.assertEqual(report["translation"], 2)
        self.assertEqual(report["feature"], 1)

    def run_mock_diffdock(self, *, skip_first_pose=False):
        modules, record = make_modules(skip_first_pose=skip_first_pose)
        model = FakeModel()
        initial = np.zeros((3, 3), dtype=np.float32)
        config = types.SimpleNamespace(
            no_torsion=True, all_atoms=False, crop_beyond=None,
            tr_sigma_min=0.1, tr_sigma_max=1.0,
            rot_sigma_min=0.1, rot_sigma_max=1.0,
            tor_sigma_min=0.1, tor_sigma_max=1.0,
        )
        with patch.dict(sys.modules, modules):
            result = _evolve_with_diffdock(
                {"pose_xyz": initial, "atom_ids": [1, 2, 3]},
                model=model, graph=FakeGraph(torch.zeros((3, 3))), config=config,
                device="cpu", seed=19, sampling_steps=5, feature_steps=5,
            )
        return result, record

    def test_full_loop_recovers_nan_and_accepts_pose(self):
        result, record = self.run_mock_diffdock()
        self.assertEqual(record["calls"], 5)
        self.assertEqual(result["accepted_updates"], 5)
        self.assertEqual(result["sampling_history"][0]["nan_recovery"]["total"], 4)
        self.assertTrue(result["sampling_history"][0]["accepted"])
        self.assertEqual(result["sampling_history"][0]["reason"], "accepted")
        self.assertTrue(np.isfinite(result["trajectory_features"]["global_feature_sequence"]).all())
        self.assertTrue(np.isfinite(result["pose_xyz"]).all())

    def test_invalid_post_recovery_pose_does_not_poison_rmsd(self):
        result, record = self.run_mock_diffdock(skip_first_pose=True)
        self.assertEqual(record["calls"], 5)
        self.assertEqual(result["sampling_history"][0]["reason"], "invalid_pose_after_recovery")
        self.assertEqual(result["sampling_history"][0]["rmsd"], None)
        self.assertFalse(result["sampling_history"][0]["accepted"])
        self.assertEqual(result["accepted_updates"], 4)
        np.testing.assert_array_equal(result["trajectory_features"]["valid_step_mask"], [[True, True, True, True, False]])
        self.assertTrue(np.isfinite(result["pose_xyz"]).all())


if __name__ == "__main__":
    unittest.main()
