"""CPU-only tests for progress, rotating checkpoints, and exact mid-epoch resume."""
import copy
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from train_guidance import (
    EpochBatchSampler, capture_rng_state, restore_rng_state,
    rotate_step_checkpoints, run_epoch, save_checkpoint,
)


class TinyDataset(Dataset):
    def __init__(self, n=7, skip=None):
        self.n = n
        self.skip = set(skip or [])
        self.skipped_oversized_receptors = 0
        self.skipped_esm_overlength = 0

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if i in self.skip:
            return None
        features = torch.zeros((1, 3, 512), dtype=torch.float32)
        features[0, :, 0] = torch.tensor([0.25 + i * 0.01, 0.55 + i * 0.01, 0.75 + i * 0.01])
        return {
            "atom_features": features,
            "trajectory": {},
            "atom_mask": torch.ones((1, 3), dtype=torch.bool),
            "site_target": torch.tensor([[0., 1., 0.]]),
            "operation_target": torch.tensor([1 + i % 2], dtype=torch.long),
            "fragment_target": torch.zeros((1, 2048)),
            "fragment_valid": torch.tensor([False]),
        }


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.21))

    def forward(self, atom_features, trajectory, atom_mask):
        x = atom_features[..., 0]
        mean = x.mean(dim=1)
        logits = torch.stack((mean, -mean, mean * 1.5), dim=1) * self.w
        return {
            "site_logits": x * self.w,
            "direction_logits": logits,
            "fragment_vector": self.w * torch.zeros((len(x), 2048), device=x.device),
        }


def make_loader(dataset, seed, epoch, start_batch=0):
    return DataLoader(dataset, batch_sampler=EpochBatchSampler(len(dataset), 1, seed, epoch, start_batch),
                      collate_fn=lambda items: items[0], num_workers=0,
                      generator=torch.Generator().manual_seed(99 + epoch))


class Halt(Exception):
    pass


class TrainingCheckpointTests(unittest.TestCase):
    def test_sampler_resume_has_no_missing_or_duplicate_indices(self):
        first = list(EpochBatchSampler(13, 4, 42, 3))
        tail = list(EpochBatchSampler(13, 4, 42, 3, start_batch=2))
        self.assertEqual(tail, first[2:])
        self.assertEqual(sorted([x for batch in first for x in batch]), list(range(13)))

    def test_rotation_keeps_four_and_does_not_touch_epoch_ckpts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for step in (2000, 1000, 4000, 3000, 5000, 6000):
                (root / f"step_{step:09d}.pt").write_text("ok")
            for name in ("last.pt", "best.pt", "step_frog.pt"):
                (root / name).write_text("ok")
            rotate_step_checkpoints(root, 4)
            remaining = sorted(p.name for p in root.glob("step_*.pt") if p.stem[5:].isdigit())
            self.assertEqual(remaining, [f"step_{x:09d}.pt" for x in (5000, 6000)])
            self.assertTrue((root / "best.pt").exists())
            self.assertTrue((root / "last.pt").exists())
            self.assertTrue((root / "step_frog.pt").exists())
            self.assertEqual(len(remaining) + int((root / "best.pt").exists()) + int((root / "last.pt").exists()), 4)

    def test_checkpoint_safe_load_and_rng_roundtrip(self):
        random.seed(1)
        np.random.seed(2)
        torch.manual_seed(3)
        model = TinyModel()
        optimizer = torch.optim.AdamW(model.parameters())
        original = capture_rng_state()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "step_000001000.pt"
            save_checkpoint(path, model, optimizer, 1, {"batch_size": 1}, None,
                            training_state={"phase": "train", "rng_state": original})
            self.assertFalse(path.with_name(path.name + ".tmp").exists())
            result = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(result["training_state"]["phase"], "train")
            random.random()
            np.random.rand()
            torch.rand(1)
            restore_rng_state(result["training_state"]["rng_state"])
            self.assertEqual(random.getstate(), original["python"])
            self.assertTrue(torch.equal(torch.get_rng_state(), original["torch"]))
            self.assertEqual(np.random.get_state()[1].tolist(), original["numpy"][1])

    def test_interrupted_resume_matches_uninterrupted_including_skips(self):
        random.seed(8)
        np.random.seed(8)
        torch.manual_seed(8)
        original_model = TinyModel()
        reference = copy.deepcopy(original_model)
        resumed = copy.deepcopy(original_model)
        ds = TinyDataset(n=7, skip={3})
        settings = {"batch_size": 1}

        full_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.03)
        with contextlib.redirect_stdout(io.StringIO()):
            full = run_epoch(reference, make_loader(ds, 42, 1), "cpu", optimizer=full_optimizer,
                             epoch=1, progress_every=2)

        optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.03)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "step_000000002.pt"

            def interrupt(snapshot):
                if snapshot["global_step"] == 2:
                    save_checkpoint(path, resumed, optimizer, 1, settings, None,
                                    training_state={"phase": "train", "epoch": 1, **snapshot,
                                                    "rng_state": capture_rng_state()})
                    raise Halt()

            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(Halt):
                run_epoch(resumed, make_loader(ds, 42, 1), "cpu", optimizer=optimizer,
                          epoch=1, on_optimizer_step=interrupt)

            payload = torch.load(path, map_location="cpu", weights_only=True)
            state = payload["training_state"]
            resumed2 = TinyModel()
            resumed2.load_state_dict(payload["model_state_dict"])
            optimizer2 = torch.optim.AdamW(resumed2.parameters(), lr=0.03)
            optimizer2.load_state_dict(payload["optimizer_state_dict"])
            restore_rng_state(state["rng_state"])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                after = run_epoch(
                    resumed2,
                    make_loader(ds, 42, 1, start_batch=state["batch_in_epoch"]),
                    "cpu", optimizer=optimizer2, epoch=1,
                    start_batch=state["batch_in_epoch"],
                    global_step=state["global_step"],
                    initial_accumulator=state["train_accumulator"],
                    progress_every=2,
                )
            self.assertAlmostEqual(float(resumed2.w.detach()), float(reference.w.detach()), places=7)
            self.assertEqual(full["samples"], after["samples"])
            self.assertEqual(full["global_step"], after["global_step"])
            self.assertEqual(full["skipped_empty_batches"], after["skipped_empty_batches"])
            self.assertAlmostEqual(full["total"], after["total"], places=7)
            self.assertIn('"event": "progress"', out.getvalue())


if __name__ == "__main__":
    unittest.main()
