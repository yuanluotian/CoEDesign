import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler

from models.guidance import ModificationGuidanceNetwork
from models.unimol_docking_v2 import UniMolDockingV2FeatureExtractor
from pose.diffdock_runtime import DiffDockRuntime
from training.online_dataset import GuidanceOnlineDataset, collate_guidance
from training.trajectory_dataset import DIRECTION_LABELS, get_official_loader, read_index


def compute_losses(predictions, batch, site_weight=1.0, operation_weight=1.0, fragment_weight=0.2):
    atom_mask = batch["atom_mask"]
    site_labels = batch["site_target"]
    raw_site = F.binary_cross_entropy_with_logits(predictions["site_logits"], site_labels, reduction="none")
    positive = site_labels.sum(dim=1)
    negative = atom_mask.sum(dim=1).to(site_labels.dtype) - positive
    positive_weights = (negative / positive.clamp_min(1.0)).clamp(1.0, 10.0)
    per_atom_weight = torch.where(site_labels > 0.5, positive_weights[:, None], 1.0)
    site = ((raw_site * per_atom_weight * atom_mask).sum(dim=1) / (atom_mask.to(site_labels.dtype) * per_atom_weight).sum(dim=1).clamp_min(1)).mean()
    operation = F.cross_entropy(predictions["direction_logits"], batch["operation_target"])
    valid = batch["fragment_valid"] & (batch["operation_target"] != 0)
    fragment = F.mse_loss(predictions["fragment_vector"][valid], batch["fragment_target"][valid]) if bool(valid.any()) else predictions["fragment_vector"].sum() * 0
    total = site_weight * site + operation_weight * operation + fragment_weight * fragment
    return {"total": total, "site": site, "operation": operation, "fragment": fragment}


def metrics(predictions, batch):
    sites = predictions["site_logits"].masked_fill(~batch["atom_mask"], -1e8)
    top_index = sites.argmax(dim=1)
    hit = batch["site_target"].gather(1, top_index[:, None]).squeeze(1).float()
    direction_hit = (predictions["direction_logits"].argmax(dim=1) == batch["operation_target"]).float()
    return {"site_top1": float(hit.sum()), "operation_correct": float(direction_hit.sum()), "count": len(hit), "fragment_labeled": int(batch["fragment_valid"].sum().item())}


def move_batch(batch, device):
    result = {}
    for key, value in batch.items():
        if key == "trajectory":
            result[key] = {name: tensor.to(device) for name, tensor in value.items()}
        elif isinstance(value, torch.Tensor):
            result[key] = value.to(device)
        else:
            result[key] = value
    return result


class EpochBatchSampler(Sampler):
    """Deterministic shuffled batches, with O(1) fast-forward to a saved batch."""

    def __init__(self, dataset_size, batch_size, seed, epoch, start_batch=0):
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.start_batch = int(start_batch)
        self.total_batches = (self.dataset_size + self.batch_size - 1) // self.batch_size
        if not 0 <= self.start_batch <= self.total_batches:
            raise ValueError("Invalid batch position for resume")

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        for batch_index in range(self.start_batch, self.total_batches):
            start = batch_index * self.batch_size
            yield indices[start:start + self.batch_size]

    def __len__(self):
        return self.total_batches - self.start_batch


def capture_rng_state():
    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    name, keys, position, gaussian_present, gaussian_value = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian_present, gaussian_value))
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizer, epoch, settings, validation, training_state=None):
    """Write atomically so an interrupted save cannot destroy the prior checkpoint."""
    path = Path(path)
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "model_config": {"atom_feature_dim": 512, "trajectory_steps": 5, "fragment_dim": 2048},
        "direction_labels": DIRECTION_LABELS,
        "validation": validation,
        "training_config": settings,
    }
    if training_state is not None:
        payload["training_state"] = training_state
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def rotate_step_checkpoints(output_dir, keep=4):
    """Cap ALL checkpoint files: keep best.pt/last.pt and newest periodic steps."""
    output_dir = Path(output_dir)
    reserved = sum((output_dir / name).is_file() for name in ("best.pt", "last.pt"))
    available = max(0, keep - reserved)
    files = []
    for path in output_dir.glob("step_*.pt"):
        suffix = path.stem.removeprefix("step_")
        if suffix.isdigit():
            files.append((int(suffix), path))
    files.sort()
    for _, path in (files if available == 0 else files[:-available]):
        path.unlink()


def run_epoch(
    model, loader, device, optimizer=None, clip_grad=1.0, *,
    epoch=0, phase=None, progress_every=0, total_batches=None,
    start_batch=0, global_step=0, initial_accumulator=None, on_optimizer_step=None,
):
    model.train(optimizer is not None)
    phase = phase or ("train" if optimizer is not None else "val")
    if initial_accumulator is None:
        totals = {"total": 0.0, "site": 0.0, "operation": 0.0, "fragment": 0.0,
                  "site_top1": 0.0, "operation_correct": 0.0, "fragment_labeled": 0}
        samples = 0
        skipped_batches = 0
    else:
        totals = dict(initial_accumulator["totals"])
        samples = int(initial_accumulator["samples"])
        skipped_batches = int(initial_accumulator["skipped_empty_batches"])
    batches_done = int(start_batch)
    start_time = time.monotonic()
    if total_batches is None:
        total_batches = batches_done + len(loader)
    print(json.dumps({"event": "epoch_phase_start", "phase": phase, "epoch": epoch,
                      "batch": batches_done, "total_batches": total_batches,
                      "global_step": global_step}, ensure_ascii=False), flush=True)

    for raw in loader:
        batches_done += 1
        updated = False
        if raw is None:
            skipped_batches += 1
        else:
            batch = move_batch(raw, device)
            count = batch["atom_features"].shape[0]
            with torch.set_grad_enabled(optimizer is not None):
                prediction = model(batch["atom_features"], batch["trajectory"], atom_mask=batch["atom_mask"])
                losses = compute_losses(prediction, batch)
                if not torch.isfinite(losses["total"]):
                    raise FloatingPointError("Non-finite Guidance training loss")
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    losses["total"].backward()
                    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
                    optimizer.step()
                    global_step += 1
                    updated = True
            observations = metrics({key: value.detach() for key, value in prediction.items()}, batch)
            samples += count
            for key in ("total", "site", "operation", "fragment"):
                totals[key] += float(losses[key].detach().item()) * count
            for key in ("site_top1", "operation_correct", "fragment_labeled"):
                totals[key] += observations[key]

        if progress_every and (batches_done % progress_every == 0 or batches_done == total_batches):
            elapsed = max(time.monotonic() - start_time, 1e-6)
            completed_this_run = batches_done - start_batch
            seconds_per_batch = elapsed / max(completed_this_run, 1)
            print(json.dumps({
                "event": "progress", "phase": phase, "epoch": epoch,
                "batch": batches_done, "total_batches": total_batches,
                "percent": round(100.0 * batches_done / max(total_batches, 1), 2),
                "global_step": global_step, "samples": samples,
                "mean_loss": round(totals["total"] / samples, 6) if samples else None,
                "skipped_empty_batches": skipped_batches,
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(seconds_per_batch * max(total_batches - batches_done, 0), 1),
            }, ensure_ascii=False), flush=True)

        if updated and on_optimizer_step is not None:
            on_optimizer_step({
                "batch_in_epoch": batches_done,
                "global_step": global_step,
                "train_accumulator": {
                    "totals": dict(totals), "samples": samples,
                    "skipped_empty_batches": skipped_batches,
                },
            })

    if not samples:
        raise ValueError("Training/validation set has zero samples")
    return {
        **{key: totals[key] / samples for key in ("total", "site", "operation", "fragment")},
        "site_top1": totals["site_top1"] / samples,
        "direction_accuracy": totals["operation_correct"] / samples,
        "fragment_labeled": int(totals["fragment_labeled"]),
        "samples": samples,
        "global_step": global_step,
        "batches_processed": batches_done,
        "skipped_oversized_receptors": int(getattr(loader.dataset, "skipped_oversized_receptors", 0)),
        "skipped_esm_overlength": int(getattr(loader.dataset, "skipped_esm_overlength", 0)),
        "skipped_empty_batches": skipped_batches,
    }



def argument_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--loader-root", type=Path, default=Path("/data/coedesign/dataset_curation/src"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("/data/coedesign/CoEDesign/checkpoints"))
    parser.add_argument("--protein-pattern", default="/data/coedesign/dataset_curation/data/external/pdbbind_2020_crystal_docking/{pdb_id}/{pdb_id}_protein.pdb")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--clip-grad", type=float, default=1.0)
    parser.add_argument("--feature-device", default="cuda:0")
    parser.add_argument("--train-device", default="cuda:0")
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--pocket-radius", type=float, default=8.0)
    parser.add_argument("--max-pocket-atoms", type=int, default=256)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10, help="Print progress every N batches")
    parser.add_argument("--save-every", type=int, default=1000, help="Save periodic checkpoint every N optimizer updates")
    parser.add_argument("--max-checkpoints", type=int, default=4, help="Max total checkpoints including best.pt and last.pt")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from step_*.pt or last.pt")
    return parser


def group_safety(index_rows):
    directions = {row.get("direction") for row in index_rows}
    if directions != {"reverse"}:
        raise ValueError("Online inference training requires a reverse / denoising index")
    groups = {}
    for row in index_rows:
        previous = groups.setdefault(row["pdb_id"], row["split"])
        if previous != row["split"]:
            raise ValueError(f"PDB split leakage: {row['pdb_id']}")
        if row["operation_target"] not in (0, 1, 2):
            raise ValueError("Invalid reverse modification action")
    return len(groups)


def main():
    args = argument_parser().parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.log_every < 1 or args.save_every < 1 or args.max_checkpoints < 3:
        raise ValueError("Invalid training configuration")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    index_rows = read_index(args.index)
    if not index_rows:
        raise ValueError("Training index is empty")
    group_count = group_safety(index_rows)
    if args.train_limit < 0 or args.val_limit < 0 or args.test_limit < 0:
        raise ValueError("Limits must be nonnegative")
    runtime = DiffDockRuntime(checkpoint_root=args.checkpoint_root, device=args.feature_device)
    runtime.model.eval().requires_grad_(False)
    unimol = UniMolDockingV2FeatureExtractor(
        checkpoint_path=args.checkpoint_root / "unimol_docking_v2_240517.pt",
        dictionary_dir=args.checkpoint_root / "unimol_dicts",
        source_dir=args.project_root / "unimol",
        device=args.feature_device,
        pocket_radius=args.pocket_radius,
        max_pocket_atoms=args.max_pocket_atoms,
    )
    unimol.model.eval().requires_grad_(False)
    official_loader = get_official_loader(args.loader_root)
    datasets = {
        split: GuidanceOnlineDataset(
            args.index,
            split,
            runtime,
            unimol,
            args.loader_root,
            args.protein_pattern,
            sampling_steps=args.sampling_steps,
            seed=args.seed,
            loader=official_loader,
            rows=index_rows,
        )
        for split in ("train", "val", "test")
    }
    for split, limit in (("train", args.train_limit), ("val", args.val_limit), ("test", args.test_limit)):
        if limit:
            datasets[split].rows = datasets[split].rows[:limit]
    if not datasets["train"] or not datasets["val"]:
        raise ValueError("Train and val must both have samples")
    # Online features run inside this one process. No parallel DataLoader workers.
    loaders = {
        split: DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=0, collate_fn=collate_guidance,
            generator=torch.Generator().manual_seed(args.seed + 90000 + i),
        )
        for i, (split, dataset) in enumerate(datasets.items()) if split != "train" and dataset
    }
    model = ModificationGuidanceNetwork().to(args.train_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {
        "training_direction": "reverse",
        "feature_mode": "online_diffdock_unimol",
        "feature_device": args.feature_device,
        "train_device": args.train_device,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "seed": args.seed,
        "index": str(args.index.resolve()),
        "checkpoint_root": str(args.checkpoint_root),
        "sampling_steps": args.sampling_steps,
        "train_limit": args.train_limit,
        "val_limit": args.val_limit,
        "test_limit": args.test_limit,
        "num_pdb_groups": group_count,
    }
    best = math.inf
    history = []
    global_step = 0
    start_epoch = 1
    resume_batch = 0
    resume_accumulator = None
    resume_skip_counts = (0, 0)
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        training_state = checkpoint.get("training_state")
        if training_state is None:
            raise ValueError("This checkpoint lacks exact resume metadata; use a checkpoint created by this version")
        prior = checkpoint["training_config"]
        for key in ("index", "batch_size", "seed", "sampling_steps", "train_limit", "val_limit", "test_limit"):
            if prior.get(key) != settings[key]:
                raise ValueError(f"Resume configuration mismatch for {key}: {prior.get(key)} != {settings[key]}")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        global_step = int(training_state["global_step"])
        best = float(training_state["best_validation_loss"])
        history = list(training_state["history"])
        if training_state["phase"] == "train":
            start_epoch = int(training_state["epoch"])
            resume_batch = int(training_state["batch_in_epoch"])
            resume_accumulator = training_state["train_accumulator"]
            resume_skip_counts = (
                int(training_state.get("skipped_oversized_receptors", 0)),
                int(training_state.get("skipped_esm_overlength", 0)),
            )
        elif training_state["phase"] == "epoch_complete":
            start_epoch = int(training_state["epoch"]) + 1
        else:
            raise ValueError(f"Invalid resume phase: {training_state['phase']}")
        restore_rng_state(training_state["rng_state"])
        print(json.dumps({"event": "resume", "checkpoint": str(args.resume),
                          "epoch": start_epoch, "batch": resume_batch,
                          "global_step": global_step}, ensure_ascii=False), flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        datasets["train"].set_epoch(epoch)
        datasets["val"].set_epoch(0)
        first_batch = resume_batch if epoch == start_epoch else 0
        initial = resume_accumulator if epoch == start_epoch else None
        if first_batch:
            datasets["train"].skipped_oversized_receptors = resume_skip_counts[0]
            datasets["train"].skipped_esm_overlength = resume_skip_counts[1]
        sampler = EpochBatchSampler(len(datasets["train"]), args.batch_size, args.seed, epoch, start_batch=first_batch)
        train_loader = DataLoader(
            datasets["train"], batch_sampler=sampler, num_workers=0,
            collate_fn=collate_guidance,
            generator=torch.Generator().manual_seed(args.seed + 50000 + epoch),
        )

        def on_optimizer_step(snapshot):
            if snapshot["global_step"] % args.save_every != 0:
                return
            state = {
                "phase": "train", "epoch": epoch,
                "batch_in_epoch": snapshot["batch_in_epoch"],
                "global_step": snapshot["global_step"],
                "train_accumulator": snapshot["train_accumulator"],
                "skipped_oversized_receptors": datasets["train"].skipped_oversized_receptors,
                "skipped_esm_overlength": datasets["train"].skipped_esm_overlength,
                "best_validation_loss": best, "history": list(history),
                "rng_state": capture_rng_state(),
            }
            filename = f"step_{snapshot['global_step']:09d}.pt"
            save_checkpoint(args.output / filename, model, optimizer, epoch, settings, None, training_state=state)
            rotate_step_checkpoints(args.output, keep=args.max_checkpoints)
            print(json.dumps({"event": "checkpoint_saved", "file": filename,
                              "global_step": snapshot["global_step"],
                              "max_checkpoints": args.max_checkpoints}, ensure_ascii=False), flush=True)

        training = run_epoch(
            model, train_loader, args.train_device, optimizer=optimizer,
            clip_grad=args.clip_grad, epoch=epoch, phase="train",
            progress_every=args.log_every, total_batches=sampler.total_batches,
            start_batch=first_batch, global_step=global_step,
            initial_accumulator=initial, on_optimizer_step=on_optimizer_step,
        )
        global_step = training["global_step"]
        validation = run_epoch(
            model, loaders["val"], args.train_device,
            epoch=epoch, phase="val", progress_every=args.log_every,
            global_step=global_step,
        )
        row = {"epoch": epoch, "train": training, "val": validation}
        history.append(row)
        is_best = validation["total"] < best
        if is_best:
            best = validation["total"]
        complete_state = {
            "phase": "epoch_complete", "epoch": epoch,
            "batch_in_epoch": sampler.total_batches, "global_step": global_step,
            "best_validation_loss": best, "history": list(history),
            "rng_state": capture_rng_state(),
        }
        save_checkpoint(args.output / "last.pt", model, optimizer, epoch, settings, validation, training_state=complete_state)
        if is_best:
            save_checkpoint(args.output / "best.pt", model, optimizer, epoch, settings, validation, training_state=complete_state)
        rotate_step_checkpoints(args.output, keep=args.max_checkpoints)
        (args.output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
        resume_batch = 0
        resume_accumulator = None
    test = None
    if "test" in loaders:
        datasets["test"].set_epoch(0)
        payload = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        test = run_epoch(model, loaders["test"], args.train_device)
        (args.output / "test_metrics.json").write_text(json.dumps(test, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best_validation_loss": best, "best_checkpoint": str(args.output / "best.pt"), "test": test}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
