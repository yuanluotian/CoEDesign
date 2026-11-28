import argparse
import json
import random
from collections import Counter
from pathlib import Path

from training.trajectory_dataset import discover_trajectories, get_official_loader, validate_trajectory, write_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--loader-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-trajectories", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-examples", type=int, default=5)
    parser.add_argument("--direction", choices=("reverse", "forward"), default="reverse")
    parser.add_argument("--allowed-operations", nargs="+", choices=("removal", "extension", "replacement"), default=("removal", "extension", "replacement"))
    parser.add_argument("--invalid-site-policy", choices=("raise", "skip"), default="raise")
    parser.add_argument("--invalid-trajectory-policy", choices=("raise", "skip"), default="raise")
    parser.add_argument("--invalid-report", type=Path)
    args = parser.parse_args()
    all_paths = discover_trajectories(args.dataset_root)
    if not all_paths:
        raise ValueError("No compact_v3 trajectory.json files were found")
    if args.limit_trajectories > 0:
        rng = random.Random(args.seed)
        all_paths = sorted(rng.sample(all_paths, k=min(len(all_paths), args.limit_trajectories)))
    loader = get_official_loader(args.loader_root)
    choices = {"removal": 0, "extension": 1, "replacement": 2}
    records = []
    counters = Counter()
    errors = []
    for index, path in enumerate(all_paths, start=1):
        trajectory_errors = []
        try:
            sample, statistics = validate_trajectory(
                path,
                loader,
                args.direction,
                tuple(choices[x] for x in args.allowed_operations),
                invalid_site_policy=args.invalid_site_policy,
                invalid_records=trajectory_errors,
            )
        except (ValueError, KeyError, IndexError, FileNotFoundError) as exc:
            if args.invalid_trajectory_policy == "raise":
                raise
            counters["invalid_trajectories"] += 1
            errors.append({
                "reason": "trajectory_validation_failed",
                "trajectory_dir": str(path.resolve()),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            continue
        records.extend(sample)
        counters.update(statistics)
        errors.extend(trajectory_errors)
        if index % 100 == 0:
            print(json.dumps({
                "inspected": index,
                "indexed": len(records),
                "invalid_site_transitions": counters["invalid_site_transitions"],
                "invalid_trajectories": counters["invalid_trajectories"],
            }, ensure_ascii=False), flush=True)
    if not records:
        raise ValueError("No trainable transitions after validating and filtering the trajectories")
    split_counts = write_index(records, args.output, args.seed)
    invalid_report = args.invalid_report or args.output.with_suffix(".invalid.jsonl")
    invalid_report.parent.mkdir(parents=True, exist_ok=True)
    with invalid_report.open("w", encoding="utf-8") as handle:
        for error in errors:
            handle.write(json.dumps(error, ensure_ascii=False) + "\n")
    summary = {
        "dataset_root": str(args.dataset_root),
        "trajectories_inspected": len(all_paths),
        "transitions_indexed": len(records),
        "training_direction": args.direction,
        "allowed_operations": list(args.allowed_operations),
        "split_counts": split_counts,
        "statistics": dict(counters),
        "invalid_site_policy": args.invalid_site_policy,
        "invalid_trajectory_policy": args.invalid_trajectory_policy,
        "invalid_records": len(errors),
        "invalid_report": str(invalid_report),
        "index": str(args.output),
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for sample in records[:max(0, args.print_examples)]:
        example = {key: sample[key] for key in (
            "pdb_id", "transition_index", "state_index", "state_atom_counts",
            "frame_coordinate_shape", "forward_operation", "forward_site_traj_ids",
            "inverse_operation", "inverse_site_traj_ids", "branch_uid", "noise_level",
        )}
        print(json.dumps({"inspection_example": example}, ensure_ascii=False))


if __name__ == "__main__":
    main()
