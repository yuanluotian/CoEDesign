from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_CHECKPOINT_ROOT = Path("/data/coedesign/CoEDesign/checkpoints")
DEFAULT_RTMSCORE_NAME = "Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth"
DEFAULT_BRANCH_LIBRARY = Path("/data/coedesign/dataset_curation/data/processed/branch_library")
def argument_parser():
    parser = argparse.ArgumentParser(description="Run one CoEDesign inference step with the existing model modules")
    parser.add_argument("--protein", type=Path, required=True)
    parser.add_argument("--ligand", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--unimol-checkpoint", type=Path)
    parser.add_argument("--guidance-checkpoint", type=Path)
    parser.add_argument("--selection-mode", choices=("guided", "random"), default="guided")
    parser.add_argument("--rtmscore-floor", type=float, default=10.0)
    parser.add_argument("--rtmscore-max-drop", type=float, default=15.0)
    parser.add_argument("--alignment-retries", type=int, default=1)
    parser.add_argument("--no-pose-filter", action="store_true")
    parser.add_argument("--rtmscore-checkpoint", type=Path)
    parser.add_argument("--unimol-source", type=Path)
    parser.add_argument("--branch-library", type=Path)
    parser.add_argument("--branch-pool-size", type=int, default=4096)
    parser.add_argument("--max-branches", type=int, default=32)
    parser.add_argument("--max-sites", type=int, default=16)
    parser.add_argument("--max-reaction-attempts", type=int, default=256)
    parser.add_argument("--output", type=Path, default=Path("outputs/coedesign_single_step"))
    parser.add_argument("--route-index", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--pocket-reference-ligand", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-steps", type=int, default=20)
    parser.add_argument("--min-product-atoms", type=int, default=2)
    parser.add_argument("--min-surviving-fraction", type=float, default=0.5)
    parser.add_argument("--alignment-maxiter", type=int, default=30)
    parser.add_argument("--check-only", action="store_true")
    return parser


def resolve_paths(args, project_root=None):
    root = Path(project_root or Path(__file__).resolve().parent).resolve()
    checkpoint_root = args.checkpoint_root.expanduser().resolve()
    protein = args.protein.expanduser().resolve()
    ligand = args.ligand.expanduser().resolve()
    route = args.route.expanduser().resolve()
    output = args.output.expanduser().resolve()
    unimol_checkpoint = (
        args.unimol_checkpoint.expanduser().resolve()
        if args.unimol_checkpoint is not None
        else checkpoint_root / "unimol_docking_v2_240517.pt"
    )
    rtmscore_checkpoint = (
        args.rtmscore_checkpoint.expanduser().resolve()
        if args.rtmscore_checkpoint is not None
        else checkpoint_root / DEFAULT_RTMSCORE_NAME
    )
    unimol_source = (
        args.unimol_source.expanduser().resolve()
        if args.unimol_source is not None
        else root / "unimol"
    )
    branch_library = (
        args.branch_library.expanduser().resolve()
        if args.branch_library is not None
        else (DEFAULT_BRANCH_LIBRARY.resolve() if (DEFAULT_BRANCH_LIBRARY / "branch_library.sqlite3").is_file() else None)
    )
    pocket_reference = getattr(args, "pocket_reference_ligand", None)
    pocket_reference = pocket_reference.expanduser().resolve() if pocket_reference is not None else ligand
    return {
        "root": root,
        "protein": protein,
        "ligand": ligand,
        "route": route,
        "checkpoint_root": checkpoint_root,
        "unimol_checkpoint": unimol_checkpoint,
        "guidance_checkpoint": getattr(args, "guidance_checkpoint", None).expanduser().resolve() if getattr(args, "guidance_checkpoint", None) else None,
        "rtmscore_checkpoint": rtmscore_checkpoint,
        "dictionary_dir": checkpoint_root / "unimol_dicts",
        "unimol_source": unimol_source,
        "branch_library": branch_library,
        "pocket_reference_ligand": pocket_reference,
        "output": output,
    }


def inspect_inputs(args, paths):
    file_paths = {
        "protein": paths["protein"],
        "ligand": paths["ligand"],
        "pocket_reference_ligand": paths["pocket_reference_ligand"],
        "diffdock_config": paths["checkpoint_root"] / "score_model" / "model_parameters.yml",
        "diffdock_weights": paths["checkpoint_root"] / "score_model" / "best_ema_inference_epoch_model.pt",
        "unimol_checkpoint": paths["unimol_checkpoint"],
        "rtmscore_checkpoint": paths["rtmscore_checkpoint"],
        "molecule_dictionary": paths["dictionary_dir"] / "dict_mol.txt",
        "pocket_dictionary": paths["dictionary_dir"] / "dict_pkt.txt",
        "unimol_source": paths["unimol_source"] / "models" / "docking_pose_v2.py",
    }
    for script in (
        "run_diffdock_pose.py",
        "run_unimol_guidance.py",
        "prepare_1a4m_route.py",
        "run_synthesis_route.py",
        "run_pose_alignment.py",
        "run_rtmscore.py",
    ):
        file_paths[script] = paths["root"] / script
    if paths["guidance_checkpoint"] is not None:
        file_paths["guidance_checkpoint"] = paths["guidance_checkpoint"]
    elif args.selection_mode == "guided":
        raise ValueError("Guided inference requires --guidance-checkpoint")
    if not math.isfinite(args.rtmscore_floor) or not math.isfinite(args.rtmscore_max_drop) or args.rtmscore_max_drop < 0 or args.alignment_retries < 0:
        raise ValueError("Invalid pose acceptance parameters")
    if paths["branch_library"] is not None:
        library = paths["branch_library"]
        file_paths["branch_library"] = (library / "branch_library.sqlite3") if library.is_dir() else library
    report = {name: {"path": str(path), "exists": path.is_file()} for name, path in file_paths.items()}
    if paths["route"].is_dir():
        routes = sorted(paths["route"].glob("route_*.json"))
    elif paths["route"].is_file() and paths["route"].suffix.lower() == ".json":
        routes = [paths["route"]]
    else:
        routes = []
    report["route"] = {
        "path": str(paths["route"]),
        "exists": len(routes) > 0,
        "route_count": len(routes),
        "selected_index": args.route_index,
        "selected_file": str(routes[args.route_index]) if 0 <= args.route_index < len(routes) else None,
    }
    if args.steps < 1:
        raise ValueError("steps must be >= 1")
    if args.sampling_steps < 5 or args.route_index < 0 or args.alignment_maxiter < 1:
        raise ValueError("sampling_steps must be >=5, route_index >=0, and alignment_maxiter >=1")
    if args.min_product_atoms < 1 or not 0 < args.min_surviving_fraction <= 1:
        raise ValueError("Invalid synthesis route editing constraints")
    if args.branch_pool_size < 1 or args.max_branches < 1 or args.max_sites < 1 or args.max_reaction_attempts < 1:
        raise ValueError("Invalid branch sampling parameters")
    if paths["ligand"].suffix.lower() != ".sdf" or paths["protein"].suffix.lower() != ".pdb":
        raise ValueError("Expected --protein .pdb and --ligand .sdf")
    return report


def require_inputs(report):
    missing = [name for name, item in report.items() if not item["exists"]]
    if missing:
        raise FileNotFoundError("Missing required resources: " + ", ".join(missing))
    if report["route"]["selected_file"] is None:
        raise ValueError("--route-index does not select an available route")


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def last_json(stdout):
    decoder = json.JSONDecoder()
    for index in (i for i, character in enumerate(stdout) if character == "{"):
        try:
            value, consumed = decoder.raw_decode(stdout[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and not stdout[index + consumed:].strip():
            return value
    raise ValueError("Stage did not return a valid final JSON object")


def invoke_stage(stage, command, project_root, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[{stage}] {' '.join(command)}", flush=True)
    captured = []
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command,
            cwd=str(project_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                captured.append(line)
            returncode = process.wait()
    if returncode:
        raise RuntimeError(f"{stage} exited with code {returncode}; see {log_path}")
    return "".join(captured)


def run_pipeline(args, project_root=None, runner=None):
    paths = resolve_paths(args, project_root)
    inspection = inspect_inputs(args, paths)
    if args.check_only:
        report = {"requirements": inspection, "ready": all(entry["exists"] for entry in inspection.values()) and inspection["route"]["selected_file"] is not None}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    require_inputs(inspection)
    output = paths["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Select a new --output path")
    output.mkdir(parents=True, exist_ok=True)
    selected_route = Path(inspection["route"]["selected_file"])
    summary_path = output / "inference_summary.json"
    summary = {
        "status": "running",
        "pipeline": "CoEDesign single-step inference",
        "guidance_status": str(paths["guidance_checkpoint"]) if paths["guidance_checkpoint"] is not None else "random_initialization_not_trained",
        "selection_mode": args.selection_mode,
        "pose_filter": {"enabled": not args.no_pose_filter, "floor": args.rtmscore_floor, "max_drop": args.rtmscore_max_drop},
        "coordinates_taken_from_route": False,
        "stereochemistry_considered": False,
        "inputs": {name: str(paths[name]) for name in ("protein", "ligand", "route", "checkpoint_root")},
        "selected_route": str(selected_route),
        "stages": {},
        "artifacts": {},
    }
    write_json(summary_path, summary)
    current_stage = None
    runner = runner or invoke_stage

    def stage(name, arguments, expected_files=()):
        nonlocal current_stage
        current_stage = name
        log_path = output / "logs" / f"{name}.log"
        summary["stages"][name] = {"status": "running", "log": str(log_path)}
        write_json(summary_path, summary)
        command = [sys.executable, "-u", str(paths["root"] / arguments[0]), *map(str, arguments[1:])]
        stdout = runner(name, command, paths["root"], log_path)
        missing = [str(path) for path in expected_files if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{name} did not produce required outputs: {missing}")
        summary["stages"][name]["status"] = "completed"
        write_json(summary_path, summary)
        return stdout

    try:
        pose_dir = output / "pose"
        stage(
            "pose_evolution",
            [
                "run_diffdock_pose.py", "--protein", paths["protein"], "--ligand", paths["ligand"],
                "--checkpoint-root", paths["checkpoint_root"], "--output-dir", pose_dir,
                "--device", args.device, "--seed", args.seed, "--sampling-steps", args.sampling_steps,
                "--stage", "pose",
            ],
            [pose_dir / "refined_pose.sdf", pose_dir / "trajectory_features.npz", pose_dir / "pose_summary.json"],
        )
        pose_summary = read_json(pose_dir / "pose_summary.json")
        if int(pose_summary.get("ligand_atoms", 0)) <= 0:
            raise ValueError("Pose Evolution returned an invalid ligand atom count")
        summary["stages"]["pose_evolution"].update({
            "accepted_updates": pose_summary.get("accepted_updates"),
            "stop_reason": pose_summary.get("stop_reason"),
        })
        summary["artifacts"]["refined_sdf"] = str(pose_dir / "refined_pose.sdf")
        summary["artifacts"]["trajectory"] = str(pose_dir / "trajectory_features.npz")
        write_json(summary_path, summary)

        guidance_dir = output / "guidance"
        guidance_args = [
                "run_unimol_guidance.py", "--protein", paths["protein"], "--ligand", pose_dir / "refined_pose.sdf",
                "--trajectory", pose_dir / "trajectory_features.npz", "--checkpoint", paths["unimol_checkpoint"],
                "--dictionary-dir", paths["dictionary_dir"], "--source-dir", paths["unimol_source"],
                "--device", args.device, "--seed", args.seed, "--output-dir", guidance_dir,
        ]
        if paths["guidance_checkpoint"] is not None:
            guidance_args.extend(["--guidance-checkpoint", paths["guidance_checkpoint"]])
        stage(
            "modification_guidance", guidance_args,
            [guidance_dir / "unimol_atom_features.npz", guidance_dir / "guidance_predictions.npz"],
        )
        summary["artifacts"]["unimol_atom_features"] = str(guidance_dir / "unimol_atom_features.npz")
        summary["artifacts"]["guidance_predictions"] = str(guidance_dir / "guidance_predictions.npz")
        write_json(summary_path, summary)

        route_input = paths["route"]
        if route_input.is_file():
            route_input_dir = output / "route_input"
            route_input_dir.mkdir(parents=True, exist_ok=True)
            route_filename = "route_0000.json"
            shutil.copyfile(route_input, route_input_dir / route_filename)
        else:
            route_input_dir = route_input
            route_filename = selected_route.name
        prepared_dir = output / "route_prepared"
        stage(
            "route_preparation",
            [
                "prepare_1a4m_route.py", "--route-dir", route_input_dir,
                "--ligand-sdf", pose_dir / "refined_pose.sdf", "--original-sdf", paths["ligand"],
                "--output", prepared_dir,
            ],
            [prepared_dir / route_filename, prepared_dir / "original_reference_xyz.npz", prepared_dir / "route_preparation_report.json"],
        )
        prepared_route = prepared_dir / route_filename
        summary["artifacts"]["prepared_route"] = str(prepared_route)
        write_json(summary_path, summary)

        edit_dir = output / "route_edit"
        edit_args = [
            "run_synthesis_route.py", "--ligand", pose_dir / "refined_pose.sdf",
            "--original-sdf", paths["ligand"], "--trajectory", pose_dir / "trajectory_features.npz",
            "--guidance", guidance_dir / "guidance_predictions.npz", "--route", prepared_route,
            "--guidance-status", summary["guidance_status"],
            "--scan", "--branch-pool-size", args.branch_pool_size,
            "--max-branches", args.max_branches, "--max-sites", args.max_sites,
            "--max-reaction-attempts", args.max_reaction_attempts,
            "--min-product-atoms", args.min_product_atoms,
            "--min-surviving-fraction", args.min_surviving_fraction,
            "--seed", args.seed, "--output", edit_dir,
        ]
        if args.selection_mode == "random":
            edit_args.append("--sample-actions")
        if paths["branch_library"] is not None:
            edit_args.extend(["--branch-library", paths["branch_library"]])
        state_file = getattr(args, "state_file", None)
        if state_file is not None:
            edit_args.extend(["--state-file", state_file])
        edit_stdout = stage("synthesis_route_editing", edit_args)
        edit_report = last_json(edit_stdout)
        summary["stages"]["synthesis_route_editing"].update({
            "edit_status": edit_report.get("status"),
            "operation": edit_report.get("operation"),
            "product_smiles": edit_report.get("product_smiles"),
        })
        if edit_report.get("status") != "accepted":
            summary["status"] = "rejected_no_valid_reaction"
            write_json(summary_path, summary)
            return summary
        required_edit_files = ["edited_ligand_unaligned.sdf", "edited_route.json", "edit_metadata.json"]
        if args.steps > 1:
            required_edit_files.append("next_state.json")
        for file in required_edit_files:
            if not (edit_dir / file).is_file():
                raise FileNotFoundError(edit_dir / file)
        if not edit_report.get("route_validation_valid"):
            raise ValueError("Synthesis route internal validation failed")
        summary["artifacts"].update({
            "edited_sdf": str(edit_dir / "edited_ligand_unaligned.sdf"),
            "edited_route": str(edit_dir / "edited_route.json"),
            "atom_state": str(edit_dir / "next_state.json") if (edit_dir / "next_state.json").is_file() else None,
        })
        write_json(summary_path, summary)

        summary["alignment_attempts"] = []
        for attempt in range(args.alignment_retries + 1):
            suffix = "" if attempt == 0 else f"_retry_{attempt}"
            alignment_dir = output / f"alignment{suffix}"
            alignment_stage = f"pose_alignment{suffix}"
            stage(
                alignment_stage,
                [
                    "run_pose_alignment.py", "--source-sdf", pose_dir / "refined_pose.sdf",
                    "--original-sdf", paths["ligand"], "--edited-sdf", edit_dir / "edited_ligand_unaligned.sdf",
                    "--metadata", edit_dir / "edit_metadata.json", "--reference-xyz", prepared_dir / "original_reference_xyz.npz",
                    "--trajectory", pose_dir / "trajectory_features.npz", "--protein", paths["protein"],
                    "--seed", args.seed + 1009 * attempt, "--maxiter", args.alignment_maxiter, "--output", alignment_dir,
                    "--fit-refined-pose",
                ],
                [alignment_dir / "aligned_ligand.sdf", alignment_dir / "alignment_report.json"],
            )
            alignment_report = read_json(alignment_dir / "alignment_report.json")
            summary["stages"][alignment_stage].update({
                "accepted": bool(alignment_report.get("accepted", False)),
                "method": alignment_report.get("method"),
                "torsion_optimization_runs": alignment_report.get("torsion_optimization_runs"),
            })
            record = {"attempt": attempt + 1, "alignment": str(alignment_dir), "accepted": False}
            summary["alignment_attempts"].append(record)
            if not alignment_report.get("accepted", False):
                record["reason"] = "rejected_pose_alignment"
                write_json(summary_path, summary)
                continue
            score_path = output / f"rtmscore{suffix}" / "scores.json"
            aligned_path = alignment_dir / "aligned_ligand.sdf"
            refined_path = pose_dir / "refined_pose.sdf"
            stage(
                f"rtmscore{suffix}",
                [
                    "run_rtmscore.py", "--checkpoint", paths["rtmscore_checkpoint"],
                    "--protein", paths["protein"], "--reference-ligand", paths["pocket_reference_ligand"],
                    "--ligand", aligned_path, refined_path, "--device", args.device,
                    "--output", score_path,
                ],
                [score_path],
            )
            scoring = read_json(score_path)
            scores = {Path(item["path"]).resolve(): float(item["score"]) for item in scoring["ranking"]}
            score = scores[aligned_path.resolve()]
            reference_score = scores[refined_path.resolve()]
            from pose.validation import evaluate_score_thresholds
            decision = evaluate_score_thresholds(score, reference_score, floor=args.rtmscore_floor, max_drop=args.rtmscore_max_drop)
            accepted = decision["accepted"] or (args.no_pose_filter and math.isfinite(score) and math.isfinite(reference_score))
            record.update({"rtmscore": score, "reference_rtmscore": reference_score,
                           "thresholds_passed": decision["accepted"], "accepted": accepted,
                           "reason": None if accepted else decision["reason"]})
            summary["rtmscore"] = score
            summary["reference_rtmscore"] = reference_score
            write_json(summary_path, summary)
            if accepted:
                summary["stages"]["pose_alignment"]["accepted_attempt"] = attempt + 1
                summary["stages"]["pose_alignment"]["accepted"] = True
                summary["stages"]["pose_alignment"]["method"] = alignment_report.get("method")
                summary["artifacts"]["aligned_sdf"] = str(aligned_path)
                break
        else:
            summary["status"] = "rejected_pose_alignment" if record["reason"] == "rejected_pose_alignment" else "rejected_rtmscore"
            write_json(summary_path, summary)
            return summary
        final_sdf = output / "final_ligand.sdf"
        final_route = output / "final_route.json"
        shutil.copyfile(alignment_dir / "aligned_ligand.sdf", final_sdf)
        shutil.copyfile(edit_dir / "edited_route.json", final_route)
        summary["status"] = "completed"
        summary["rtmscore"] = score
        summary["artifacts"].update({
            "final_ligand": str(final_sdf),
            "final_route": str(final_route),
            "rtmscore_scores": str(score_path),
        })
        write_json(summary_path, summary)
        return summary
    except Exception as error:
        summary["status"] = "failed"
        summary["failed_stage"] = current_stage
        summary["error"] = f"{type(error).__name__}: {error}"
        if current_stage is not None and current_stage in summary["stages"]:
            summary["stages"][current_stage]["status"] = "failed"
        write_json(summary_path, summary)
        raise



def molecule_smiles(path):
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    molecule = next((item for item in supplier if item is not None), None)
    if molecule is None:
        raise ValueError(f"Cannot read an RDKit molecule from {path}")
    molecule = Chem.RemoveHs(molecule)
    from synthesis.chemical_identity import canonical_smiles
    return canonical_smiles(molecule)


def run_multistep_pipeline(args, project_root=None, runner=None):
    if args.steps < 2:
        raise ValueError("Multi-step inference requires --steps >= 2")
    paths = resolve_paths(args, project_root)
    inspection = inspect_inputs(args, paths)
    if args.check_only:
        report = {
            "requirements": inspection,
            "ready": all(item["exists"] for item in inspection.values()) and inspection["route"]["selected_file"] is not None,
            "requested_steps": args.steps,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    require_inputs(inspection)
    output = paths["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}. Select a new --output path")
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "inference_summary.json"
    summary = {
        "status": "running",
        "pipeline": "CoEDesign multi-step inference",
        "requested_steps": args.steps,
        "completed_steps": 0,
        "selection_mode": args.selection_mode,
        "pose_filter": {"enabled": not args.no_pose_filter, "floor": args.rtmscore_floor, "max_drop": args.rtmscore_max_drop},
        "guidance_status": str(paths["guidance_checkpoint"]) if paths["guidance_checkpoint"] is not None else "random_initialization_not_trained",
        "coordinates_taken_from_route": False,
        "stereochemistry_considered": False,
        "inputs": {name: str(paths[name]) for name in ("protein", "ligand", "route", "checkpoint_root")},
        "pocket_reference_ligand": str(paths["pocket_reference_ligand"]),
        "steps": [],
        "artifacts": {},
    }
    write_json(summary_path, summary)
    current_ligand = paths["ligand"]
    current_route = paths["route"]
    current_state = None
    seen_smiles = {molecule_smiles(current_ligand)}
    try:
        for iteration in range(1, args.steps + 1):
            step_output = output / f"step_{iteration:03d}"
            step_args = copy.copy(args)
            step_args.ligand = current_ligand
            step_args.route = current_route
            step_args.output = step_output
            step_args.route_index = args.route_index if iteration == 1 else 0
            step_args.seed = args.seed + iteration - 1
            step_args.state_file = current_state
            step_args.pocket_reference_ligand = paths["pocket_reference_ligand"]
            entry = {
                "iteration": iteration,
                "input_ligand": str(current_ligand),
                "input_route": str(current_route),
                "state_file": str(current_state) if current_state is not None else None,
                "output": str(step_output),
                "status": "running",
            }
            summary["steps"].append(entry)
            write_json(summary_path, summary)
            step_result = run_pipeline(step_args, project_root, runner=runner)
            entry["status"] = step_result["status"]
            entry["summary_path"] = str(step_output / "inference_summary.json")
            if step_result["status"] != "completed":
                summary["status"] = "stopped_early"
                summary["stop_reason"] = step_result["status"]
                summary["stopped_at_step"] = iteration
                break
            final_ligand = Path(step_result["artifacts"]["final_ligand"])
            final_route = Path(step_result["artifacts"]["final_route"])
            next_state = step_output / "route_edit" / "next_state.json"
            if not next_state.is_file():
                raise FileNotFoundError(f"Step {iteration} did not save atom lineage state: {next_state}")
            new_smiles = molecule_smiles(final_ligand)
            if new_smiles in seen_smiles:
                entry["status"] = "rejected_revisited_molecule"
                summary["status"] = "stopped_early"
                summary["stop_reason"] = "revisited_molecule"
                summary["stopped_at_step"] = iteration
                break
            lineage = read_json(next_state)
            if lineage.get("ligand_smiles") != new_smiles or lineage.get("iteration") != iteration:
                raise ValueError(f"Step {iteration} atom lineage is inconsistent with aligned ligand")
            entry.update({
                "status": "completed",
                "final_ligand": str(final_ligand),
                "final_route": str(final_route),
                "atom_state": str(next_state),
                "smiles": new_smiles,
                "rtmscore": step_result["rtmscore"],
                "reference_rtmscore": step_result["reference_rtmscore"],
                "edit_operation": step_result["stages"]["synthesis_route_editing"].get("operation"),
                "pose_alignment_method": step_result["stages"]["pose_alignment"].get("method"),
            })
            seen_smiles.add(new_smiles)
            current_ligand = final_ligand
            current_route = final_route
            current_state = next_state
            summary["completed_steps"] = iteration
            summary["rtmscore"] = step_result["rtmscore"]
            summary["artifacts"] = {
                "final_ligand": str(output / "final_ligand.sdf"),
                "final_route": str(output / "final_route.json"),
                "final_atom_state": str(output / "final_atom_state.json"),
                "last_step_summary": str(step_output / "inference_summary.json"),
            }
            shutil.copyfile(final_ligand, output / "final_ligand.sdf")
            shutil.copyfile(final_route, output / "final_route.json")
            shutil.copyfile(next_state, output / "final_atom_state.json")
            write_json(summary_path, summary)
        else:
            summary["status"] = "completed"
        write_json(summary_path, summary)
        return summary
    except Exception as error:
        summary["status"] = "failed"
        summary["failed_step"] = len(summary["steps"])
        summary["error"] = f"{type(error).__name__}: {error}"
        if summary["steps"]:
            summary["steps"][-1]["status"] = "failed"
        write_json(summary_path, summary)
        raise


def main():
    parser = argument_parser()
    args = parser.parse_args()
    result = run_multistep_pipeline(args) if args.steps > 1 else run_pipeline(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result.get("status") not in {"completed", "running", "stopped_early"} and not args.check_only:
        raise SystemExit(2)
    if args.check_only and not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
