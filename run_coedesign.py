from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BRANCH_POOL_SIZE = 4096
MAX_BRANCHES = 32
RTMSCORE_FLOOR = 10.0
RTMSCORE_MAX_DROP = 15.0


def argument_parser():
    parser = argparse.ArgumentParser(description="CoEDesign ligand optimization")
    parser.add_argument("--protein", type=Path, required=True)
    parser.add_argument("--ligand", type=Path, required=True)
    parser.add_argument("--route", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/inference")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-root", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--branch-library", type=Path, default=ROOT / "data/demo/branch_library")
    parser.add_argument("--guidance-checkpoint", type=Path)
    parser.add_argument("--selection-mode", choices=("guided", "random"), default="guided")
    parser.add_argument("--check-only", action="store_true")
    return parser


def resolve_paths(args, project_root=None):
    root = Path(project_root or ROOT).resolve()
    checkpoints = args.checkpoint_root.expanduser().resolve()
    guidance = args.guidance_checkpoint
    if guidance is None and args.selection_mode == "guided":
        guidance = checkpoints / "Modification-Guidance-Decoder/coedesign_guidance.pt"
    return {
        "root": root,
        "protein": args.protein.expanduser().resolve(),
        "ligand": args.ligand.expanduser().resolve(),
        "route": args.route.expanduser().resolve(),
        "output": args.output.expanduser().resolve(),
        "checkpoint_root": checkpoints,
        "unimol_checkpoint": checkpoints / "Uni-Mol-Docking-V2/unimol_docking_v2_240517.pt",
        "dictionary_dir": checkpoints / "Uni-Mol-Docking-V2/unimol_dicts",
        "unimol_source": root / "unimol",
        "rtmscore_checkpoint": checkpoints / "RTMScore/Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth",
        "guidance_checkpoint": guidance.expanduser().resolve() if guidance else None,
        "branch_library": args.branch_library.expanduser().resolve(),
        "pocket_reference_ligand": Path(getattr(args, "pocket_reference_ligand", args.ligand)).resolve(),
    }


def inspect_inputs(args, paths):
    checkpoints = paths["checkpoint_root"]
    files = {
        "protein": paths["protein"], "ligand": paths["ligand"],
        "pocket_reference_ligand": paths["pocket_reference_ligand"],
        "diffdock_config": checkpoints / "DiffDock-L/score_model/model_parameters.yml",
        "diffdock_weights": checkpoints / "DiffDock-L/score_model/best_ema_inference_epoch_model.pt",
        "unimol_checkpoint": paths["unimol_checkpoint"],
        "rtmscore_checkpoint": paths["rtmscore_checkpoint"],
        "molecule_dictionary": paths["dictionary_dir"] / "dict_mol.txt",
        "pocket_dictionary": paths["dictionary_dir"] / "dict_pkt.txt",
        "unimol_source": paths["unimol_source"] / "models/docking_pose_v2.py",
    }
    if paths["guidance_checkpoint"] is not None:
        files["guidance_checkpoint"] = paths["guidance_checkpoint"]
    library = paths["branch_library"]
    files["branch_library"] = library / "branch_library.sqlite3" if library.is_dir() else library
    route = paths["route"]
    routes = sorted(route.glob("route_*.json")) if route.is_dir() else [route] if route.is_file() and route.suffix.lower() == ".json" else []
    report = {name: {"path": str(path), "exists": path.is_file()} for name, path in files.items()}
    report["route"] = {"path": str(route), "exists": bool(routes), "selected_file": str(routes[0]) if routes else None}
    if args.steps < 1:
        raise ValueError("steps must be >= 1")
    if paths["protein"].suffix.lower() != ".pdb" or paths["ligand"].suffix.lower() != ".sdf":
        raise ValueError("Expected a protein PDB and ligand SDF")
    return report


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def last_json(stdout):
    decoder = json.JSONDecoder()
    for index, character in enumerate(stdout):
        if character == "{":
            try:
                value, consumed = decoder.raw_decode(stdout[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict) and not stdout[index + consumed:].strip():
                return value
    raise ValueError("Stage did not return a valid final JSON object")


def invoke_stage(stage, command, project_root, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    label = stage.replace("rtmscore", "pose_validation")
    print(f"[{label}]", flush=True)
    lines = []
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=project_root, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                lines.append(line)
            if process.wait():
                raise RuntimeError(f"{label} failed; see {log_path}")
    print(f"[{label}] completed", flush=True)
    return "".join(lines)


def prepare_run(args, paths):
    report = inspect_inputs(args, paths)
    missing = [name for name, item in report.items() if not item["exists"]]
    if args.check_only:
        return {"requirements": report, "ready": not missing, "requested_steps": args.steps}
    if missing:
        raise FileNotFoundError("Missing required resources: " + ", ".join(missing))
    output = paths["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    return Path(report["route"]["selected_file"])


def run_pipeline(args, project_root=None, runner=None):
    paths = resolve_paths(args, project_root)
    selected_route = prepare_run(args, paths)
    if args.check_only:
        return selected_route
    output = paths["output"]
    protein, ligand = paths["protein"], paths["ligand"]
    summary_path = output / "inference_summary.json"
    summary = {
        "status": "running", "pipeline": "CoEDesign single-step inference",
        "selection_mode": args.selection_mode,
        "guidance_status": str(paths["guidance_checkpoint"]) if paths["guidance_checkpoint"] else "random_initialization_not_trained",
        "pose_filter": {"enabled": True, "floor": RTMSCORE_FLOOR, "max_drop": RTMSCORE_MAX_DROP},
        "coordinates_taken_from_route": False, "stereochemistry_considered": False,
        "inputs": {name: str(paths[name]) for name in ("protein", "ligand", "route", "checkpoint_root")},
        "selected_route": str(selected_route), "stages": {}, "artifacts": {}, "alignment_attempts": [],
    }
    write_json(summary_path, summary)
    runner = runner or invoke_stage
    current_stage = None

    def stage(name, script, *arguments):
        nonlocal current_stage
        current_stage = name
        log = output / "logs" / f"{name}.log"
        summary["stages"][name] = {"status": "running", "log": str(log)}
        command = [sys.executable, "-u", str(paths["root"] / script), *map(str, arguments)]
        result = runner(name, command, paths["root"], log)
        summary["stages"][name]["status"] = "completed"
        return result

    def finish(status):
        summary["status"] = status
        write_json(summary_path, summary)
        return summary

    try:
        pose_dir = output / "pose"
        refined = pose_dir / "refined_pose.sdf"
        trajectory = pose_dir / "trajectory_features.npz"
        stage("pose_evolution", "run_diffdock_pose.py", "--protein", protein, "--ligand", ligand,
              "--checkpoint-root", paths["checkpoint_root"], "--output-dir", pose_dir,
              "--device", args.device, "--seed", args.seed, "--sampling-steps", 20)
        for file in (refined, trajectory):
            if not file.is_file():
                raise FileNotFoundError(file)
        pose = read_json(pose_dir / "pose_summary.json")
        if int(pose.get("ligand_atoms", 0)) <= 0:
            raise ValueError("Invalid refined ligand")
        summary["stages"]["pose_evolution"].update({"accepted_updates": pose.get("accepted_updates"), "stop_reason": pose.get("stop_reason")})
        summary["artifacts"].update(refined_sdf=str(refined), trajectory=str(trajectory))

        guidance_dir = output / "guidance"
        prediction = guidance_dir / "guidance_predictions.npz"
        guidance_args = ["--protein", protein, "--ligand", refined, "--trajectory", trajectory,
                         "--checkpoint", paths["unimol_checkpoint"], "--dictionary-dir", paths["dictionary_dir"],
                         "--source-dir", paths["unimol_source"], "--device", args.device,
                         "--seed", args.seed, "--output-dir", guidance_dir]
        if paths["guidance_checkpoint"]:
            guidance_args += ["--guidance-checkpoint", paths["guidance_checkpoint"]]
        stage("modification_guidance", "run_unimol_guidance.py", *guidance_args)
        if not prediction.is_file():
            raise FileNotFoundError(prediction)
        summary["artifacts"].update(unimol_atom_features=str(guidance_dir / "unimol_atom_features.npz"), guidance_predictions=str(prediction))

        route_input = output / "route_input"
        route_input.mkdir()
        shutil.copyfile(selected_route, route_input / "route_0000.json")
        prepared_dir = output / "route_prepared"
        prepared_route = prepared_dir / "route_0000.json"
        stage("route_preparation", "prepare_1a4m_route.py", "--route-dir", route_input,
              "--ligand-sdf", refined, "--original-sdf", ligand, "--output", prepared_dir)
        summary["artifacts"]["prepared_route"] = str(prepared_route)

        edit_dir = output / "route_edit"
        edited = edit_dir / "edited_ligand_unaligned.sdf"
        metadata = edit_dir / "edit_metadata.json"
        edit_args = ["--ligand", refined, "--original-sdf", ligand, "--trajectory", trajectory,
                     "--guidance", prediction, "--route", prepared_route, "--guidance-status", summary["guidance_status"],
                     "--scan", "--branch-library", paths["branch_library"], "--branch-pool-size", BRANCH_POOL_SIZE,
                     "--max-branches", MAX_BRANCHES, "--max-sites", 16, "--max-reaction-attempts", 256,
                     "--min-product-atoms", 2, "--min-surviving-fraction", 0.5,
                     "--seed", args.seed, "--output", edit_dir]
        if args.selection_mode == "random":
            edit_args.append("--sample-actions")
        if getattr(args, "state_file", None):
            edit_args += ["--state-file", args.state_file]
        edit = last_json(stage("synthesis_route_editing", "run_synthesis_route.py", *edit_args))
        summary["stages"]["synthesis_route_editing"].update(edit_status=edit.get("status"), operation=edit.get("operation"), product_smiles=edit.get("product_smiles"))
        if edit.get("status") != "accepted":
            return finish("rejected_no_valid_reaction")
        if not edit.get("route_validation_valid"):
            raise ValueError("Synthesis route validation failed")
        next_state = edit_dir / "next_state.json"
        for file in (edited, metadata, edit_dir / "edited_route.json"):
            if not file.is_file():
                raise FileNotFoundError(file)
        if args.steps > 1 and not next_state.is_file():
            raise FileNotFoundError(next_state)
        summary["artifacts"].update(edited_sdf=str(edited), edited_route=str(edit_dir / "edited_route.json"), atom_state=str(next_state) if next_state.is_file() else None)

        from pose.validation import evaluate_score_thresholds

        for attempt in range(2):
            suffix = "" if attempt == 0 else "_retry_1"
            alignment_dir = output / f"alignment{suffix}"
            aligned = alignment_dir / "aligned_ligand.sdf"
            name = f"pose_alignment{suffix}"
            stage(name, "run_pose_alignment.py", "--source-sdf", refined, "--original-sdf", ligand,
                  "--edited-sdf", edited, "--metadata", metadata,
                  "--reference-xyz", prepared_dir / "original_reference_xyz.npz", "--trajectory", trajectory,
                  "--protein", protein, "--seed", args.seed + 1009 * attempt, "--maxiter", 30,
                  "--output", alignment_dir, "--fit-refined-pose")
            alignment = read_json(alignment_dir / "alignment_report.json")
            summary["stages"][name].update(accepted=bool(alignment.get("accepted")), method=alignment.get("method"), torsion_optimization_runs=alignment.get("torsion_optimization_runs"))
            record = {"attempt": attempt + 1, "alignment": str(alignment_dir), "accepted": False}
            summary["alignment_attempts"].append(record)
            if not alignment.get("accepted"):
                record["reason"] = "rejected_pose_alignment"
                continue
            score_path = output / f"rtmscore{suffix}" / "scores.json"
            stage(f"rtmscore{suffix}", "run_rtmscore.py", "--checkpoint", paths["rtmscore_checkpoint"],
                  "--protein", protein, "--reference-ligand", paths["pocket_reference_ligand"],
                  "--ligand", aligned, refined, "--device", args.device, "--output", score_path)
            scores = {Path(item["path"]).resolve(): float(item["score"]) for item in read_json(score_path)["ranking"]}
            score, reference = scores[aligned.resolve()], scores[refined.resolve()]
            decision = evaluate_score_thresholds(score, reference, floor=RTMSCORE_FLOOR, max_drop=RTMSCORE_MAX_DROP)
            record.update(rtmscore=score, reference_rtmscore=reference, thresholds_passed=decision["accepted"], accepted=decision["accepted"], reason=None if decision["accepted"] else decision["reason"])
            summary.update(rtmscore=score, reference_rtmscore=reference)
            if decision["accepted"]:
                summary["stages"]["pose_alignment"].update(accepted_attempt=attempt + 1, accepted=True, method=alignment.get("method"))
                final_ligand, final_route = output / "final_ligand.sdf", output / "final_route.json"
                shutil.copyfile(aligned, final_ligand)
                shutil.copyfile(edit_dir / "edited_route.json", final_route)
                summary["artifacts"].update(aligned_sdf=str(aligned), final_ligand=str(final_ligand), final_route=str(final_route), rtmscore_scores=str(score_path))
                return finish("completed")
        return finish("rejected_pose_alignment" if record["reason"] == "rejected_pose_alignment" else "rejected_rtmscore")
    except Exception as error:
        summary.update(failed_stage=current_stage, error=f"{type(error).__name__}: {error}")
        if current_stage in summary["stages"]:
            summary["stages"][current_stage]["status"] = "failed"
        finish("failed")
        raise


def molecule_smiles(path):
    from rdkit import Chem
    from synthesis.chemical_identity import canonical_smiles

    molecule = next((mol for mol in Chem.SDMolSupplier(str(path), removeHs=False) if mol is not None), None)
    if molecule is None:
        raise ValueError(f"Cannot read molecule: {path}")
    return canonical_smiles(Chem.RemoveHs(molecule))


def run_multistep_pipeline(args, project_root=None, runner=None):
    if args.steps < 2:
        raise ValueError("Multi-step inference requires --steps >= 2")
    paths = resolve_paths(args, project_root)
    route = prepare_run(args, paths)
    if args.check_only:
        return route
    output, ligand = paths["output"], paths["ligand"]
    summary_path = output / "inference_summary.json"
    summary = {
        "status": "running", "pipeline": "CoEDesign multi-step inference", "requested_steps": args.steps,
        "completed_steps": 0, "selection_mode": args.selection_mode,
        "guidance_status": str(paths["guidance_checkpoint"]) if paths["guidance_checkpoint"] else "random_initialization_not_trained",
        "pose_filter": {"enabled": True, "floor": RTMSCORE_FLOOR, "max_drop": RTMSCORE_MAX_DROP},
        "coordinates_taken_from_route": False, "stereochemistry_considered": False,
        "inputs": {name: str(paths[name]) for name in ("protein", "ligand", "route", "checkpoint_root")},
        "pocket_reference_ligand": str(paths["pocket_reference_ligand"]), "steps": [], "artifacts": {},
    }
    write_json(summary_path, summary)
    state = None
    try:
        seen = {molecule_smiles(ligand)}
        for iteration in range(1, args.steps + 1):
            step = copy.copy(args)
            step.ligand, step.route, step.state_file = ligand, route, state
            step.output = output / f"step_{iteration:03d}"
            step.seed = args.seed + iteration - 1
            step.pocket_reference_ligand = paths["pocket_reference_ligand"]
            entry = {"iteration": iteration, "input_ligand": str(ligand), "input_route": str(route), "state_file": str(state) if state else None, "output": str(step.output), "status": "running"}
            summary["steps"].append(entry)
            result = run_pipeline(step, project_root, runner)
            entry.update(status=result["status"], summary_path=str(step.output / "inference_summary.json"))
            if result["status"] != "completed":
                summary.update(status="stopped_early", stop_reason=result["status"], stopped_at_step=iteration)
                break
            artifacts = result["artifacts"]
            new_ligand, new_route = Path(artifacts["final_ligand"]), Path(artifacts["final_route"])
            new_state = step.output / "route_edit/next_state.json"
            smiles = molecule_smiles(new_ligand)
            if smiles in seen:
                entry["status"] = "rejected_revisited_molecule"
                summary.update(status="stopped_early", stop_reason="revisited_molecule", stopped_at_step=iteration)
                break
            lineage = read_json(new_state)
            if lineage.get("ligand_smiles") != smiles or lineage.get("iteration") != iteration:
                raise ValueError(f"Step {iteration}: inconsistent atom lineage")
            ligand, route, state = new_ligand, new_route, new_state
            seen.add(smiles)
            entry.update(final_ligand=str(ligand), final_route=str(route), atom_state=str(state), smiles=smiles,
                         rtmscore=result["rtmscore"], reference_rtmscore=result["reference_rtmscore"],
                         edit_operation=result["stages"]["synthesis_route_editing"].get("operation"),
                         pose_alignment_method=result["stages"]["pose_alignment"].get("method"))
            summary.update(completed_steps=iteration, rtmscore=result["rtmscore"])
            for key, source, filename in (("final_ligand", ligand, "final_ligand.sdf"), ("final_route", route, "final_route.json"), ("final_atom_state", state, "final_atom_state.json")):
                shutil.copyfile(source, output / filename)
                summary["artifacts"][key] = str(output / filename)
            summary["artifacts"]["last_step_summary"] = entry["summary_path"]
            write_json(summary_path, summary)
        else:
            summary["status"] = "completed"
    except Exception as error:
        summary.update(status="failed", failed_step=len(summary["steps"]), error=f"{type(error).__name__}: {error}")
        if summary["steps"]:
            summary["steps"][-1]["status"] = "failed"
        write_json(summary_path, summary)
        raise
    write_json(summary_path, summary)
    return summary


def main():
    args = argument_parser().parse_args()
    result = run_multistep_pipeline(args) if args.steps > 1 else run_pipeline(args)
    if args.check_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["ready"] else 1)
    print(f"\nStatus: {result['status']}")
    if "completed_steps" in result:
        print(f"Completed steps: {result['completed_steps']}/{result['requested_steps']}")
    if result.get("stop_reason"):
        print(f"Stop reason: {result['stop_reason']}")
    for name in ("final_ligand", "final_route"):
        if name in result["artifacts"]:
            print(f"{name}: {result['artifacts'][name]}")
    print(f"Summary: {args.output.resolve() / 'inference_summary.json'}")
    if result["status"] not in {"completed", "stopped_early"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
