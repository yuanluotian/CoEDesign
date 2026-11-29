from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pose.diffdock_runtime import DiffDockRuntime
from pose.evolution import evolve_binding_pose


CHECKPOINT_ROOT = Path(__file__).resolve().parent / "checkpoints"
PROTEIN_PATH = None
LIGAND_PATH = None
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs/pose"
DEVICE = "cuda:0"
SEED = 42
SAMPLING_STEPS = 20
STAGE = "pose"


def save_pose_result(result, state, output_dir, runtime):
    from rdkit import Chem

    output_dir.mkdir(parents=True, exist_ok=True)
    coordinates = np.asarray(result["pose_xyz"], dtype=np.float32)
    molecule = Chem.Mol(state["ligand"]["mol"])
    if tuple(coordinates.shape) != (molecule.GetNumAtoms(), 3):
        raise ValueError("Refined ligand coordinates cannot be saved to the original SDF")
    conformer = molecule.GetConformer()
    for index, xyz in enumerate(coordinates):
        conformer.SetAtomPosition(index, [float(x) for x in xyz])
    sdf_path = output_dir / "refined_pose.sdf"
    with Chem.SDWriter(str(sdf_path)) as writer:
        writer.write(molecule)

    features = result["trajectory_features"]
    arrays = {}
    for key in (
        "feature_sequence", "translation", "rotation", "torsion_statistics", "score_head_features",
        "final_pose_xyz", "atom_mask", "step_indices", "diffusion_times",
        "global_feature_sequence", "torsion_updates", "rotatable_bond_indices",
        "rotation_mask", "bond_mask", "atom_displacements", "previous_pose_xyz",
        "valid_step_mask", "accepted_feature_steps",
    ):
        if key in features:
            arrays[key] = np.asarray(features[key])
    np.savez_compressed(output_dir / "trajectory_features.npz", **arrays)
    summary = {
        "protein_path": state["receptor"]["path"],
        "checkpoint_root": str(runtime.checkpoint_root),
        "score_checkpoint": str(runtime.weights_path),
        "score_config": str(runtime.parameters_path),
        "device": str(runtime.device),
        "ligand_atoms": len(state["atom_ids"]),
        "accepted_updates": int(result["accepted_updates"]),
        "stop_reason": result["stop_reason"],
        "trajectory_quality": result.get("trajectory_quality", "complete"),
        "accepted_feature_steps": int(features.get("accepted_feature_steps", np.asarray([result["accepted_updates"]]))[0]),
        "feature_shapes": {key: list(value.shape) for key, value in arrays.items()},
        "sampling_history": result["sampling_history"],
        "refined_sdf": str(sdf_path),
    }
    (output_dir / "pose_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protein", type=Path, default=PROTEIN_PATH)
    parser.add_argument("--ligand", type=Path, default=LIGAND_PATH)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sampling-steps", type=int, default=SAMPLING_STEPS)
    parser.add_argument("--stage", choices=("pose",), default=STAGE)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    checkpoints = Path(args.checkpoint_root).expanduser().resolve()
    for filename in (
        checkpoints / "DiffDock-L/score_model" / "model_parameters.yml",
        checkpoints / "DiffDock-L/score_model" / "best_ema_inference_epoch_model.pt",
    ):
        print(f"{'OK' if filename.is_file() else 'MISSING'} {filename}")
        if not filename.is_file():
            raise FileNotFoundError(filename)
    print(f"ESM model: {checkpoints / 'ESM-2/esm2_t33_650M_UR50D.pt'}")
    print(f"ESM cache directory: {checkpoints / 'ESM-2/protein_esm'}")
    if args.check_only:
        return
    if args.protein is None or args.ligand is None:
        raise ValueError("Specify --protein /absolute/path/protein.pdb --ligand /absolute/path/ligand.sdf")
    protein_path = Path(args.protein).expanduser().resolve()
    ligand_path = Path(args.ligand).expanduser().resolve()
    for file in (protein_path, ligand_path):
        if not file.is_file():
            raise FileNotFoundError(file)

    runtime = DiffDockRuntime(checkpoint_root=checkpoints, device=args.device)
    state = runtime.load_initial_state(protein_path, ligand_path)
    graph = runtime.build_graph(state)
    result = evolve_binding_pose(
        state,
        mode="diffdock",
        seed=args.seed,
        model=runtime.model,
        graph=graph,
        config=runtime.config,
        device=str(runtime.device),
        sampling_steps=args.sampling_steps,
    )
    summary = save_pose_result(result, state, Path(args.output_dir).expanduser().resolve(), runtime)
    print(json.dumps({key: value for key, value in summary.items() if key != "sampling_history"}, indent=2))


if __name__ == "__main__":
    main()
