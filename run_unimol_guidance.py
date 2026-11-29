import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from models.unimol_docking_v2 import UniMolDockingV2FeatureExtractor
from models.guidance import ModificationGuidanceNetwork


def load_trajectory(path):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in archive.files}
    required = (
        "final_pose_xyz",
        "global_feature_sequence",
        "torsion_updates",
        "rotatable_bond_indices",
        "rotation_mask",
        "bond_mask",
        "atom_displacements",
        "atom_mask",
    )
    missing = [key for key in required if key not in result]
    if missing:
        raise ValueError(f"Missing DiffDock trajectory features: {missing}")
    pose = np.asarray(result["final_pose_xyz"])
    if pose.ndim != 3 or pose.shape[0] != 1 or pose.shape[-1] != 3:
        raise ValueError("Expected a single DiffDock ligand pose with shape [1,N,3]")
    if not np.isfinite(pose).all():
        raise ValueError("DiffDock refined pose contains non-finite values")
    return result


def verify_ligand_coordinates(ligand_path, pose_xyz, tolerance=0.02):
    supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False)
    mol = next((entry for entry in supplier if entry is not None), None)
    if mol is None:
        raise ValueError(f"Could not read ligand SDF: {ligand_path}")
    mol = Chem.RemoveHs(mol)
    if mol.GetNumConformers() != 1:
        raise ValueError("Ligand SDF must contain one 3D conformer")
    sdf_xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    if sdf_xyz.shape != pose_xyz.shape:
        raise ValueError(f"SDF atoms {sdf_xyz.shape[0]} differ from trajectory atoms {pose_xyz.shape[0]}")
    deviation = np.linalg.norm(sdf_xyz - pose_xyz, axis=-1)
    if not np.isfinite(deviation).all() or float(deviation.max()) > tolerance:
        raise ValueError(
            f"Ligand SDF coordinates are inconsistent with DiffDock refined pose "
            f"(max atom deviation {float(deviation.max()):.4f} Å). "
            "Use the SDF saved by the same Pose Evolution run."
        )
    return mol, float(deviation.max())


def run_unimol_guidance(
    protein_path,
    ligand_path,
    trajectory_path,
    checkpoint_path,
    dictionary_dir,
    source_dir,
    device,
    pocket_radius,
    max_pocket_atoms,
    output_dir,
    seed,
    features_only=False,
    verify_sdf=True,
    guidance_checkpoint=None,
):
    trajectory = load_trajectory(trajectory_path)
    pose_xyz = trajectory["final_pose_xyz"][0]
    ligand, coordinate_difference = (
        verify_ligand_coordinates(ligand_path, pose_xyz)
        if verify_sdf
        else (ligand_path, None)
    )
    torch.manual_seed(seed)
    extractor = UniMolDockingV2FeatureExtractor(
        checkpoint_path=checkpoint_path,
        dictionary_dir=dictionary_dir,
        source_dir=source_dir,
        device=device,
        pocket_radius=pocket_radius,
        max_pocket_atoms=max_pocket_atoms,
    )
    details = extractor.encode(protein_path, ligand, pose_xyz=pose_xyz, return_details=True)
    atom_features = details["atom_features"].detach().cpu().numpy().astype(np.float32)
    if atom_features.shape != (1, len(pose_xyz), 512):
        raise RuntimeError("Uni-Mol atom representations do not match DiffDock ligand atoms")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    features_path = output_dir / "unimol_atom_features.npz"
    np.savez_compressed(
        features_path,
        atom_features=atom_features,
        atom_mask=details["atom_mask"].cpu().numpy(),
        ligand_pose_xyz=np.asarray(pose_xyz, dtype=np.float32)[None],
    )
    summary = {
        "protein_path": str(protein_path),
        "ligand_path": str(ligand_path),
        "trajectory_path": str(trajectory_path),
        "unimol_checkpoint": str(checkpoint_path),
        "dictionary_dir": str(dictionary_dir),
        "source_dir": str(source_dir),
        "device": str(device),
        "feature_stage": details["feature_stage"],
        "atom_count": len(details["ligand_atom_symbols"]),
        "pocket_atom_count": details["pocket_atom_count"],
        "atom_feature_shape": list(atom_features.shape),
        "maximum_sdf_coordinate_deviation_angstrom": coordinate_difference,
        "atom_feature_path": str(features_path),
    }
    if not features_only:
        guidance = ModificationGuidanceNetwork().to(device)
        if guidance_checkpoint is not None:
            payload = torch.load(guidance_checkpoint, map_location="cpu", weights_only=True)
            if not isinstance(payload, dict) or "model_state_dict" not in payload:
                raise ValueError("Guidance checkpoint must contain model_state_dict")
            if payload.get("training_config", {}).get("training_direction") != "reverse":
                raise ValueError("Inference requires a reverse / denoising Guidance checkpoint")
            if tuple(payload.get("direction_labels", ())) != tuple(ModificationGuidanceNetwork.direction_labels):
                raise ValueError("Guidance checkpoint direction labels differ from inference architecture")
            guidance.load_state_dict(payload["model_state_dict"], strict=True)
        guidance.eval()
        with torch.inference_mode():
            predictions = guidance(atom_features, trajectory)
        arrays = {key: value.detach().cpu().numpy() for key, value in predictions.items()}
        guidance_path = output_dir / "guidance_predictions.npz"
        np.savez_compressed(guidance_path, **arrays)
        summary["guidance_weights"] = str(guidance_checkpoint) if guidance_checkpoint is not None else "random_initialization_not_trained"
        summary["guidance_shapes"] = {key: list(value.shape) for key, value in arrays.items()}
        summary["guidance_output_path"] = str(guidance_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protein", type=Path, default=Path("/data/coedesign/dataset_curation/data/external/pdbbind_2020_crystal_docking/1a4m/1a4m_protein.pdb"))
    parser.add_argument("--ligand", type=Path, default=Path("/data/CoEDesign/outputs/pose/refined_pose.sdf"))
    parser.add_argument("--trajectory", type=Path, default=Path("/data/CoEDesign/outputs/pose/trajectory_features.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent / "checkpoints/Uni-Mol-Docking-V2/unimol_docking_v2_240517.pt")
    parser.add_argument("--dictionary-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints/Uni-Mol-Docking-V2/unimol_dicts")
    parser.add_argument("--source-dir", type=Path, default=Path(__file__).resolve().parent / "unimol")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pocket-radius", type=float, default=8.0)
    parser.add_argument("--max-pocket-atoms", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, default=Path("/data/CoEDesign/outputs/guidance"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features-only", action="store_true")
    parser.add_argument("--guidance-checkpoint", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-sdf-coordinate-check", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        paths = {
            "checkpoint": args.checkpoint,
            "ligand_dictionary": args.dictionary_dir / "dict_mol.txt",
            "pocket_dictionary": args.dictionary_dir / "dict_pkt.txt",
            "unimol_source": UniMolDockingV2FeatureExtractor._source_model_path(args.source_dir),
            "unimol_package": UniMolDockingV2FeatureExtractor._source_model_path(args.source_dir).parent.parent / "__init__.py",
            "protein": args.protein,
            "ligand": args.ligand,
            "trajectory": args.trajectory,
        }
        report = {name: {"path": str(path), "exists": path.is_file()} for name, path in paths.items()}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not all(item["exists"] for item in report.values()):
            raise SystemExit(1)
        return
    run_unimol_guidance(
        protein_path=args.protein,
        ligand_path=args.ligand,
        trajectory_path=args.trajectory,
        checkpoint_path=args.checkpoint,
        dictionary_dir=args.dictionary_dir,
        source_dir=args.source_dir,
        device=args.device,
        pocket_radius=args.pocket_radius,
        max_pocket_atoms=args.max_pocket_atoms,
        output_dir=args.output_dir,
        seed=args.seed,
        features_only=args.features_only,
        verify_sdf=not args.skip_sdf_coordinate_check,
        guidance_checkpoint=args.guidance_checkpoint,
    )


if __name__ == "__main__":
    main()
