import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

from prepare_1a4m_route import read_sdf, unique_mapping

from route_editing.reaction_editor import edit_reaction_route, route_from_molecule
from route_editing.sqlite_library import sample_branch_library
from route_editing.structure_validation import validate_product_structure
from synthesis.chemical_identity import canonical_smiles, without_stereochemistry


DEFAULT_LIGAND = Path("/data/CoEDesign/outputs/pose/refined_pose.sdf")
DEFAULT_TRAJECTORY = Path("/data/CoEDesign/outputs/pose/trajectory_features.npz")
DEFAULT_GUIDANCE = Path("/data/CoEDesign/outputs/guidance/guidance_predictions.npz")
DEFAULT_OUTPUT = Path("/data/CoEDesign/outputs/route")


def read_molecule(path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    molecule = next((value for value in supplier if value is not None), None)
    if molecule is None:
        raise ValueError(f"Unable to read ligand SDF: {path}")
    molecule = Chem.RemoveHs(molecule)
    if molecule.GetNumConformers() != 1:
        raise ValueError("Ligand must have exactly one conformer")
    return molecule


def load_prediction(path, atom_count):
    with np.load(path, allow_pickle=False) as archive:
        result = {key: archive[key] for key in ("site_logits", "direction_logits", "fragment_vector")}
    if result["site_logits"].shape != (1, atom_count):
        raise ValueError("Site prediction does not match ligand atom count")
    if result["direction_logits"].shape != (1, 3):
        raise ValueError("Direction prediction is not three-class")
    if result["fragment_vector"].shape != (1, 2048):
        raise ValueError("Fragment prediction is not 2048-dimensional")
    if any(not np.isfinite(value).all() for value in result.values()):
        raise ValueError("Guidance predictions contain non-finite values")
    return result


def verify_trajectory(path, molecule, tolerance=0.02):
    with np.load(path, allow_pickle=False) as archive:
        coordinates = np.asarray(archive["final_pose_xyz"], dtype=np.float64)
    ligand_coordinates = np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float64)
    if coordinates.shape != (1, molecule.GetNumAtoms(), 3):
        raise ValueError("Trajectory and ligand atom counts differ")
    deviation = np.linalg.norm(coordinates[0] - ligand_coordinates, axis=-1)
    if not np.isfinite(deviation).all() or float(deviation.max()) > tolerance:
        raise ValueError(f"Ligand SDF does not match DiffDock trajectory: max deviation {deviation.max():.6f} Å")
    return float(deviation.max())


def write_unaligned_sdf(molecule, path, seed, source_molecule, reference_molecule, atom_mapping, *, project_anchors=True):
    source_to_reference = unique_mapping(reference_molecule, source_molecule)
    mapped_atoms = [
        (int(target_index), int(source_to_reference[int(source_index)]))
        for source_index, target_index in atom_mapping
    ]
    if not mapped_atoms:
        raise ValueError("Edited molecule has no surviving anchor atoms")
    expected_smiles = canonical_smiles(molecule)
    reference_xyz = np.asarray(reference_molecule.GetConformer().GetPositions(), dtype=np.float64)
    path = Path(path)
    candidate_path = path.with_name(f".{path.stem}.candidate.sdf")
    last_error = None
    try:
        for attempt in range(12):
            target = Chem.AddHs(without_stereochemistry(molecule))
            target.RemoveAllConformers()
            parameters = AllChem.ETKDGv3()
            parameters.randomSeed = int(seed) + attempt
            if AllChem.EmbedMolecule(target, parameters) != 0:
                last_error = "RDKit ETKDG embedding failed"
                continue
            rdMolAlign.AlignMol(target, reference_molecule, atomMap=mapped_atoms)
            conformer = target.GetConformer()
            if project_anchors:
                for target_index, reference_index in mapped_atoms:
                    conformer.SetAtomPosition(target_index, reference_xyz[reference_index])
            target = Chem.RemoveHs(target)
            Chem.RemoveStereochemistry(target)
            writer = Chem.SDWriter(str(candidate_path))
            writer.write(target)
            writer.close()
            with Chem.SDMolSupplier(str(candidate_path), removeHs=False) as supplier:
                saved = next((item for item in supplier if item is not None), None)
            if saved is None:
                last_error = "Edited SDF could not be read back"
                continue
            saved = Chem.RemoveHs(saved)
            try:
                validate_product_structure(saved, expected_smiles)
            except ValueError as error:
                last_error = str(error)
                continue
            candidate_path.replace(path)
            return str(path)
    finally:
        candidate_path.unlink(missing_ok=True)
    raise ValueError(
        "Unable to embed an edited product consistent with the synthesis route "
        f"while preserving reference anchors after 12 attempts: {last_error}"
    )


def load_atom_state(path, molecule):
    source_smiles = canonical_smiles(molecule)
    if path is None:
        count = molecule.GetNumAtoms()
        return {"atom_ids": list(range(count)), "next_atom_id": count, "iteration": 0}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = payload.get("atom_ids")
    next_id = payload.get("next_atom_id")
    iteration = payload.get("iteration")
    if not isinstance(ids, list) or len(ids) != molecule.GetNumAtoms():
        raise ValueError("Atom state has an invalid atom_ids length")
    if any(type(value) is not int or value < 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Atom state contains duplicate or invalid atom IDs")
    if type(next_id) is not int or next_id <= max(ids, default=-1):
        raise ValueError("Atom state has an invalid next_atom_id")
    if type(iteration) is not int or iteration < 0:
        raise ValueError("Atom state has an invalid iteration")
    if canonical_smiles(payload.get("ligand_smiles")) != source_smiles:
        raise ValueError("Atom state does not match the current source ligand")
    return {"atom_ids": ids, "next_atom_id": next_id, "iteration": iteration}


def run(args):
    ligand = read_molecule(args.ligand)
    coordinate_error = verify_trajectory(args.trajectory, ligand)
    coordinate_source = args.original_sdf if args.original_sdf is not None else args.ligand
    original_molecule = read_sdf(coordinate_source)
    unique_mapping(original_molecule, ligand)
    guidance = load_prediction(args.guidance, ligand.GetNumAtoms())
    if args.route is None:
        if not args.bootstrap_route:
            raise ValueError("A real synthesis route is required. Pass --route or explicitly opt into --bootstrap-route for a single-molecule starting state")
        route = route_from_molecule(ligand).to_dict()
        route_origin = "single_molecule_bootstrap_not_a_verified_synthesis"
    else:
        route = json.loads(args.route.read_text(encoding="utf-8"))
        route_origin = "provided_route_not_independently_verified"
    library_report = None
    if args.branch_library is None:
        branch_library = []
    elif args.branch_library.is_dir() or args.branch_library.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
        from route_editing.reaction_editor import load_route
        branch_library, library_report = sample_branch_library(
            args.branch_library,
            load_route(route),
            seed=args.seed,
            pool_size=args.branch_pool_size,
            max_branches=args.max_branches,
            max_reaction_steps=args.max_branch_reaction_steps,
            fragment_vector=None if args.sample_actions else guidance["fragment_vector"],
        )
    else:
        branch_library = json.loads(args.branch_library.read_text(encoding="utf-8"))
    atom_state = load_atom_state(getattr(args, "state_file", None), ligand)
    state = {
        "sample_id": args.ligand.stem,
        "iteration": atom_state["iteration"],
        "ligand": {"mol": ligand, "atoms": [atom.GetSymbol() for atom in ligand.GetAtoms()]},
        "atom_ids": atom_state["atom_ids"],
        "next_atom_id": atom_state["next_atom_id"],
        "synthesis_route": route,
        "branch_library": branch_library,
    }
    constraints = {
        "min_product_heavy_atoms": args.min_product_atoms,
        "min_surviving_fraction": args.min_surviving_fraction,
    }
    if args.protected_atom_indices:
        constraints["protected_atom_ids"] = list(args.protected_atom_indices)
    if args.scan or args.sample_actions:
        constraints["max_sites"] = args.max_sites
        constraints["max_branches"] = args.max_branches
    if args.scan or args.sample_actions:
        constraints["max_reaction_attempts"] = args.max_reaction_attempts
    if args.sample_actions:
        constraints["allowed_operations"] = ("extension", "replacement")
    editing = edit_reaction_route(
        state,
        guidance,
        constraints=constraints,
        mode="reaction_sample" if args.sample_actions else ("reaction_scan" if args.scan else "reaction"),
        seed=args.seed,
    )
    summary = {
        "status": "accepted" if editing is not None else "rejected_no_valid_reaction",
        "route_origin": route_origin,
        "guidance_status": getattr(args, "guidance_status", "not_specified"),
        "selection_mode": (
            "sample_extension_replacement_only"
            if args.sample_actions
            else ("guidance_ranked_candidate_scan" if args.scan else "argmax_guidance_strict")
        ),
        "allowed_operations": ["extension", "replacement"] if args.sample_actions else ["removal", "extension", "replacement"],
        "branch_library_report": library_report,
        "ligand": str(args.ligand),
        "trajectory": str(args.trajectory),
        "guidance": str(args.guidance),
        "source_smiles": canonical_smiles(ligand),
        "stereochemistry_considered": False,
        "coordinate_error_angstrom": coordinate_error,
    }
    if editing is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        route_path = args.output / "edited_route.json"
        route_path.write_text(json.dumps(editing["synthesis_route"], indent=2), encoding="utf-8")
        sdf_path = write_unaligned_sdf(
            editing["ligand"]["mol"], args.output / "edited_ligand_unaligned.sdf",
            args.seed, ligand, ligand, editing["atom_mapping"], project_anchors=False,
        )
        metadata = {key: value for key, value in editing.items() if key not in {"ligand", "synthesis_route"}}
        summary.update({
            "product_smiles": editing["smiles"],
            "operation": editing["action"],
            "site_atom_id": editing["site_atom_id"],
            "branch_name": editing["branch_name"],
            "branch_provenance": editing["branch_provenance"],
            "mapped_atoms": len(editing["atom_mapping"]),
            "target_atom_count": len(editing["atom_ids"]),
            "route_validation_valid": editing["route_validation"]["is_valid"],
            "edited_route_path": str(route_path),
            "unaligned_product_sdf": sdf_path,
            "binding_pose_aligned": False,
            "coordinate_reference": str(args.ligand),
            "surviving_atom_coordinates_preserved": False,
            "preserved_reference_atom_count": 0,
        })
        (args.output / "edit_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        next_state_path = args.output / "next_state.json"
        next_state = {
            "iteration": atom_state["iteration"] + 1,
            "atom_ids": list(editing["atom_ids"]),
            "next_atom_id": int(editing["next_atom_id"]),
            "ligand_smiles": editing["smiles"],
        }
        next_state_path.write_text(json.dumps(next_state, indent=2), encoding="utf-8")
        summary["next_state_path"] = str(next_state_path)
        summary["iteration"] = next_state["iteration"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ligand", type=Path, default=DEFAULT_LIGAND)
    parser.add_argument("--trajectory", type=Path, default=DEFAULT_TRAJECTORY)
    parser.add_argument("--guidance", type=Path, default=DEFAULT_GUIDANCE)
    parser.add_argument("--guidance-status", default="not_specified")
    parser.add_argument("--route", type=Path)
    parser.add_argument("--original-sdf", type=Path)
    parser.add_argument("--branch-library", type=Path)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--bootstrap-route", action="store_true")
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--sample-actions", action="store_true")
    parser.add_argument("--branch-pool-size", type=int, default=4096)
    parser.add_argument("--max-branch-reaction-steps", type=int, default=3)
    parser.add_argument("--max-reaction-attempts", type=int, default=256)
    parser.add_argument("--max-sites", type=int, default=32)
    parser.add_argument("--max-branches", type=int, default=32)
    parser.add_argument("--min-product-atoms", type=int, default=2)
    parser.add_argument("--min-surviving-fraction", type=float, default=0.5)
    parser.add_argument("--protected-atom-indices", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
