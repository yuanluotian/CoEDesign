import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from pose.alignment import generate_conformer, optimize_conformer
from route_editing.structure_validation import validate_product_structure
from synthesis.chemical_identity import canonical_smiles, without_stereochemistry


DEFAULT_SOURCE = Path("/data/CoEDesign/outputs/pose/refined_pose.sdf")
DEFAULT_REFERENCE = Path("/data/coedesign/dataset_curation/data/external/pdbbind_2020_crystal_docking/1a4m/1a4m_ligand.sdf")
DEFAULT_PROTEIN = Path("/data/coedesign/dataset_curation/data/external/pdbbind_2020_crystal_docking/1a4m/1a4m_protein.pdb")
DEFAULT_EDITED = Path("/data/CoEDesign/outputs/route/1a4m/edited_ligand_unaligned.sdf")
DEFAULT_METADATA = Path("/data/CoEDesign/outputs/route/1a4m/edit_metadata.json")
DEFAULT_REFERENCE_XYZ = Path("/data/CoEDesign/outputs/route/1a4m_prepared/original_reference_xyz.npz")
DEFAULT_OUTPUT = Path("/data/CoEDesign/outputs/alignment/1a4m")


def read_sdf(path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    molecule = next((item for item in supplier if item is not None), None)
    if molecule is None:
        raise ValueError(f"Cannot read SDF: {path}")
    molecule = Chem.RemoveHs(molecule)
    if molecule.GetNumConformers() != 1:
        raise ValueError(f"SDF must contain exactly one conformer: {path}")
    return molecule


def reference_coordinates(source, original, reference_xyz_path=None):
    if source.GetNumAtoms() != original.GetNumAtoms():
        raise ValueError("Original and refined ligands differ in atom count")
    if canonical_smiles(source) != canonical_smiles(original):
        raise ValueError("Original and refined ligands differ in chemistry")
    original_positions = np.asarray(original.GetConformer().GetPositions(), dtype=np.float64)
    if reference_xyz_path is not None and Path(reference_xyz_path).is_file():
        with np.load(reference_xyz_path, allow_pickle=False) as archive:
            positions = np.asarray(archive["coordinates"], dtype=np.float64)
            mapping = np.asarray(archive["source_to_original_atom_index"], dtype=np.int64)
            elements = np.asarray(archive["atomic_numbers"], dtype=np.int64)
        source_elements = np.asarray([atom.GetAtomicNum() for atom in source.GetAtoms()])
        if mapping.shape != (source.GetNumAtoms(),) or sorted(mapping.tolist()) != list(range(original.GetNumAtoms())):
            raise ValueError("Stored source-to-original atom index mapping is invalid")
        if positions.shape != (source.GetNumAtoms(), 3) or not np.isfinite(positions).all():
            raise ValueError("Stored original coordinates have invalid shape")
        if not np.array_equal(source_elements, elements):
            raise ValueError("Stored original coordinates do not match the refined ligand elements")
        if not np.allclose(positions, original_positions[mapping], atol=2e-4):
            raise ValueError("Stored reference coordinates do not match the original SDF")
        return positions, "prepared_original_sdf_reference"
    matches = original.GetSubstructMatches(source, uniquify=False, useChirality=False, maxMatches=1000)
    if len(matches) != 1:
        raise ValueError(f"The original-to-refined atom mapping is ambiguous: {len(matches)} matches")
    return original_positions[np.asarray(matches[0], dtype=np.int64)], "matched_original_sdf_reference"


def verify_trajectory(source, trajectory_path, tolerance=0.02):
    if trajectory_path is None:
        return None
    with np.load(trajectory_path, allow_pickle=False) as archive:
        coordinates = np.asarray(archive["final_pose_xyz"], dtype=np.float64)
    positions = np.asarray(source.GetConformer().GetPositions(), dtype=np.float64)
    if coordinates.shape != (1, source.GetNumAtoms(), 3):
        raise ValueError("Trajectory final pose does not match the refined ligand atom count")
    deviation = np.linalg.norm(coordinates[0] - positions, axis=-1)
    if not np.isfinite(deviation).all() or float(deviation.max()) > float(tolerance):
        raise ValueError("Refined SDF atom coordinates do not match the DiffDock trajectory")
    return float(deviation.max())


def run_alignment(args):
    source = read_sdf(args.source_sdf)
    original = read_sdf(args.original_sdf)
    edited = read_sdf(args.edited_sdf)
    original_xyz, mapping_source = reference_coordinates(source, original, args.reference_xyz)
    with open(args.metadata, encoding="utf-8") as handle:
        metadata = json.load(handle)
    if "atom_mapping" not in metadata:
        raise ValueError("Edit metadata does not contain atom_mapping")
    expected_smiles = metadata.get("smiles")
    product_validation = validate_product_structure(edited, expected_smiles)
    deviation = verify_trajectory(source, args.trajectory)
    source_in_original_frame = Chem.Mol(source)
    for index, point in enumerate(original_xyz):
        source_in_original_frame.GetConformer().SetAtomPosition(index, point)
    fit_refined = getattr(args, "fit_refined_pose", False)
    if fit_refined:
        edited = generate_conformer(edited, seed=args.seed)
        source_in_original_frame = source
        original_xyz = np.asarray(source.GetConformer().GetPositions(), dtype=np.float64)
        mapping_source = "refined_pose_reference"
    result = optimize_conformer(
        edited,
        source_in_original_frame,
        metadata["atom_mapping"],
        protein_path=args.protein,
        seed=args.seed,
        popsize=args.popsize,
        maxiter=args.maxiter,
        max_attempts=args.max_attempts,
        clash_weight=args.clash_weight,
        anchor_weight=args.anchor_weight,
        relax_geometry=not args.no_relax,
        project_anchors=not fit_refined,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    aligned_path = args.output / "aligned_ligand.sdf"
    writer = Chem.SDWriter(str(aligned_path))
    writer.write(without_stereochemistry(result["molecule"]))
    writer.close()
    with Chem.SDMolSupplier(str(aligned_path), removeHs=False) as supplier:
        verified = next((item for item in supplier if item is not None), None)
    if verified is None:
        raise ValueError("Aligned SDF could not be read back")
    aligned_product_validation = validate_product_structure(Chem.RemoveHs(verified), expected_smiles)
    xyz_path = args.output / "aligned_pose_xyz.npz"
    np.savez_compressed(
        xyz_path,
        pose_xyz=result["pose_xyz"],
        atom_mapping=np.asarray(result["atom_mapping"], dtype=np.int64),
        anchor_reference_xyz=original_xyz,
    )
    report = {key: value for key, value in result.items() if key not in {"molecule", "pose_xyz"}}
    report.update({
        "source_sdf": str(args.source_sdf),
        "original_sdf": str(args.original_sdf),
        "edited_sdf": str(args.edited_sdf),
        "metadata": str(args.metadata),
        "protein": str(args.protein) if args.protein is not None else None,
        "reference_coordinate_source": mapping_source,
        "coordinates_taken_from_route": False,
        "trajectory_source_coordinate_error_angstrom": deviation,
        "aligned_sdf": str(aligned_path),
        "aligned_pose_features": str(xyz_path),
        "rtmscore_status": "not_run",
        "route_product_structure": product_validation,
        "aligned_product_structure": aligned_product_validation,
        "stereochemistry_considered": False,
    })
    report_path = args.output / "alignment_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-sdf", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--original-sdf", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--edited-sdf", type=Path, default=DEFAULT_EDITED)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--reference-xyz", type=Path, default=DEFAULT_REFERENCE_XYZ)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--protein", type=Path, default=DEFAULT_PROTEIN)
    parser.add_argument("--no-protein", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--popsize", type=int, default=10)
    parser.add_argument("--maxiter", type=int, default=30)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--clash-weight", type=float, default=1.0)
    parser.add_argument("--anchor-weight", type=float, default=8.0)
    parser.add_argument("--no-relax", action="store_true")
    parser.add_argument("--fit-refined-pose", action="store_true")
    args = parser.parse_args()
    if args.no_protein:
        args.protein = None
    run_alignment(args)


if __name__ == "__main__":
    main()
