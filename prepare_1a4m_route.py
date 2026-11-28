import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem

from synthesis.route import ORIG_ATOM_IDX, SynthesisRoute, set_atom_prop
from synthesis.chemical_identity import canonical_smiles, normalize_route


def read_sdf(path):
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    molecule = next((item for item in supplier if item is not None), None)
    if molecule is None:
        raise ValueError(f"Unable to load SDF: {path}")
    molecule = Chem.RemoveHs(molecule)
    if molecule.GetNumConformers() != 1:
        raise ValueError(f"Expected exactly one conformer: {path}")
    Chem.SanitizeMol(molecule)
    return molecule


def unique_mapping(target, query):
    if target.GetNumAtoms() != query.GetNumAtoms():
        raise ValueError("Molecules have different heavy-atom counts")
    if canonical_smiles(target) != canonical_smiles(query):
        raise ValueError("Molecules have different chemical connectivity")
    same_atoms = all(
        left.GetAtomicNum() == right.GetAtomicNum()
        and left.GetFormalCharge() == right.GetFormalCharge()
        and left.GetIsotope() == right.GetIsotope()
        for left, right in zip(target.GetAtoms(), query.GetAtoms())
    )
    same_bonds = target.GetNumBonds() == query.GetNumBonds() and all(
        (match := query.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())) is not None
        and match.GetBondType() == bond.GetBondType()
        for bond in target.GetBonds()
    )
    if same_atoms and same_bonds:
        return list(range(target.GetNumAtoms()))
    matches = target.GetSubstructMatches(
        query, uniquify=False, useChirality=False, maxMatches=1000
    )
    if len(matches) != 1:
        raise ValueError(f"Expected one unambiguous atom mapping, found {len(matches)}")
    return [int(index) for index in matches[0]]


def prepare(source_dir, ligand_sdf, original_sdf, output):
    source_dir = Path(source_dir)
    output = Path(output)
    ligand_sdf = Path(ligand_sdf)
    original_sdf = Path(original_sdf)
    source = read_sdf(ligand_sdf)
    original = read_sdf(original_sdf)
    source_to_original = unique_mapping(original, source)
    original_xyz = np.asarray(original.GetConformer().GetPositions(), dtype=np.float32)
    ordered_original_xyz = original_xyz[source_to_original]
    output.mkdir(parents=True, exist_ok=True)
    coordinate_path = output / "original_reference_xyz.npz"
    np.savez_compressed(
        coordinate_path,
        coordinates=ordered_original_xyz,
        source_to_original_atom_index=np.asarray(source_to_original, dtype=np.int64),
        atomic_numbers=np.asarray([atom.GetAtomicNum() for atom in source.GetAtoms()], dtype=np.int32),
    )
    paths = sorted(source_dir.glob("route_*.json"))
    if not paths:
        raise FileNotFoundError(f"No route_*.json files found in {source_dir}")
    reports = []
    for path in paths:
        route = normalize_route(SynthesisRoute.load(path))
        route.validate_topology(validate_atom_map=True)
        root = route.get_root_mol()
        mapping = unique_mapping(source, root)
        for route_index, source_index in enumerate(mapping):
            set_atom_prop(root.GetAtomWithIdx(route_index), ORIG_ATOM_IDX, source_index)
        for node in route.iter_mol_nodes():
            if node.mol.GetNumConformers():
                node.mol.RemoveAllConformers()
        route.refresh_metadata()
        route.validate_topology(validate_atom_map=True)
        target = output / path.name
        route.save(target)
        loaded = SynthesisRoute.load(target)
        loaded.validate_topology(validate_atom_map=True)
        restored_mapping = unique_mapping(source, loaded.get_root_mol())
        if restored_mapping != mapping:
            raise ValueError(f"Atom mapping changed after serialization: {path.name}")
        reports.append({
            "input": str(path),
            "output": str(target),
            "nodes": len(route.nodes),
            "root_atom_count": root.GetNumAtoms(),
            "root_to_ligand_atom_index": mapping,
        })
    report = {
        "ligand_sdf": str(ligand_sdf),
        "original_coordinate_source": str(original_sdf),
        "coordinate_output": str(coordinate_path),
        "coordinates_taken_from_route": False,
        "stereochemistry_considered": False,
        "reference_atom_count": source.GetNumAtoms(),
        "routes_prepared": len(reports),
        "routes": reports,
    }
    report_path = output / "route_preparation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--route-dir", type=Path, required=True)
    parser.add_argument("--ligand-sdf", type=Path, required=True)
    parser.add_argument("--original-sdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.route_dir, args.ligand_sdf, args.original_sdf, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
