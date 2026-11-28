from __future__ import annotations

from pathlib import Path

import numpy as np


def generate_conformer(molecule, *, seed=42, attempts=3):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    result = Chem.AddHs(Chem.Mol(molecule))
    result.RemoveAllConformers()
    parameters = AllChem.ETKDGv3()
    conformer_id = -1
    for attempt in range(int(attempts)):
        parameters.randomSeed = int(seed + attempt)
        conformer_id = AllChem.EmbedMolecule(result, parameters)
        if conformer_id >= 0:
            break
    if conformer_id < 0:
        parameters.useRandomCoords = True
        conformer_id = AllChem.EmbedMolecule(result, parameters)
    if conformer_id < 0:
        raise RuntimeError("Unable to generate a conformer for the edited ligand")
    return Chem.RemoveHs(result, sanitize=True)


def get_torsion_angles(molecule, *, movable_atom_indices=None):
    from rdkit import Chem

    movable = None if movable_atom_indices is None else set(int(index) for index in movable_atom_indices)
    adjacency = {atom.GetIdx(): set(neighbor.GetIdx() for neighbor in atom.GetNeighbors()) for atom in molecule.GetAtoms()}
    torsions = []
    for bond in molecule.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        first, second = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        first_neighbors = sorted(adjacency[first] - {second})
        second_neighbors = sorted(adjacency[second] - {first})
        if not first_neighbors or not second_neighbors:
            continue
        component = {second}
        queue = [second]
        while queue:
            index = queue.pop()
            for neighbor in adjacency[index]:
                if {index, neighbor} == {first, second}:
                    continue
                if neighbor not in component:
                    component.add(neighbor)
                    queue.append(neighbor)
        opposite = set(adjacency) - component
        if movable is not None:
            first_count = len(movable & opposite)
            second_count = len(movable & component)
            if first_count == 0 and second_count == 0:
                continue
            if first_count > second_count:
                torsions.append((second_neighbors[0], second, first, first_neighbors[0]))
                continue
        torsions.append((first_neighbors[0], first, second, second_neighbors[0]))
    return torsions


def _mapping_pairs(atom_mapping, reference, molecule):
    if not atom_mapping:
        raise ValueError("Pose alignment requires at least one mapped atom")
    pairs = []
    for old_index, new_index in atom_mapping:
        old_index = int(old_index)
        new_index = int(new_index)
        if not 0 <= old_index < reference.GetNumAtoms() or not 0 <= new_index < molecule.GetNumAtoms():
            raise ValueError("Atom mapping refers to an invalid atom index")
        old_atom = reference.GetAtomWithIdx(old_index)
        new_atom = molecule.GetAtomWithIdx(new_index)
        if old_atom.GetAtomicNum() != new_atom.GetAtomicNum():
            raise ValueError("Mapped atom elements differ")
        pairs.append((old_index, new_index))
    if len({first for first, _ in pairs}) != len(pairs) or len({second for _, second in pairs}) != len(pairs):
        raise ValueError("Atom mapping must be one-to-one")
    return pairs


def _set_positions(molecule, xyz):
    from rdkit import Chem

    result = Chem.Mol(molecule)
    if result.GetNumConformers() != 1:
        result.RemoveAllConformers()
        result.AddConformer(Chem.Conformer(result.GetNumAtoms()), assignId=True)
    conformer = result.GetConformer()
    for index, point in enumerate(np.asarray(xyz)):
        conformer.SetAtomPosition(int(index), [float(value) for value in point])
    return result


def _rigid_fit(coordinates, source_indices, reference_xyz):
    points = np.asarray(coordinates, dtype=np.float64)
    probe = points[source_indices]
    target = np.asarray(reference_xyz, dtype=np.float64)
    probe_center = probe.mean(axis=0)
    target_center = target.mean(axis=0)
    centered = probe - probe_center
    target_centered = target - target_center
    left, _, right = np.linalg.svd(centered.T @ target_centered)
    sign = np.linalg.det(left @ right)
    matrix = left @ np.diag([1.0, 1.0, 1.0 if sign >= 0 else -1.0]) @ right
    return (points - probe_center) @ matrix + target_center


def _parse_protein(path, reference_xyz, distance_cutoff=12.0):
    if path is None:
        return None
    from scipy.spatial import cKDTree
    from rdkit import Chem

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(file_path)
    periodic = Chem.GetPeriodicTable()
    positions = []
    radii = []
    with file_path.open(encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if not line.startswith(("ATOM  ", "HETATM")):
                continue
            if line.startswith("HETATM") and line[17:20].strip() in {"HOH", "WAT", "DOD"}:
                continue
            element = line[76:78].strip().capitalize()
            if not element:
                name = line[12:16].strip().lstrip("0123456789")
                element = (name[:1] if name else "").capitalize()
            if element in {"H", "D"}:
                continue
            try:
                number = periodic.GetAtomicNumber(element)
                point = [float(line[index:index + 8]) for index in (30, 38, 46)]
            except (ValueError, RuntimeError):
                continue
            if number < 1 or not np.isfinite(point).all():
                continue
            positions.append(point)
            radii.append(float(periodic.GetRvdw(number)))
    if not positions:
        return None
    points = np.asarray(positions, dtype=np.float64)
    tree = cKDTree(points)
    nearest_sets = tree.query_ball_point(np.asarray(reference_xyz), float(distance_cutoff))
    selected = sorted({index for group in nearest_sets for index in group})
    if not selected:
        return None
    return np.asarray(points[selected]), np.asarray(radii)[selected]


def _steric_penalty(coordinates, molecule, movable_indices, pocket):
    if pocket is None or not movable_indices:
        return 0.0
    from rdkit import Chem
    from scipy.spatial import cKDTree

    positions, radii = pocket
    indices = sorted(movable_indices)
    ligand = np.asarray(coordinates, dtype=np.float64)[indices]
    neighbors = min(12, len(positions))
    distances, nearest = cKDTree(positions).query(ligand, k=neighbors)
    distances = np.asarray(distances).reshape(len(indices), neighbors)
    nearest = np.asarray(nearest).reshape(len(indices), neighbors)
    periodic = Chem.GetPeriodicTable()
    ligand_radii = np.asarray([periodic.GetRvdw(molecule.GetAtomWithIdx(index).GetAtomicNum()) for index in indices])
    allowed = 0.80 * (ligand_radii[:, None] + radii[nearest])
    overlaps = np.maximum(allowed - distances, 0.0)
    return float(np.sum(overlaps * overlaps) / len(indices))


def _relax_with_fixed_anchors(molecule, anchored_indices, *, max_iterations=160):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    hydrated = Chem.AddHs(Chem.Mol(molecule), addCoords=True)
    properties = AllChem.MMFFGetMoleculeProperties(hydrated)
    if properties is not None:
        field = AllChem.MMFFGetMoleculeForceField(hydrated, properties)
    else:
        field = AllChem.UFFGetMoleculeForceField(hydrated) if AllChem.UFFHasAllMoleculeParams(hydrated) else None
    if field is None:
        return molecule, False
    for index in anchored_indices:
        field.AddFixedPoint(int(index))
    field.Initialize()
    field.Minimize(maxIts=int(max_iterations))
    result = Chem.RemoveHs(hydrated, sanitize=True)
    return result, True


def optimize_conformer(
    molecule,
    reference,
    atom_mapping,
    *,
    protein_path=None,
    seed=42,
    popsize=10,
    maxiter=30,
    max_attempts=3,
    clash_weight=1.0,
    anchor_weight=8.0,
    relax_geometry=True,
    project_anchors=True,
):
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    from scipy.optimize import differential_evolution

    if reference.GetNumConformers() != 1:
        raise ValueError("Reference ligand must contain exactly one conformer")
    if molecule.GetNumConformers() != 1:
        raise ValueError("Edited ligand must contain exactly one conformer")
    if not np.isfinite(reference.GetConformer().GetPositions()).all():
        raise ValueError("Reference coordinates must be finite")
    if not np.isfinite(molecule.GetConformer().GetPositions()).all():
        raise ValueError("Edited ligand coordinates must be finite")
    if popsize < 2 or maxiter < 0 or max_attempts < 1:
        raise ValueError("Invalid differential evolution configuration")
    pairs = _mapping_pairs(atom_mapping, reference, molecule)
    reference_positions = np.asarray(reference.GetConformer().GetPositions(), dtype=np.float64)
    reference_indices = np.asarray([source for source, _ in pairs], dtype=np.int64)
    target_indices = np.asarray([target for _, target in pairs], dtype=np.int64)
    anchor_xyz = reference_positions[reference_indices]
    movable_indices = set(range(molecule.GetNumAtoms())) - set(target_indices.tolist())
    torsions = get_torsion_angles(molecule, movable_atom_indices=movable_indices)
    pocket = _parse_protein(protein_path, reference_positions) if protein_path else None
    best = None
    evaluations = 0
    optimized_torsion_runs = 0
    errors = []

    candidates = [Chem.Mol(molecule)]
    if movable_indices:
        for attempt in range(1, int(max_attempts)):
            try:
                candidates.append(generate_conformer(molecule, seed=int(seed) + attempt))
            except RuntimeError as error:
                errors.append(str(error))

    for attempt, initial in enumerate(candidates):
        def evaluate(values):
            candidate = Chem.Mol(initial)
            conformer = candidate.GetConformer()
            for torsion, value in zip(torsions, values):
                rdMolTransforms.SetDihedralRad(conformer, *torsion, float(value))
            fitted = _rigid_fit(conformer.GetPositions(), target_indices, anchor_xyz)
            residual = fitted[target_indices] - anchor_xyz
            anchor_rmsd = float(np.sqrt(np.mean(np.sum(residual * residual, axis=-1))))
            clash = _steric_penalty(fitted, candidate, movable_indices, pocket)
            return anchor_weight * anchor_rmsd + clash_weight * clash, fitted, anchor_rmsd, clash

        initial_score, initial_fitted, initial_rmsd, initial_clash = evaluate([])
        selected = (initial_score, initial_fitted, initial_rmsd, initial_clash, [], False)
        evaluations += 1
        if torsions:
            from rdkit.Chem import rdMolTransforms
            center_angles = np.asarray([rdMolTransforms.GetDihedralRad(initial.GetConformer(), *torsion) for torsion in torsions])
            bounds = [(-np.pi, np.pi) for _ in torsions]
            result = differential_evolution(
                lambda angles: evaluate(angles)[0],
                bounds,
                seed=int(seed) + attempt,
                popsize=int(popsize),
                maxiter=int(maxiter),
                mutation=(0.5, 1.0),
                recombination=0.8,
                polish=True,
                workers=1,
            )
            optimized_torsion_runs += 1
            evaluations += int(result.nfev)
            fitted_score, fitted_xyz, rmsd, clash = evaluate(result.x)
            if fitted_score < selected[0]:
                selected = (fitted_score, fitted_xyz, rmsd, clash, result.x, bool(result.success))
            initial_score2, initial_xyz2, rmsd2, clash2 = evaluate(center_angles)
            if initial_score2 < selected[0]:
                selected = (initial_score2, initial_xyz2, rmsd2, clash2, center_angles, False)
        if best is None or selected[0] < best[0]:
            best = selected

    if best is None:
        raise RuntimeError("No pose candidate could be aligned")
    _, best_xyz, preliminary_rmsd, _, _, de_converged = best
    best_xyz = np.asarray(best_xyz, dtype=np.float64)
    if project_anchors:
        best_xyz[target_indices] = anchor_xyz
    aligned = _set_positions(molecule, best_xyz)
    relaxed = False
    if movable_indices and relax_geometry and project_anchors:
        aligned, relaxed = _relax_with_fixed_anchors(aligned, target_indices.tolist())
    final_xyz = np.asarray(aligned.GetConformer().GetPositions(), dtype=np.float64)
    if project_anchors:
        final_xyz[target_indices] = anchor_xyz
    aligned = _set_positions(aligned, final_xyz)
    final_clash = _steric_penalty(final_xyz, aligned, movable_indices, pocket)
    distances = np.linalg.norm(final_xyz[target_indices] - anchor_xyz, axis=-1)
    if not np.isfinite(final_xyz).all() or (project_anchors and float(distances.max()) > 1e-5):
        raise RuntimeError("Aligned coordinates do not preserve the reference anchor atoms")
    return {
        "accepted": True,
        "reason": None,
        "molecule": aligned,
        "pose_xyz": final_xyz.astype(np.float32),
        "alignment_rmsd": float(np.sqrt(np.mean(distances * distances))),
        "pre_anchor_projection_rmsd": float(preliminary_rmsd),
        "max_anchor_deviation_angstrom": float(distances.max()),
        "torsion_count": len(torsions),
        "torsion_optimization_runs": optimized_torsion_runs,
        "torsion_optimization_converged": bool(de_converged) if optimized_torsion_runs else None,
        "evaluations": int(evaluations),
        "converged": bool(de_converged) if optimized_torsion_runs else None,
        "geometry_relaxed": bool(relaxed),
        "mapped_atom_count": len(pairs),
        "new_atom_count": len(movable_indices),
        "protein_atoms_considered": len(pocket[0]) if pocket is not None else 0,
        "unmapped_atom_clash_penalty": float(final_clash),
        "atom_mapping": [(int(first), int(second)) for first, second in pairs],
        "validation_status": "pending",
        "method": "torsion_differential_evolution" if torsions else "anchored_rigid_alignment_no_torsions",
        "reference_coordinates_preserved": bool(float(distances.max()) <= 1e-5),
        "anchor_projection": project_anchors,
        "candidate_count": len(candidates),
        "embedding_errors": errors,
    }


def _align_with_de(
    pose_evolution,
    synthesis_editing,
    *,
    source_molecule,
    reference_pose_xyz=None,
    receptor=None,
    seed=42,
    popsize=10,
    maxiter=30,
    max_attempts=3,
):
    from rdkit import Chem

    ligand = synthesis_editing["ligand"]
    product = ligand.get("mol") if isinstance(ligand, dict) else ligand
    if product is None and isinstance(ligand, dict):
        product = ligand.get("rdkit_mol")
    if not isinstance(source_molecule, Chem.Mol) or not isinstance(product, Chem.Mol):
        raise ValueError("Differential Evolution requires source and edited RDKit molecules")
    reference = Chem.Mol(source_molecule)
    reference_xyz = np.asarray(reference_pose_xyz if reference_pose_xyz is not None else pose_evolution["pose_xyz"], dtype=np.float64)
    if reference_xyz.shape != (reference.GetNumAtoms(), 3):
        raise ValueError("Alignment reference coordinates do not match the source molecule")
    reference = _set_positions(reference, reference_xyz)
    if product.GetNumConformers() == 0:
        product = generate_conformer(product, seed=seed)
    protein_path = receptor.get("path") if isinstance(receptor, dict) else receptor
    return optimize_conformer(
        product,
        reference,
        synthesis_editing["atom_mapping"],
        protein_path=protein_path,
        seed=seed,
        popsize=popsize,
        maxiter=maxiter,
        max_attempts=max_attempts,
        project_anchors=False,
    )


def align_binding_pose(
    pose_evolution,
    synthesis_editing,
    *,
    mode="differential_evolution",
    seed=42,
    source_molecule=None,
    reference_pose_xyz=None,
    receptor=None,
    popsize=10,
    maxiter=30,
    max_attempts=3,
):
    if mode != "differential_evolution":
        raise ValueError(f"Unknown pose alignment mode: {mode}")
    return _align_with_de(
        pose_evolution,
        synthesis_editing,
        source_molecule=source_molecule,
        reference_pose_xyz=reference_pose_xyz,
        receptor=receptor,
        seed=seed,
        popsize=popsize,
        maxiter=maxiter,
        max_attempts=max_attempts,
    )
