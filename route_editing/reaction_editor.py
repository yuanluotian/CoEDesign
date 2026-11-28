import copy
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from synthesis.edit_api import apply_extension, apply_removal, apply_replacement
from synthesis.chemical_identity import canonical_smiles, without_stereochemistry, normalize_route
from synthesis.route import MOL_INK, ORIG_ATOM_IDX, ROUTE_INK, SynthesisRoute, get_atom_int_prop, set_atom_prop


DIRECTIONS = ("removal", "extension", "replacement")


def route_from_molecule(molecule):
    source = without_stereochemistry(Chem.RemoveHs(Chem.Mol(molecule)))
    Chem.SanitizeMol(source)
    smiles = canonical_smiles(source)
    route = SynthesisRoute.from_smiles(smiles)
    route.get_root_node().mol = Chem.Mol(source)
    route.get_root_node().smi = smiles
    for atom in route.get_root_mol().GetAtoms():
        index = atom.GetIdx()
        set_atom_prop(atom, MOL_INK, index + 1)
        set_atom_prop(atom, ROUTE_INK, index + 1)
        set_atom_prop(atom, ORIG_ATOM_IDX, index)
    route.refresh_metadata()
    route.validate_topology(validate_atom_map=True)
    return route


def load_route(payload):
    if isinstance(payload, SynthesisRoute):
        return normalize_route(copy.deepcopy(payload))
    if isinstance(payload, (str, Path)):
        return normalize_route(SynthesisRoute.load(payload))
    if isinstance(payload, dict) and "nodes" in payload and "root_index" in payload:
        return normalize_route(SynthesisRoute.from_dict(payload))
    raise ValueError("A serialized SynthesisRoute is required for reaction editing")


def route_to_source_mapping(route, molecule):
    root = route.get_root_mol()
    molecule = Chem.RemoveHs(Chem.Mol(molecule))
    if root.GetNumAtoms() != molecule.GetNumAtoms():
        raise ValueError("Synthesis route root and source ligand have different atom counts")
    if canonical_smiles(root) != canonical_smiles(molecule):
        raise ValueError("Synthesis route root and source ligand are different molecules")
    original = [get_atom_int_prop(atom, ORIG_ATOM_IDX) for atom in root.GetAtoms()]
    if all(value is not None for value in original):
        mapping = [int(value) for value in original]
        if sorted(mapping) != list(range(molecule.GetNumAtoms())):
            raise ValueError("Invalid original-atom index mapping in route")
        for route_index, source_index in enumerate(mapping):
            root_atom = root.GetAtomWithIdx(route_index)
            source_atom = molecule.GetAtomWithIdx(source_index)
            if (
                root_atom.GetAtomicNum() != source_atom.GetAtomicNum()
                or root_atom.GetFormalCharge() != source_atom.GetFormalCharge()
                or root_atom.GetIsotope() != source_atom.GetIsotope()
            ):
                raise ValueError("Original-atom mapping has a chemical identity mismatch")
        for bond in root.GetBonds():
            mapped_bond = molecule.GetBondBetweenAtoms(mapping[bond.GetBeginAtomIdx()], mapping[bond.GetEndAtomIdx()])
            if mapped_bond is None or bond.GetBondType() != mapped_bond.GetBondType():
                raise ValueError("Original-atom mapping does not preserve molecular bonds")
        return mapping
    if all(
        root.GetAtomWithIdx(index).GetAtomicNum() == molecule.GetAtomWithIdx(index).GetAtomicNum()
        for index in range(molecule.GetNumAtoms())
    ) and all(
        molecule.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) is not None
        and molecule.GetBondBetweenAtoms(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()).GetBondType() == bond.GetBondType()
        for bond in root.GetBonds()
    ):
        return list(range(root.GetNumAtoms()))
    matches = molecule.GetSubstructMatches(root, uniquify=False, useChirality=False, maxMatches=1000)
    if not matches:
        raise ValueError("Unable to match route atoms to source ligand")
    if len(matches) != 1:
        raise ValueError("Ambiguous route-to-ligand atom mapping; supply ORIG_ATOM_IDX properties")
    return list(matches[0])


def load_branch_library(entries):
    if isinstance(entries, (str, Path)):
        import json
        entries = json.loads(Path(entries).read_text(encoding="utf-8"))
    if isinstance(entries, dict) and "branches" in entries:
        entries = entries["branches"]
    if entries is None:
        return []
    if not isinstance(entries, (list, tuple)):
        raise TypeError("Branch library must be a list or a JSON file containing branches")
    library = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError("Each branch library entry must be an object")
        name = str(entry.get("name", f"branch_{index}"))
        operation = str(entry.get("operation", "extension")).lower()
        if operation not in {"extension", "replacement"}:
            raise ValueError(f"Invalid branch operation: {operation}")
        if "route" in entry:
            route = load_route(entry["route"])
        elif "route_path" in entry:
            route = load_route(entry["route_path"])
        elif "smiles" in entry:
            route = SynthesisRoute.from_smiles(entry["smiles"])
        else:
            raise ValueError(f"No branch route or smiles for {name}")
        route.validate_topology(validate_atom_map=True)
        template = entry.get("forward_template")
        if operation == "extension" and not isinstance(template, str):
            raise ValueError(f"Extension branch {name} requires forward_template")
        library.append({
            "name": name,
            "operation": operation,
            "route": route,
            "forward_template": template,
            "provenance": str(entry.get("provenance", "unspecified")),
        })
    return library


def _branch_ranking(entries, fragment_vector):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    reference = np.asarray(fragment_vector, dtype=np.float64).reshape(-1)
    if reference.shape != (2048,) or not np.isfinite(reference).all():
        raise ValueError("Fragment prediction must have 2048 finite values")
    ranked = []
    for entry in entries:
        fingerprint = generator.GetFingerprint(entry["route"].get_root_mol())
        vector = np.zeros(2048, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fingerprint, vector)
        mse = float(np.mean((reference - vector) ** 2))
        ranked.append((mse, entry["name"], entry))
    return [item[-1] for item in sorted(ranked, key=lambda value: (value[0], value[1]))]


def _protected_subgraph_preserved(source, target, correspondence, source_atom_ids, protected_atom_ids):
    protected = set(protected_atom_ids)
    source_to_target = correspondence.source_to_edited_atom_idx
    for source_index, atom_id in enumerate(source_atom_ids):
        if atom_id not in protected:
            continue
        target_index = source_to_target.get(source_index)
        if target_index is None:
            return False
        if source.GetAtomWithIdx(source_index).GetAtomicNum() != target.GetAtomWithIdx(target_index).GetAtomicNum():
            return False
    for bond in source.GetBonds():
        first = bond.GetBeginAtomIdx()
        second = bond.GetEndAtomIdx()
        if source_atom_ids[first] not in protected and source_atom_ids[second] not in protected:
            continue
        mapped_first = source_to_target.get(first)
        mapped_second = source_to_target.get(second)
        if mapped_first is None or mapped_second is None:
            return False
        target_bond = target.GetBondBetweenAtoms(mapped_first, mapped_second)
        if target_bond is None or target_bond.GetBondType() != bond.GetBondType():
            return False
    return True


def _to_state_edit(result, state, source_route, route_to_source, operation, entry, mode, *, direction_rank, site_rank):
    edited_route = normalize_route(result.route)
    new_molecule = Chem.Mol(edited_route.get_root_mol())
    Chem.SanitizeMol(new_molecule)
    Chem.RemoveStereochemistry(new_molecule)
    source_molecule = source_route.get_root_mol()
    source_ids = list(state["atom_ids"])
    correspondence = result.correspondence
    mapping = sorted(
        (int(route_to_source[source_route_idx]), int(target_idx))
        for source_route_idx, target_idx in correspondence.source_to_edited_atom_idx.items()
    )
    new_ids = [None] * new_molecule.GetNumAtoms()
    for source_index, target_index in mapping:
        new_ids[target_index] = source_ids[source_index]
    next_atom_id = int(state["next_atom_id"])
    for index, existing in enumerate(new_ids):
        if existing is None:
            new_ids[index] = next_atom_id
            next_atom_id += 1
    source_smiles = canonical_smiles(source_molecule)
    new_smiles = canonical_smiles(new_molecule)
    if source_smiles == new_smiles:
        raise ValueError("Reaction editing returned unchanged molecule")
    return {
        "ligand": {"mol": new_molecule, "atoms": [atom.GetSymbol() for atom in new_molecule.GetAtoms()]},
        "atom_ids": new_ids,
        "next_atom_id": next_atom_id,
        "synthesis_route": edited_route.to_dict(),
        "atom_mapping": mapping,
        "action": operation,
        "site_atom_id": source_ids[route_to_source[result.site.root_atom_indices[0]]],
        "smiles": new_smiles,
        "previous_smiles": source_smiles,
        "branch_name": None if entry is None else entry["name"],
        "branch_provenance": None if entry is None else entry["provenance"],
        "route_validation": result.validation.to_dict(),
        "route_edit_metadata": result.to_metadata_dict(),
        "selection_mode": mode,
        "direction_rank": direction_rank,
        "site_rank": site_rank,
    }


def edit_reaction_route(state, modification_guidance, *, constraints=None, mode="reaction", seed=42):
    constraints = dict(constraints or {})
    molecule = state["ligand"].get("mol") if isinstance(state.get("ligand"), dict) else state.get("ligand")
    if not isinstance(molecule, Chem.Mol):
        raise ValueError("Reaction route editing requires state['ligand']['mol'] as an RDKit molecule")
    if "synthesis_route" not in state or state["synthesis_route"] is None:
        if not state.get("allow_single_molecule_route", False):
            raise ValueError("No synthesis route provided; supply a real route or opt into a single-molecule bootstrap route")
        route = route_from_molecule(molecule)
    else:
        route = load_route(state["synthesis_route"])
    route.validate_topology(validate_atom_map=True)
    route_to_source = route_to_source_mapping(route, molecule)
    source_ids = list(state["atom_ids"])
    n_atoms = molecule.GetNumAtoms()
    if len(source_ids) != n_atoms:
        raise ValueError("RDKit molecule and atom IDs have inconsistent sizes")
    site_logits = np.asarray(modification_guidance["site_logits"], dtype=float).reshape(-1)
    direction_logits = np.asarray(modification_guidance["direction_logits"], dtype=float).reshape(-1)
    if site_logits.shape != (n_atoms,) or direction_logits.shape != (3,):
        raise ValueError("Guidance logits have incorrect shapes")
    if not np.isfinite(site_logits).all() or not np.isfinite(direction_logits).all():
        raise ValueError("Guidance logits are not finite")
    protected = set(constraints.get("protected_atom_ids", []))
    sites = sorted((i for i in range(n_atoms) if source_ids[i] not in protected), key=lambda index: (-site_logits[index], index))
    if mode == "reaction":
        sites = sites[:1]
    elif mode == "reaction_sample":
        rng = np.random.default_rng(seed)
        sites = list(rng.permutation(sites))
        if "max_sites" in constraints:
            sites = sites[:int(constraints["max_sites"])]
    elif mode == "reaction_scan":
        if "max_sites" in constraints:
            sites = sites[:int(constraints["max_sites"])]
    else:
        raise ValueError(f"Invalid reaction route editing mode: {mode}")
    ordered_directions = sorted(range(3), key=lambda index: (-direction_logits[index], index))
    if mode == "reaction_sample":
        ordered_directions = list(rng.permutation([1, 2]))
    elif mode == "reaction":
        ordered_directions = ordered_directions[:1]
    allowed_operations = constraints.get("allowed_operations")
    if allowed_operations is not None:
        allowed = set(allowed_operations)
        if not allowed.issubset({"removal", "extension", "replacement"}):
            raise ValueError("Invalid allowed_operations")
        ordered_directions = [index for index in ordered_directions if DIRECTIONS[index] in allowed]
    library = load_branch_library(state.get("branch_library", []))
    fragment_vector = np.asarray(modification_guidance["fragment_vector"], dtype=float).reshape(-1)
    source_root_mol = route.get_root_mol()
    max_attempts = int(constraints.get("max_reaction_attempts", 0))
    total_attempts = 0
    max_per_operation = max(1, max_attempts // max(len(ordered_directions), 1)) if max_attempts else 0
    for direction_rank, direction_index in enumerate(ordered_directions):
        operation = DIRECTIONS[direction_index]
        attempts = 0
        eligible = [entry for entry in library if entry["operation"] == operation]
        if eligible and mode != "reaction_sample":
            eligible = _branch_ranking(eligible, fragment_vector)
        if "max_branches" in constraints:
            eligible = eligible[:int(constraints["max_branches"])]
        if operation != "removal" and not eligible:
            continue
        for site_rank, source_index in enumerate(sites):
            if (max_attempts and total_attempts >= max_attempts) or (max_per_operation and attempts >= max_per_operation):
                break
            route_index = route_to_source.index(source_index)
            for entry in eligible if operation != "removal" else [None]:
                if (max_attempts and total_attempts >= max_attempts) or (max_per_operation and attempts >= max_per_operation):
                    break
                attempts += 1
                total_attempts += 1
                try:
                    if operation == "removal":
                        results = apply_removal(route, [route_index], max_products_per_reaction=8, max_variants_per_node=16)
                    elif operation == "extension":
                        results = apply_extension(
                            route, [route_index], entry["route"], entry["forward_template"],
                            max_products=8,
                        )
                    else:
                        results = apply_replacement(
                            route, [route_index], entry["route"], max_products_per_reaction=8,
                            max_variants_per_leaf=16,
                        )
                except (ValueError, IndexError, RuntimeError):
                    continue
                for result in results:
                    if not result.validation.is_valid:
                        continue
                    minimum_atoms = int(constraints.get("min_product_heavy_atoms", 2))
                    minimum_survival = float(constraints.get("min_surviving_fraction", 0.5))
                    surviving = result.correspondence.n_surviving
                    if result.route.get_root_mol().GetNumHeavyAtoms() < minimum_atoms:
                        continue
                    if surviving < int(np.ceil(n_atoms * minimum_survival)):
                        continue
                    if not _protected_subgraph_preserved(
                        source_root_mol, result.route.get_root_mol(), result.correspondence,
                        [source_ids[index] for index in route_to_source], protected,
                    ):
                        continue
                    try:
                        return _to_state_edit(result, state, route, route_to_source, operation, entry, mode, direction_rank=direction_rank, site_rank=site_rank)
                    except (ValueError, RuntimeError):
                        continue
    return None
