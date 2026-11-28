from __future__ import annotations

import importlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator


OPERATIONS = {"DETACH": 0, "REMOVAL": 0, "ATTACH": 1, "EXTENSION": 1, "SWAP": 2, "REPLACEMENT": 2}
DIRECTION_LABELS = ("removal", "extension", "replacement")


def get_value(value, key, default=None):
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def discover_trajectories(dataset_root):
    root = Path(dataset_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Trajectory dataset directory is missing: {root}")
    return sorted(path.parent for path in root.glob("*/*/traj_*/trajectory.json"))


def get_official_loader(loader_root=None):
    if loader_root is not None:
        source = str(Path(loader_root).expanduser().resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
    try:
        module = importlib.import_module("trajectory")
    except ImportError as exc:
        raise ImportError("Cannot import the official trajectory.load_saved_trajectory loader. Supply --loader-root pointing to the dataset_curation source root.") from exc
    loader = getattr(module, "load_saved_trajectory", None)
    if not callable(loader):
        raise ImportError("The imported trajectory module does not expose load_saved_trajectory()")
    return loader


def resolve_operation(value):
    name = get_value(value, "value", value)
    key = str(name).split(".")[-1].strip().upper()
    if key not in OPERATIONS:
        raise ValueError(f"Unsupported route operation: {name}")
    return OPERATIONS[key]


def canonical_smiles(smiles):
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return Chem.MolToSmiles(mol, isomericSmiles=False)


def resolve_branch_smiles(action):
    uid = get_value(action, "selected_branch_uid")
    for field in ("added_branch", "removed_branch"):
        branch = get_value(action, field)
        if branch is None:
            continue
        branch_uid = get_value(branch, "branch_uid")
        if uid is not None and branch_uid is not None and str(uid) != str(branch_uid):
            continue
        smiles = get_value(branch, "root_smiles")
        if smiles:
            return canonical_smiles(smiles)
    return None


def fingerprint(smiles, bits=2048):
    if smiles is None:
        return np.zeros(bits, dtype=np.float32), False
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid branch root SMILES: {smiles}")
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits, includeChirality=False)
    return np.asarray(generator.GetFingerprint(mol), dtype=np.float32), True


def _validate_frame(frame, state, number):
    molecule = state.route.get_root_mol()
    n_atoms = molecule.GetNumAtoms()
    ids = np.asarray(frame.traj_atom_id, dtype=np.int64)
    coordinates = np.asarray(frame.coords)
    original_indices = np.asarray(frame.atom_idx)
    atomic_numbers = np.asarray(frame.atomic_num)
    if ids.shape != (n_atoms,) or len(np.unique(ids)) != n_atoms:
        raise ValueError(f"State {number} has duplicate or missing TRAJ_ATOM_ID")
    declared_count = get_value(state, "n_atoms")
    if declared_count is not None and int(declared_count) != n_atoms:
        raise ValueError(f"State {number} declared atom count differs from the root molecule")
    if coordinates.shape != (n_atoms, 3) or coordinates.dtype != np.float32 or not np.isfinite(coordinates).all():
        raise ValueError(f"State {number} has invalid restored coordinates")
    if original_indices.shape != (n_atoms,) or not np.array_equal(original_indices, np.arange(n_atoms)):
        raise ValueError(f"State {number} is not aligned with RDKit atom order")
    actual_numbers = np.asarray([atom.GetAtomicNum() for atom in molecule.GetAtoms()])
    if not np.array_equal(atomic_numbers, actual_numbers):
        raise ValueError(f"State {number} has inconsistent atomic numbers")
    if n_atoms < 1:
        raise ValueError(f"State {number} contains an empty ligand")
    return molecule, ids, coordinates


def validate_trajectory(
    path,
    loader,
    direction="reverse",
    allowed_operations=(0, 1, 2),
    invalid_site_policy="raise",
    invalid_records=None,
):
    if invalid_site_policy not in ("raise", "skip"):
        raise ValueError(f"Unsupported invalid_site_policy: {invalid_site_policy}")
    path = Path(path)
    with (path / "trajectory.json").open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("schema_version") != 3 or manifest.get("storage_format") != "compact_v3":
        raise ValueError(f"Unsupported trajectory format: {path}")
    if manifest.get("coordinate_encoding") != "s0_full_plus_added_atom_deltas":
        raise ValueError(f"Unexpected coordinate encoding: {path}")
    if manifest.get("coordinate_dtype") != "float32":
        raise ValueError(f"Unexpected coordinate dtype: {path}")
    coordinate_file = manifest.get("coordinate_file")
    if coordinate_file != "coordinates.npz" or not (path / coordinate_file).is_file():
        raise ValueError(f"Missing or unexpected compact_v3 coordinate file: {path}")
    length = int(manifest.get("trajectory_length", -1))
    if length < 1 or len(manifest.get("states", ())) != length + 1 or len(manifest.get("transitions", ())) != length:
        raise ValueError(f"Invalid compact_v3 manifest states/transitions: {path}")
    loaded = loader(str(path))
    if loaded.length != length or len(loaded.states) != length + 1 or len(loaded.frames) != length + 1 or len(loaded.transitions) != length:
        raise ValueError(f"Inconsistent state/transition counts: {path}")
    molecules = []
    state_ids = []
    for i in range(length + 1):
        mol, ids, _ = _validate_frame(loaded.frames[i], loaded.states[i], i)
        molecules.append(mol)
        state_ids.append(set(ids.tolist()))
    pdb_id = path.parent.parent.name
    if not pdb_id or pdb_id == ".":
        raise ValueError(f"Cannot infer PDB ID from path {path}")
    records = []
    counts = Counter()
    for index, transition in enumerate(loaded.transitions):
        parent = loaded.frames[index]
        child = loaded.frames[index + 1]
        delta = transition.atom_transition
        surviving = {int(x) for x in get_value(delta, "surviving_traj_atom_ids", ())}
        removed = {int(x) for x in get_value(delta, "removed_traj_atom_ids", ())}
        added = {int(x) for x in get_value(delta, "added_traj_atom_ids", ())}
        if surviving & removed or surviving & added or removed & added:
            raise ValueError(f"Overlapping atom transition sets: {path} {index}")
        if surviving | removed != state_ids[index] or surviving | added != state_ids[index + 1]:
            raise ValueError(f"Atom correspondence sets disagree: {path} {index}")
        forward = transition.action
        inverse = transition.inverse_action
        if not bool(get_value(inverse, "policy_executable", False)):
            raise ValueError(f"Non-executable inverse action: {path} {index}")
        forward_ids = [int(x) for x in get_value(forward, "site_traj_atom_ids", ())]
        inverse_ids = [int(x) for x in get_value(inverse, "site_traj_atom_ids", ())]
        parent_id_set = state_ids[index]
        child_id_set = state_ids[index + 1]
        missing_forward = sorted(set(forward_ids) - parent_id_set)
        missing_inverse = sorted(set(inverse_ids) - child_id_set)
        if missing_forward or missing_inverse:
            diagnostic = {
                "reason": "site_traj_atom_id_not_in_input_state",
                "trajectory_dir": str(path.resolve()),
                "transition_index": index,
                "forward_operation": str(get_value(forward, "operation")),
                "inverse_operation": str(get_value(inverse, "policy_operation")),
                "forward_site_traj_atom_ids": forward_ids,
                "inverse_site_traj_atom_ids": inverse_ids,
                "missing_forward_traj_atom_ids": missing_forward,
                "missing_inverse_traj_atom_ids": missing_inverse,
                "parent_traj_atom_ids": sorted(parent_id_set),
                "child_traj_atom_ids": sorted(child_id_set),
                "surviving_traj_atom_ids": sorted(surviving),
                "removed_traj_atom_ids": sorted(removed),
                "added_traj_atom_ids": sorted(added),
            }
            if invalid_site_policy == "raise":
                if missing_forward:
                    raise ValueError(
                        f"Forward action site not present in parent: {path} {index}; "
                        f"missing={missing_forward}; operation={diagnostic['forward_operation']}"
                    )
                raise ValueError(
                    f"Inverse action site not present in child: {path} {index}; "
                    f"missing={missing_inverse}; operation={diagnostic['inverse_operation']}"
                )
            counts["invalid_site_transitions"] += 1
            if missing_forward:
                counts["invalid_forward_site"] += 1
            if missing_inverse:
                counts["invalid_inverse_site"] += 1
            if invalid_records is not None:
                invalid_records.append(diagnostic)
            continue
        if direction == "reverse":
            chosen_frame = child
            action = inverse
            chosen_ids = inverse_ids
            state_index = index + 1
            operation = resolve_operation(get_value(action, "policy_operation"))
        elif direction == "forward":
            chosen_frame = parent
            action = forward
            chosen_ids = forward_ids
            state_index = index
            operation = resolve_operation(get_value(action, "operation"))
        else:
            raise ValueError(f"Unsupported training direction: {direction}")
        counts[DIRECTION_LABELS[operation]] += 1
        if operation not in allowed_operations:
            counts["filtered_operation"] += 1
            continue
        if not chosen_ids:
            counts["filtered_empty_site"] += 1
            continue
        frame_ids = np.asarray(chosen_frame.traj_atom_id, dtype=np.int64)
        target = np.isin(frame_ids, chosen_ids).astype(np.float32)
        branch_smiles = resolve_branch_smiles(action) if operation != 0 else None
        counts["fragment_labeled" if branch_smiles else "fragment_unlabeled"] += 1
        records.append({
            "pdb_id": pdb_id,
            "trajectory_dir": str(path.resolve()),
            "transition_index": index,
            "state_index": state_index,
            "direction": direction,
            "operation_target": operation,
            "site_target": target.astype(int).tolist(),
            "traj_atom_ids": frame_ids.tolist(),
            "atomic_numbers": [int(x) for x in chosen_frame.atomic_num],
            "branch_uid": str(get_value(action, "selected_branch_uid")) if get_value(action, "selected_branch_uid") is not None else None,
            "forward_operation": str(get_value(forward, "operation")),
            "forward_site_traj_ids": forward_ids,
            "inverse_operation": str(get_value(inverse, "policy_operation")),
            "inverse_site_traj_ids": inverse_ids,
            "state_atom_counts": [len(state_ids[index]), len(state_ids[index + 1])],
            "frame_coordinate_shape": list(np.asarray(chosen_frame.coords).shape),
            "branch_smiles": branch_smiles,
            "noise_level": float(get_value(loaded.states[state_index], "noise_level", 0.0)),
        })
        counts["indexed"] += 1
    return records, dict(counts)


def group_splits(pdb_ids, seed=42, ratios=(0.8, 0.1, 0.1)):
    if len(ratios) != 3 or any(value < 0 for value in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Ratios must be three nonnegative values summing to one")
    groups = sorted(set(pdb_ids))
    rng = random.Random(seed)
    rng.shuffle(groups)
    count = len(groups)
    validation = int(round(count * ratios[1]))
    testing = int(round(count * ratios[2]))
    if count >= 3 and ratios[1] > 0 and ratios[2] > 0:
        validation = max(1, validation)
        testing = max(1, testing)
    if validation + testing >= count:
        testing = max(0, count - validation - 1)
    result = {}
    for group in groups[:validation]:
        result[group] = "val"
    for group in groups[validation:validation + testing]:
        result[group] = "test"
    for group in groups[validation + testing:]:
        result[group] = "train"
    return result


def write_index(records, path, seed=42, ratios=(0.8, 0.1, 0.1)):
    assignment = group_splits([record["pdb_id"] for record in records], seed, ratios)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            row = dict(record, split=assignment[record["pdb_id"]])
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts[row["split"]] += 1
    return dict(counts)


def read_index(path, split=None):
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


