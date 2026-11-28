import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from torch.utils.data import Dataset

from training.trajectory_dataset import canonical_smiles, fingerprint, get_official_loader, read_index


TRAJECTORY_KEYS = (
    "global_feature_sequence", "torsion_updates", "rotatable_bond_indices",
    "rotation_mask", "bond_mask", "atom_displacements", "atom_mask",
)


def create_ligand_sdf(trajectory, row, output):
    state = trajectory.states[row["state_index"]]
    frame = trajectory.frames[row["state_index"]]
    molecule = Chem.Mol(state.route.get_root_mol())
    identifiers = [int(x) for x in frame.traj_atom_id]
    atomic_numbers = [int(atom.GetAtomicNum()) for atom in molecule.GetAtoms()]
    if identifiers != row["traj_atom_ids"] or atomic_numbers != row["atomic_numbers"]:
        raise ValueError("Official loader atom ordering differs from inspected trajectory index")
    if any(atom.GetAtomicNum() == 1 for atom in molecule.GetAtoms()):
        raise ValueError("Training cache expects heavy atom-only root molecules")
    coordinates = np.asarray(frame.coords, dtype=np.float32)
    if coordinates.shape != (molecule.GetNumAtoms(), 3):
        raise ValueError("Invalid official frame geometry")
    if canonical_smiles(Chem.MolToSmiles(molecule)) != canonical_smiles(Chem.MolToSmiles(state.route.get_root_mol())):
        raise ValueError("Unexpected molecular structure change")
    if molecule.GetNumConformers():
        molecule.RemoveAllConformers()
    conformer = Chem.Conformer(molecule.GetNumAtoms())
    conformer.Set3D(True)
    for index, position in enumerate(coordinates):
        conformer.SetAtomPosition(index, [float(number) for number in position])
    molecule.AddConformer(conformer)
    output.parent.mkdir(parents=True, exist_ok=True)
    with Chem.SDWriter(str(output)) as writer:
        writer.write(molecule)
    loaded = next((mol for mol in Chem.SDMolSupplier(str(output), removeHs=False) if mol is not None), None)
    if loaded is None or loaded.GetNumAtoms() != len(identifiers):
        raise ValueError("Failed to round-trip state SDF")
    if [atom.GetAtomicNum() for atom in loaded.GetAtoms()] != atomic_numbers:
        raise ValueError("SDF writer changed atom order")
    if canonical_smiles(Chem.MolToSmiles(loaded)) != canonical_smiles(Chem.MolToSmiles(molecule)):
        raise ValueError("Written SDF connectivity differs from the official route")
    return atomic_numbers


class GuidanceOnlineDataset(Dataset):
    def __init__(
        self,
        index_path,
        split,
        runtime,
        unimol,
        loader_root,
        protein_pattern,
        sampling_steps=20,
        seed=42,
        loader=None,
        rows=None,
    ):
        self.rows = read_index(index_path, split) if rows is None else [row for row in rows if row["split"] == split]
        self.runtime = runtime
        self.unimol = unimol
        self.loader = loader if loader is not None else get_official_loader(loader_root)
        self.protein_pattern = protein_pattern
        self.sampling_steps = int(sampling_steps)
        self.seed = int(seed)
        self.epoch = 0
        self.split = split
        self.skipped_oversized_receptors = 0
        self.skipped_esm_overlength = 0
        if self.sampling_steps < 5:
            raise ValueError("At least five DiffDock sampling steps are required")

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self.skipped_oversized_receptors = 0
        self.skipped_esm_overlength = 0

    def _seed_for(self, row):
        source = f"{self.seed}|{self.split}|{self.epoch}|{row['trajectory_dir']}|{row['state_index']}"
        return int.from_bytes(hashlib.sha256(source.encode("utf-8")).digest()[:4], "little")

    def __getitem__(self, index):
        row = self.rows[index]
        protein = Path(self.protein_pattern.format(pdb_id=row["pdb_id"]))
        if not protein.is_file():
            raise FileNotFoundError(f"Protein missing for {row['pdb_id']}: {protein}")
        loaded = self.loader(row["trajectory_dir"])
        with tempfile.TemporaryDirectory(prefix="coedesign_online_") as directory:
            ligand_sdf = Path(directory) / "input_ligand.sdf"
            atomic_numbers = create_ligand_sdf(loaded, row, ligand_sdf)
            state = self.runtime.load_initial_state(protein, ligand_sdf, sample_id=row["pdb_id"])
            molecule = state["ligand"]["mol"]
            if [atom.GetAtomicNum() for atom in molecule.GetAtoms()] != atomic_numbers:
                raise ValueError("DiffDock changed official loader atom order")
            try:
                graph = self.runtime.build_graph(state)
            except ValueError as exc:
                reason = str(exc).strip()
                if re.fullmatch(r"The receptor is too large \d+", reason):
                    self.skipped_oversized_receptors += 1
                    event = "skip_oversized_receptor"
                elif re.fullmatch(r"Protein chain \d+ has \d+ residues; ESM2 limit is \d+", reason):
                    self.skipped_esm_overlength += 1
                    event = "skip_esm_overlength"
                else:
                    raise
                print(json.dumps({
                    "event": event,
                    "split": self.split,
                    "pdb_id": row["pdb_id"],
                    "trajectory_dir": row["trajectory_dir"],
                    "state_index": row["state_index"],
                    "reason": reason,
                }), flush=True)
                return None
            from pose.evolution import evolve_binding_pose
            with torch.no_grad():
                result = evolve_binding_pose(
                    state,
                    mode="diffdock",
                    model=self.runtime.model,
                    graph=graph,
                    config=self.runtime.config,
                    device=str(self.runtime.device),
                    seed=self._seed_for(row),
                    sampling_steps=self.sampling_steps,
                )
        trajectory = result["trajectory_features"]
        final_pose = np.asarray(result["pose_xyz"], dtype=np.float32)
        count = len(row["site_target"])
        if final_pose.shape != (count, 3):
            raise ValueError("DiffDock output coordinates and label atom count disagree")
        refined = Chem.Mol(molecule)
        if not refined.GetNumConformers():
            refined.AddConformer(Chem.Conformer(count))
        conformer = refined.GetConformer()
        for atom_idx, xyz in enumerate(final_pose):
            conformer.SetAtomPosition(atom_idx, [float(x) for x in xyz])
        with torch.inference_mode():
            details = self.unimol.encode(protein, refined, pose_xyz=final_pose, return_details=True)
        representations = details["atom_features"].detach().cpu().numpy().astype(np.float32, copy=True)
        atom_mask = details["atom_mask"].detach().cpu().numpy()
        if representations.shape != (1, count, 512) or atom_mask.shape != (1, count) or not bool(atom_mask.all()):
            raise ValueError("Uni-Mol atom features do not match label atoms")
        arrays = {key: np.asarray(trajectory[key]).copy() for key in TRAJECTORY_KEYS}
        if arrays["atom_mask"].shape != (1, count) or not bool(arrays["atom_mask"].all()):
            raise ValueError("DiffDock trajectory atom mask does not match labels")
        if "valid_step_mask" in trajectory:
            arrays["valid_step_mask"] = np.asarray(trajectory["valid_step_mask"], dtype=bool).copy()
        if any(not np.isfinite(value).all() for value in [representations, *arrays.values()]):
            raise ValueError("Non-finite features from online extractors")
        fp, present = fingerprint(row.get("branch_smiles") if row["operation_target"] != 0 else None)
        return {
            "pdb_id": row["pdb_id"],
            "atom_features": representations[0],
            "trajectory": arrays,
            "site_target": np.asarray(row["site_target"], dtype=np.float32),
            "operation_target": int(row["operation_target"]),
            "fragment_target": fp,
            "fragment_valid": present,
        }


def collate_guidance(samples):
    samples = [sample for sample in samples if sample is not None]
    if not samples:
        return None
    batch_size = len(samples)
    atom_count = max(item["atom_features"].shape[0] for item in samples)
    bond_count = max(item["trajectory"]["torsion_updates"].shape[-1] for item in samples)
    atom_features = np.zeros((batch_size, atom_count, 512), dtype=np.float32)
    atom_mask = np.zeros((batch_size, atom_count), dtype=bool)
    site_target = np.zeros((batch_size, atom_count), dtype=np.float32)
    trajectory = {
        "global_feature_sequence": np.zeros((batch_size, 5, 18), dtype=np.float32),
        "torsion_updates": np.zeros((batch_size, 5, bond_count), dtype=np.float32),
        "rotatable_bond_indices": np.zeros((batch_size, bond_count, 2), dtype=np.int64),
        "rotation_mask": np.zeros((batch_size, bond_count, atom_count), dtype=bool),
        "bond_mask": np.zeros((batch_size, bond_count), dtype=bool),
        "atom_displacements": np.zeros((batch_size, 5, atom_count, 3), dtype=np.float32),
        "atom_mask": atom_mask,
    }
    for i, item in enumerate(samples):
        atom_n = item["atom_features"].shape[0]
        bond_n = item["trajectory"]["torsion_updates"].shape[-1]
        atom_features[i, :atom_n] = item["atom_features"]
        atom_mask[i, :atom_n] = True
        site_target[i, :atom_n] = item["site_target"]
        source = item["trajectory"]
        trajectory["global_feature_sequence"][i] = source["global_feature_sequence"][0]
        trajectory["atom_displacements"][i, :, :atom_n] = source["atom_displacements"][0]
        trajectory["torsion_updates"][i, :, :bond_n] = source["torsion_updates"][0]
        trajectory["rotatable_bond_indices"][i, :bond_n] = source["rotatable_bond_indices"][0]
        trajectory["rotation_mask"][i, :bond_n, :atom_n] = source["rotation_mask"][0]
        trajectory["bond_mask"][i, :bond_n] = source["bond_mask"][0]
    return {
        "pdb_ids": [item["pdb_id"] for item in samples],
        "atom_features": torch.from_numpy(atom_features),
        "trajectory": {key: torch.from_numpy(value) for key, value in trajectory.items()},
        "atom_mask": torch.from_numpy(atom_mask),
        "site_target": torch.from_numpy(site_target),
        "operation_target": torch.tensor([item["operation_target"] for item in samples], dtype=torch.long),
        "fragment_target": torch.tensor(np.stack([item["fragment_target"] for item in samples]), dtype=torch.float32),
        "fragment_valid": torch.tensor([item["fragment_valid"] for item in samples], dtype=torch.bool),
    }
