from __future__ import annotations

from argparse import Namespace
import hashlib
import os
import json
from argparse import Namespace
from functools import partial
from pathlib import Path

import numpy as np


class ModelConfig(Namespace):
    def __contains__(self, key):
        return hasattr(self, key)


def extract_rotatable_bond_metadata(graph):
    import torch

    ligand = graph["ligand"]
    edge_store = graph["ligand", "lig_bond", "ligand"]
    atom_count = int(ligand.pos.shape[0])
    edges = torch.as_tensor(edge_store.edge_index).detach().cpu().numpy()
    edge_mask = torch.as_tensor(ligand.edge_mask, dtype=torch.bool).detach().cpu().numpy()
    if edges.ndim != 2 or edges.shape[0] != 2 or edge_mask.shape != (edges.shape[1],):
        raise ValueError("Invalid DiffDock-L ligand edge_index or edge_mask")
    if not np.issubdtype(edges.dtype, np.integer):
        raise ValueError("DiffDock-L bond indices must be integers")
    selected = np.asarray(edges.T[edge_mask], dtype=np.int64).reshape(-1, 2)
    if selected.size and ((selected < 0).any() or (selected >= atom_count).any()):
        raise ValueError("DiffDock-L torsion edge references an invalid ligand atom")

    mask = ligand.mask_rotate
    if isinstance(mask, (list, tuple)) and len(mask) == 1 and getattr(mask[0], "ndim", None) == 2:
        mask = mask[0]
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.shape != (len(selected), atom_count):
        raise ValueError(f"DiffDock-L mask_rotate shape {mask.shape} disagrees with {(len(selected), atom_count)}")
    if len(selected):
        index = np.arange(len(selected))
        if np.any(mask[index, selected[:, 0]]) or not np.all(mask[index, selected[:, 1]]):
            raise ValueError("DiffDock-L torsion edge orientation disagrees with mask_rotate")
        if not np.all(mask.any(axis=1)):
            raise ValueError("DiffDock-L torsion edge has no affected atoms")
    if hasattr(graph, "atom_ids") and len(graph.atom_ids) != atom_count:
        raise ValueError("DiffDock-L ligand atom IDs disagree with graph coordinates")
    return {
        "rotatable_bond_indices": selected.copy(),
        "rotation_mask": mask.copy(),
        "bond_mask": np.ones(len(selected), dtype=bool),
    }


class DiffDockRuntime:
    def __init__(
        self,
        checkpoint_root=Path(__file__).resolve().parents[1] / "checkpoints",
        device="cuda:0",
        esm_cache_dir=None,
        esm_model_path=None,
    ):
        import torch
        import yaml

        self.checkpoint_root = Path(checkpoint_root).expanduser().resolve()
        self.score_dir = self.checkpoint_root / "DiffDock-L/score_model"
        self.parameters_path = self.score_dir / "model_parameters.yml"
        self.weights_path = self.score_dir / "best_ema_inference_epoch_model.pt"
        self.esm_cache_dir = Path(esm_cache_dir) if esm_cache_dir else self.checkpoint_root / "ESM-2/protein_esm"
        self.esm_model_path = Path(esm_model_path) if esm_model_path else self.checkpoint_root / "ESM-2/esm2_t33_650M_UR50D.pt"
        self.device = torch.device(device)
        for path in (self.parameters_path, self.weights_path):
            if not path.is_file():
                raise FileNotFoundError(f"DiffDock-L model resource missing: {path}")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but torch.cuda.is_available() is False")
        with self.parameters_path.open("r", encoding="utf-8") as stream:
            parameters = yaml.safe_load(stream)
        if not isinstance(parameters, dict):
            raise ValueError(f"Invalid DiffDock-L model configuration: {self.parameters_path}")
        self.config = ModelConfig(**parameters)
        os.environ["COEDESIGN_CHECKPOINT_ROOT"] = str(self.checkpoint_root)
        from diffdock.utils.diffusion_utils import t_to_sigma
        from diffdock.utils.utils import get_model

        self.model = get_model(
            self.config,
            self.device,
            t_to_sigma=partial(t_to_sigma, args=self.config),
            no_parallel=True,
            old=False,
        )
        try:
            weights = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            weights = torch.load(self.weights_path, map_location="cpu")
        if not isinstance(weights, dict):
            raise TypeError(f"Unexpected checkpoint format: {self.weights_path}")
        self.model.load_state_dict(weights, strict=True)
        self.model = self.model.to(self.device).eval()
        self._esm_cache = {}

    @staticmethod
    def get_chain_sequences(protein_path):
        import numpy as np
        import prody
        from diffdock.datasets.parse_chi import aa_idx2aa_short, get_onehot_sequence

        protein = prody.parsePDB(str(protein_path))
        if protein is None or protein.ca is None:
            raise ValueError(f"Protein has no C-alpha coordinates: {protein_path}")
        ca = protein.ca
        one_hot = get_onehot_sequence(ca.getSequence())
        chain_ids = np.asarray([str(s) + str(c) for s, c in zip(ca.getSegnames(), ca.getChids())])
        if len(one_hot) != len(chain_ids):
            raise ValueError("Protein sequence and C-alpha coordinates disagree")
        sequences = []
        for chain_id in np.unique(chain_ids):
            aa_indices = np.argmax(one_hot[chain_ids == chain_id], axis=1)
            sequences.append("".join(aa_idx2aa_short[int(index)] for index in aa_indices))
        if not sequences or any(not sequence for sequence in sequences):
            raise ValueError("Protein contains no valid chains")
        return sequences

    @staticmethod
    def validate_embeddings(embeddings, sequences):
        import torch

        if not isinstance(embeddings, (list, tuple)) or len(embeddings) != len(sequences):
            raise ValueError("ESM embeddings must contain one tensor per protein chain")
        validated = []
        for index, (embedding, sequence) in enumerate(zip(embeddings, sequences)):
            if not isinstance(embedding, torch.Tensor) or tuple(embedding.shape) != (len(sequence), 1280):
                raise ValueError(f"ESM chain {index} must have shape ({len(sequence)}, 1280)")
            if not bool(torch.isfinite(embedding).all()):
                raise ValueError(f"ESM chain {index} contains NaN or Inf")
            validated.append(embedding.float().cpu())
        return validated

    def load_esm_embeddings(self, protein_path, sequences):
        import torch

        protein_path = Path(protein_path).expanduser().resolve()
        key = (str(protein_path), tuple(sequences))
        if key in self._esm_cache:
            return self._esm_cache[key]
        self.esm_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = self.esm_cache_dir / f"{protein_path.stem}_esm_embeds.pt"
        metadata_file = self.esm_cache_dir / f"{protein_path.stem}_esm_meta.json"
        sequence_digest = hashlib.sha256("\0".join(sequences).encode("utf-8")).hexdigest()
        if cache_file.is_file():
            if metadata_file.is_file():
                metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
                if metadata.get("sequence_sha256") != sequence_digest:
                    raise ValueError(f"Cached ESM protein sequence differs from current PDB: {cache_file}")
            try:
                embeddings = torch.load(cache_file, map_location="cpu", weights_only=True)
            except TypeError:
                embeddings = torch.load(cache_file, map_location="cpu")
            validated = self.validate_embeddings(embeddings, sequences)
            self._esm_cache[key] = validated
            return validated
        if not self.esm_model_path.is_file():
            raise FileNotFoundError(f"Missing ESM checkpoint and uncached protein: {self.esm_model_path}")
        import esm

        with torch.serialization.safe_globals([Namespace]):
            esm_model, alphabet = esm.pretrained.load_model_and_alphabet(
                str(self.esm_model_path)
            )


        esm_model = esm_model.eval().to(self.device)
        batch_converter = alphabet.get_batch_converter()
        embeddings = []
        try:
            for index, sequence in enumerate(sequences):
                if len(sequence) > 1022:
                    raise ValueError(f"Protein chain {index} has {len(sequence)} residues; ESM2 limit is 1022")
                _, _, tokens = batch_converter([(f"chain_{index}", sequence)])
                tokens = tokens.to(self.device)
                with torch.inference_mode():
                    output = esm_model(tokens, repr_layers=[33], return_contacts=False)
                embeddings.append(output["representations"][33][0, 1:len(sequence) + 1].float().cpu())
        finally:
            esm_model.to("cpu")
            del esm_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        validated = self.validate_embeddings(embeddings, sequences)
        torch.save(validated, cache_file)
        metadata_file.write_text(json.dumps({"sequence_sha256": sequence_digest, "chain_lengths": [len(sequence) for sequence in sequences]}, indent=2), encoding="utf-8")
        self._esm_cache[key] = validated
        return validated

    def load_initial_state(self, protein_path, ligand_path, sample_id="pose"):
        from rdkit import Chem

        protein_path = Path(protein_path).expanduser().resolve()
        ligand_path = Path(ligand_path).expanduser().resolve()
        for path in (protein_path, ligand_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if ligand_path.suffix.lower() != ".sdf":
            raise ValueError("DiffDock-L input must be a 3D ligand SDF")
        supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False, sanitize=True)
        ligand = next((mol for mol in supplier if mol is not None), None)
        if ligand is None or ligand.GetNumConformers() == 0:
            raise ValueError(f"Cannot load 3D ligand from {ligand_path}")
        ligand = Chem.RemoveHs(Chem.Mol(ligand), sanitize=True)
        if not bool(self.config.remove_hs):
            ligand = Chem.AddHs(ligand, addCoords=True)
        xyz = np.asarray(ligand.GetConformer().GetPositions(), dtype=np.float32)
        if xyz.shape != (ligand.GetNumAtoms(), 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid input SDF coordinates")
        atoms = [atom.GetSymbol() for atom in ligand.GetAtoms()]
        atom_ids = list(range(len(atoms)))
        return {
            "sample_id": str(sample_id),
            "iteration": 0,
            "receptor": {"path": str(protein_path)},
            "ligand": {"atoms": atoms, "mol": ligand},
            "atom_ids": atom_ids,
            "next_atom_id": len(atoms),
            "pose_xyz": xyz,
            "synthesis_route": {"root_atoms": atoms.copy(), "edits": []},
        }

    def build_graph(self, state):
        import torch
        from rdkit import Chem
        from torch_geometric.data import HeteroData
        from diffdock.datasets.process_mols import get_lig_graph_with_matching, moad_extract_receptor_structure

        protein_path = Path(state["receptor"]["path"]).expanduser().resolve()
        ligand = state["ligand"]
        ligand_mol = ligand.get("mol") if isinstance(ligand, dict) else ligand
        if not isinstance(ligand_mol, Chem.Mol):
            raise ValueError("Real DiffDock-L graph construction needs an RDKit Mol in state['ligand']['mol']")
        molecule = Chem.Mol(ligand_mol)
        coordinates = np.asarray(state["pose_xyz"], dtype=np.float32)
        if coordinates.shape != (molecule.GetNumAtoms(), 3) or not np.isfinite(coordinates).all():
            raise ValueError("Ligand XYZ and RDKit atom count disagree")
        if molecule.GetNumConformers() == 0:
            molecule.AddConformer(Chem.Conformer(molecule.GetNumAtoms()), assignId=True)
        molecule.RemoveAllConformers()
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        for index, xyz in enumerate(coordinates):
            conformer.SetAtomPosition(index, [float(x) for x in xyz])
        molecule.AddConformer(conformer, assignId=True)
        if bool(self.config.remove_hs):
            if any(atom.GetAtomicNum() == 1 for atom in molecule.GetAtoms()):
                raise ValueError("remove_hs model requires heavy-atom state representation")
            molecule_for_graph = Chem.AddHs(molecule, addCoords=True)
        else:
            molecule_for_graph = molecule
        graph = HeteroData()
        graph.name = state["sample_id"]
        graph.mol = molecule_for_graph
        graph.success = True
        get_lig_graph_with_matching(
            molecule_for_graph,
            graph,
            popsize=None,
            maxiter=None,
            matching=False,
            keep_original=False,
            num_conformers=1,
            remove_hs=bool(self.config.remove_hs),
        )
        graph_xyz = graph["ligand"].pos.float()
        if tuple(graph_xyz.shape) != tuple(coordinates.shape) or not torch.allclose(
            graph_xyz.cpu(), torch.as_tensor(coordinates), atol=1e-3, rtol=0
        ):
            raise ValueError("DiffDock-L graph reordered ligand atoms or changed coordinates")
        sequences = self.get_chain_sequences(protein_path)
        embeddings = self.load_esm_embeddings(protein_path, sequences)
        moad_extract_receptor_structure(
            path=str(protein_path),
            complex_graph=graph,
            neighbor_cutoff=float(self.config.receptor_radius),
            max_neighbors=getattr(self.config, "c_alpha_max_neighbors", None),
            lm_embeddings=[embedding.numpy() for embedding in embeddings],
            knn_only_graph=not bool(getattr(self.config, "not_knn_only_graph", True)),
            all_atoms=bool(self.config.all_atoms),
            atom_cutoff=getattr(self.config, "atom_radius", None),
            atom_max_neighbors=getattr(self.config, "atom_max_neighbors", None),
        )
        if graph["receptor"].pos.shape[0] != sum(map(len, sequences)):
            raise ValueError("Protein graph residues and ESM embeddings have different lengths")
        center = graph["receptor"].pos.mean(dim=0, keepdim=True)
        graph["receptor"].pos -= center
        graph["ligand"].pos -= center
        if "atom" in graph.node_types:
            graph["atom"].pos -= center
        graph.original_center = center.cpu()
        graph.atom_ids = list(state["atom_ids"])
        extract_rotatable_bond_metadata(graph)
        if not torch.allclose(graph["ligand"].pos.cpu() + center.cpu(), torch.as_tensor(coordinates), atol=1e-3, rtol=0):
            raise ValueError("Protein-frame centering changed the ligand coordinates")
        return graph
