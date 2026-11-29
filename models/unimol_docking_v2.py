import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem


class UniMolDockingV2FeatureExtractor:
    def __init__(
        self,
        checkpoint_path=Path(__file__).resolve().parents[1] / "checkpoints/Uni-Mol-Docking-V2/unimol_docking_v2_240517.pt",
        dictionary_dir=Path(__file__).resolve().parents[1] / "checkpoints/Uni-Mol-Docking-V2/unimol_dicts",
        source_dir=Path(__file__).resolve().parents[1] / "unimol",
        device="cuda:0",
        pocket_radius=8.0,
        max_pocket_atoms=256,
        model=None,
        mol_dictionary=None,
        pocket_dictionary=None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the current PyTorch environment")
        self.pocket_radius = float(pocket_radius)
        self.max_pocket_atoms = int(max_pocket_atoms)
        if self.pocket_radius <= 0 or self.max_pocket_atoms < 1:
            raise ValueError("Invalid pocket extraction parameters")
        self.checkpoint_path = Path(checkpoint_path).expanduser()
        self.source_dir = Path(source_dir).expanduser()
        self.dictionary_dir = None
        self.missing_checkpoint_keys = ()
        self.unexpected_checkpoint_keys = ()
        if model is None:
            self.model, self.mol_dictionary, self.pocket_dictionary = self._load_model(dictionary_dir)
        else:
            if mol_dictionary is None or pocket_dictionary is None:
                raise ValueError("Injected models require both token dictionaries")
            self.model = model
            self.mol_dictionary = mol_dictionary
            self.pocket_dictionary = pocket_dictionary
        self.model = self.model.to(self.device).eval()
        self.atom_feature_dim = int(self.model.mol_model.embed_tokens.embedding_dim)

    @staticmethod
    def _source_model_path(source_dir):
        source_dir = Path(source_dir).expanduser()
        direct_path = source_dir / "models" / "docking_pose_v2.py"
        nested_path = source_dir / "unimol" / "models" / "docking_pose_v2.py"
        if direct_path.is_file():
            return direct_path
        if nested_path.is_file():
            return nested_path
        return direct_path

    @staticmethod
    def _source_python_path(source_dir):
        model_path = UniMolDockingV2FeatureExtractor._source_model_path(source_dir)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Cannot find Uni-Mol Docking V2 source: {model_path}. "
                "Expected /data/CoEDesign/unimol/models/docking_pose_v2.py"
            )
        package_dir = model_path.parent.parent
        if not (package_dir / "__init__.py").is_file():
            raise FileNotFoundError(f"Uni-Mol package initializer is missing: {package_dir / '__init__.py'}")
        return package_dir.parent

    def _find_dictionaries(self, selected):
        directory = Path(selected).expanduser() if selected is not None else self.checkpoint_path.parent / "unimol_dicts"
        missing = [name for name in ("dict_mol.txt", "dict_pkt.txt") if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Uni-Mol dictionaries in {directory}: {missing}")
        return directory

    def _load_model(self, dictionary_dir):
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(self.checkpoint_path)
        import_path = self._source_python_path(self.source_dir)
        if str(import_path) not in sys.path:
            sys.path.insert(0, str(import_path))
        try:
            from unicore import checkpoint_utils
            from unicore.data import Dictionary
            from unimol.models.docking_pose_v2 import DockingPoseV2Model
        except ImportError as error:
            raise ImportError(
                "Uni-Mol Docking V2 requires its original source and the unicore package "
                "in the active Python environment"
            ) from error
        directory = self._find_dictionaries(dictionary_dir)
        self.dictionary_dir = directory
        mol_dictionary = Dictionary.load(str(directory / "dict_mol.txt"))
        pocket_dictionary = Dictionary.load(str(directory / "dict_pkt.txt"))
        mol_dictionary.add_symbol("[MASK]", is_special=True)
        pocket_dictionary.add_symbol("[MASK]", is_special=True)
        parameters = Namespace(
            recycling=1,
            finetune_pair_encoder=False,
            activate_edit_site=False,
            activate_edit_direction=False,
            activate_edit_frag=False,
            activate_translation=False,
            activate_rotation=False,
            activate_torsion=False,
        )
        model = DockingPoseV2Model(parameters, mol_dictionary, pocket_dictionary)
        checkpoint = checkpoint_utils.load_checkpoint_to_cpu(str(self.checkpoint_path))
        weights = checkpoint.get("model", checkpoint)
        if all(key.startswith("module.") for key in weights):
            weights = {key.removeprefix("module."): value for key, value in weights.items()}
        essential = ("mol_model.", "pocket_model.", "concat_decoder.", "coord_decoder.", "concat_gbf.", "concat_gbf_proj.")
        model_weights = model.state_dict()
        for prefix in essential:
            expected = {key for key in model_weights if key.startswith(prefix)}
            provided = {key for key in weights if key.startswith(prefix)}
            if not expected or not expected.issubset(provided):
                missing = sorted(expected - provided)
                raise RuntimeError(f"Checkpoint missing required Uni-Mol weights for {prefix}: {missing[:5]}")
        outcome = model.load_state_dict(weights, strict=False)
        self.missing_checkpoint_keys = tuple(outcome.missing_keys)
        self.unexpected_checkpoint_keys = tuple(outcome.unexpected_keys)
        if any(key.startswith(essential) for key in outcome.missing_keys):
            raise RuntimeError("Core Uni-Mol Docking V2 weights were not restored")
        return model, mol_dictionary, pocket_dictionary

    @staticmethod
    def _read_ligand(ligand, coordinates=None):
        if isinstance(ligand, (str, Path)):
            path = Path(ligand)
            if not path.is_file():
                raise FileNotFoundError(path)
            records = Chem.SDMolSupplier(str(path), removeHs=False)
            molecule = next((record for record in records if record is not None), None)
            if molecule is None:
                raise ValueError(f"Cannot read a valid molecule from {path}")
        elif isinstance(ligand, Chem.Mol):
            molecule = Chem.Mol(ligand)
        elif isinstance(ligand, dict) and isinstance(ligand.get("mol"), Chem.Mol):
            molecule = Chem.Mol(ligand["mol"])
        else:
            raise ValueError("Uni-Mol features require an RDKit molecule or an SDF path")
        molecule = Chem.RemoveHs(molecule)
        if not molecule.GetNumAtoms():
            raise ValueError("Ligand must have at least one atom")
        if not molecule.GetNumConformers():
            raise ValueError("Ligand has no 3D conformer")
        xyz = np.asarray(molecule.GetConformer().GetPositions() if coordinates is None else coordinates, dtype=np.float32)
        atoms = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        if xyz.shape != (len(atoms), 3) or not np.isfinite(xyz).all():
            raise ValueError("Ligand coordinates must have shape [N,3] with finite values")
        if any(atom.GetAtomicNum() == 1 for atom in molecule.GetAtoms()):
            raise ValueError("Explicit hydrogen atoms remain after ligand preprocessing")
        return atoms, xyz

    @staticmethod
    def _read_protein(protein_path):
        from Bio.PDB import PDBParser
        path = Path(protein_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        protein = PDBParser(QUIET=True).get_structure("receptor", str(path))
        coordinates = []
        elements = []
        first_model = next(protein.get_models())
        for residue in first_model.get_residues():
            if residue.id[0] != " ":
                continue
            for atom in residue.get_atoms():
                element = atom.element.strip().upper()
                if element not in {"C", "N", "O", "S", "P", "F", "CL", "BR", "I"}:
                    continue
                point = np.asarray(atom.get_coord(), dtype=np.float32)
                if np.isfinite(point).all():
                    elements.append(element.capitalize())
                    coordinates.append(point)
        if not elements:
            raise ValueError("No supported heavy protein atoms found in PDB")
        return elements, np.stack(coordinates)

    def _select_pocket(self, elements, coordinates, ligand_coordinates):
        differences = coordinates[:, None, :] - ligand_coordinates[None, :, :]
        squared = np.sum(differences * differences, axis=-1)
        nearest_distance = np.sqrt(np.min(squared, axis=1))
        candidates = np.flatnonzero(nearest_distance <= self.pocket_radius)
        if len(candidates) == 0:
            raise ValueError("No protein atoms lie within the requested pocket radius")
        if len(candidates) > self.max_pocket_atoms:
            order = np.argsort(nearest_distance[candidates], kind="stable")[:self.max_pocket_atoms]
            candidates = np.sort(candidates[order])
        return [elements[index] for index in candidates], coordinates[candidates]

    @staticmethod
    def _dictionary_tokens(dictionary, symbols):
        indices = getattr(dictionary, "indices", None)
        if indices is not None:
            if any(symbol not in indices for symbol in symbols):
                if "C" not in indices:
                    raise ValueError("Uni-Mol dictionary has no C token for unsupported atom substitution")
                symbols = [symbol if symbol in indices else "C" for symbol in symbols]
        ids = [int(dictionary.bos())] + [int(dictionary.index(symbol)) for symbol in symbols] + [int(dictionary.eos())]
        return np.asarray(ids, dtype=np.int64)

    @staticmethod
    def _model_inputs(dictionary, symbols, coordinates, origin, device):
        tokens = UniMolDockingV2FeatureExtractor._dictionary_tokens(dictionary, symbols)
        local = np.asarray(coordinates - origin, dtype=np.float32)
        centered = np.zeros((len(symbols) + 2, 3), dtype=np.float32)
        centered[1:-1] = local
        distances = np.zeros((len(symbols) + 2, len(symbols) + 2), dtype=np.float32)
        distances[1:-1, 1:-1] = np.linalg.norm(local[:, None] - local[None, :], axis=-1)
        edge_type = tokens[:, None] * len(dictionary) + tokens[None, :]
        return {
            "tokens": torch.as_tensor(tokens[None], device=device),
            "coords": torch.as_tensor(centered[None], device=device),
            "distance": torch.as_tensor(distances[None], device=device),
            "edge_type": torch.as_tensor(edge_type[None], device=device, dtype=torch.long),
        }

    @staticmethod
    def _distance_attention(model, coordinates, edge_type):
        pair_features = model.gbf(coordinates, edge_type)
        pair_bias = model.gbf_proj(pair_features)
        batch_size, length, _, head_count = pair_bias.shape
        return pair_bias.permute(0, 3, 1, 2).contiguous().view(batch_size * head_count, length, length)

    def _forward_atom_features(self, mol, pocket, atom_count):
        model = self.model
        mol_length = mol["tokens"].shape[1]
        pocket_length = pocket["tokens"].shape[1]
        mol_padding = mol["tokens"].eq(model.mol_model.padding_idx)
        pocket_padding = pocket["tokens"].eq(model.pocket_model.padding_idx)
        mol_bias = self._distance_attention(model.mol_model, mol["distance"], mol["edge_type"])
        pocket_bias = self._distance_attention(model.pocket_model, pocket["distance"], pocket["edge_type"])
        mol_rep, mol_pair = model.mol_model.encoder(
            model.mol_model.embed_tokens(mol["tokens"]),
            padding_mask=mol_padding,
            attn_mask=mol_bias,
        )[:2]
        pocket_rep, pocket_pair = model.pocket_model.encoder(
            model.pocket_model.embed_tokens(pocket["tokens"]),
            padding_mask=pocket_padding,
            attn_mask=pocket_bias,
        )[:2]
        joint_rep = torch.cat((mol_rep, pocket_rep), dim=1)
        joint_padding = torch.cat((mol_padding, pocket_padding), dim=1)
        total_length = mol_length + pocket_length
        head_count = int(model.mol_model.args.encoder_attention_heads)
        joint_bias = joint_rep.new_zeros((mol_rep.shape[0] * head_count, total_length, total_length))
        joint_bias[:, :mol_length, :mol_length] = mol_pair.permute(0, 3, 1, 2).reshape(-1, mol_length, mol_length)
        joint_bias[:, mol_length:, mol_length:] = pocket_pair.permute(0, 3, 1, 2).reshape(-1, pocket_length, pocket_length)
        for index in range(int(model.args.recycling)):
            output = model.concat_decoder(joint_rep, padding_mask=joint_padding, attn_mask=joint_bias)
            joint_rep, joint_pair = output[:2]
            if index + 1 < int(model.args.recycling):
                joint_bias = joint_pair.permute(0, 3, 1, 2).reshape(-1, total_length, total_length)
        token_count = len(self.mol_dictionary) + len(self.pocket_dictionary)
        joint_tokens = torch.cat((mol["tokens"], pocket["tokens"] + len(self.mol_dictionary)), dim=1)
        joint_edge_types = joint_tokens.unsqueeze(-1) * token_count + joint_tokens.unsqueeze(-2)
        joint_coords = torch.cat((mol["coords"], pocket["coords"]), dim=1)
        joint_distances = torch.cdist(joint_coords, joint_coords)
        spatial_features = model.concat_gbf(joint_distances, joint_edge_types)
        spatial_bias = model.concat_gbf_proj(spatial_features)
        batch_size, _, _, heads = spatial_bias.shape
        spatial_bias = spatial_bias.permute(0, 3, 1, 2).reshape(batch_size * heads, total_length, total_length)
        spatial_rep = model.coord_decoder(joint_rep, padding_mask=joint_padding, attn_mask=spatial_bias)[0]
        features = spatial_rep[:, 1:1 + atom_count, :]
        if features.shape != (1, atom_count, self.atom_feature_dim):
            raise RuntimeError("Uni-Mol coordinate decoder returned unexpected atom feature dimensions")
        if not bool(torch.isfinite(features).all()):
            raise RuntimeError("Uni-Mol features contain NaN or Inf")
        return features

    def encode(self, protein_path, ligand, pose_xyz=None, return_details=False):
        ligand_atoms, ligand_xyz = self._read_ligand(ligand, pose_xyz)
        receptor_atoms, receptor_xyz = self._read_protein(protein_path)
        pocket_atoms, pocket_xyz = self._select_pocket(receptor_atoms, receptor_xyz, ligand_xyz)
        origin = ligand_xyz.mean(axis=0)
        mol_inputs = self._model_inputs(self.mol_dictionary, ligand_atoms, ligand_xyz, origin, self.device)
        pocket_inputs = self._model_inputs(self.pocket_dictionary, pocket_atoms, pocket_xyz, origin, self.device)
        with torch.inference_mode():
            features = self._forward_atom_features(mol_inputs, pocket_inputs, len(ligand_atoms))
        if not return_details:
            return features
        known_symbols = getattr(self.mol_dictionary, "indices", None)
        substitutions = [
            {"atom_index": index, "original_symbol": symbol, "unimol_symbol": "C"}
            for index, symbol in enumerate(ligand_atoms)
            if known_symbols is not None and symbol not in known_symbols
        ]
        return {
            "atom_features": features,
            "atom_mask": torch.ones((1, len(ligand_atoms)), dtype=torch.bool, device=self.device),
            "ligand_atom_symbols": ligand_atoms,
            "unimol_substitutions": substitutions,
            "ligand_pose_xyz": ligand_xyz,
            "pocket_atom_count": len(pocket_atoms),
            "pocket_atoms": pocket_atoms,
            "pocket_xyz": pocket_xyz,
            "feature_stage": "first_coord_decoder_pass_on_refined_pose",
        }

    def feature_provider(self, state, pose_evolution):
        receptor = state["receptor"]
        protein_path = receptor["path"] if isinstance(receptor, dict) else receptor
        return self.encode(protein_path, state["ligand"], pose_evolution["pose_xyz"])
