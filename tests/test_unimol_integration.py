import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from Bio.PDB import PDBParser
from rdkit import Chem
from rdkit.Chem import AllChem

from models.unimol_docking_v2 import UniMolDockingV2FeatureExtractor
from run_unimol_guidance import load_trajectory, verify_ligand_coordinates, run_unimol_guidance


class DictionaryFixture:
    def __init__(self):
        self.indices = {name: index for index, name in enumerate(("<pad>", "<bos>", "<eos>", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"))}

    def __len__(self):
        return len(self.indices)

    def bos(self):
        return 1

    def eos(self):
        return 2

    def index(self, symbol):
        return self.indices[symbol]


class EncoderFixture(torch.nn.Module):
    def forward(self, tokens, padding_mask=None, attn_mask=None):
        batch, atoms, width = tokens.shape
        heads = attn_mask.shape[0] // batch
        pair = attn_mask.reshape(batch, heads, atoms, atoms).permute(0, 2, 3, 1).contiguous()
        return tokens, pair


class TokenEncoderFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(32, 512)
        self.padding_idx = 0
        self.args = type("Args", (), {"encoder_attention_heads": 4})()
        self.encoder = EncoderFixture()
        self.gbf = lambda dist, et: dist.unsqueeze(-1)
        self.gbf_proj = torch.nn.Linear(1, 4)


class JointEncoderFixture(torch.nn.Module):
    def forward(self, rep, padding_mask=None, attn_mask=None):
        batch, atoms, dim = rep.shape
        heads = attn_mask.shape[0] // batch
        pair = attn_mask.reshape(batch, heads, atoms, atoms).permute(0, 2, 3, 1).contiguous()
        interaction = attn_mask.reshape(batch, heads, atoms, atoms).mean(dim=(1, 3)).unsqueeze(-1)
        return rep + interaction, pair


class ModelFixture(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mol_model = TokenEncoderFixture()
        self.pocket_model = TokenEncoderFixture()
        self.concat_decoder = JointEncoderFixture()
        self.coord_decoder = JointEncoderFixture()
        self.concat_gbf = lambda dist, et: dist.unsqueeze(-1)
        self.concat_gbf_proj = torch.nn.Linear(1, 4)
        self.args = type("Args", (), {"recycling": 1})()


class UniMolIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.protein = self.root / "protein.pdb"
        self.protein.write_text(
            "ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00           C\n"
            "ATOM      2  N   ALA A   1       1.700   0.000   0.000  1.00 20.00           N\n"
            "ATOM      3  O   ALA A   1       2.400   0.000   0.000  1.00 20.00           O\n"
            "END\n",
            encoding="utf-8",
        )
        molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=9), 0)
        molecule = Chem.RemoveHs(molecule)
        self.molecule = molecule
        self.ligand = self.root / "ligand.sdf"
        writer = Chem.SDWriter(str(self.ligand))
        writer.write(molecule)
        writer.close()
        self.xyz = np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float32)
        self.extractor = UniMolDockingV2FeatureExtractor(
            model=ModelFixture(),
            mol_dictionary=DictionaryFixture(),
            pocket_dictionary=DictionaryFixture(),
            device="cpu",
            pocket_radius=8.0,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_real_sdf_and_pdb_produce_atom_features(self):
        result = self.extractor.encode(self.protein, self.ligand, return_details=True)
        self.assertEqual(tuple(result["atom_features"].shape), (1, 3, 512))
        self.assertEqual(result["pocket_atom_count"], 3)
        self.assertEqual(result["feature_stage"], "first_coord_decoder_pass_on_refined_pose")
        self.assertTrue(bool(torch.isfinite(result["atom_features"]).all()))
        self.assertTrue(np.allclose(result["ligand_pose_xyz"], self.xyz, atol=1e-3))

    def test_coordinates_influence_spatial_features(self):
        first = self.extractor.encode(self.protein, self.molecule)
        changed = self.xyz.copy()
        changed[0, 0] += 1.0
        second = self.extractor.encode(self.protein, self.molecule, changed)
        self.assertGreater(float(torch.max(torch.abs(first - second))), 1e-6)

    def test_wrong_coordinate_shape_rejected(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.extractor.encode(self.protein, self.ligand, self.xyz[:2])

    def test_dictionary_path_is_absolute(self):
        import inspect
        default = inspect.signature(UniMolDockingV2FeatureExtractor.__init__).parameters["dictionary_dir"].default
        self.assertEqual(default, "/data/coedesign/CoEDesign/checkpoints/unimol_dicts")

    def test_sdf_trajectory_order_verified(self):
        mol, difference = verify_ligand_coordinates(self.ligand, self.xyz)
        self.assertEqual(mol.GetNumAtoms(), 3)
        self.assertLess(difference, 0.005)
        shifted = self.xyz.copy()
        shifted[0] += 2
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            verify_ligand_coordinates(self.ligand, shifted)

    def test_trajectory_fields_checked(self):
        path = self.root / "trajectory.npz"
        np.savez(path, final_pose_xyz=self.xyz[None])
        with self.assertRaisesRegex(ValueError, "Missing DiffDock trajectory"):
            load_trajectory(path)

    def test_guidance_integration_with_saved_trajectory(self):
        trajectory_path = self.root / "trajectory.npz"
        atom_count = self.molecule.GetNumAtoms()
        arrays = {
            "final_pose_xyz": self.xyz[None],
            "global_feature_sequence": np.zeros((1, 5, 18), dtype=np.float32),
            "torsion_updates": np.zeros((1, 5, 0), dtype=np.float32),
            "rotatable_bond_indices": np.zeros((1, 0, 2), dtype=np.int64),
            "rotation_mask": np.zeros((1, 0, atom_count), dtype=bool),
            "bond_mask": np.zeros((1, 0), dtype=bool),
            "atom_displacements": np.zeros((1, 5, atom_count, 3), dtype=np.float32),
            "atom_mask": np.ones((1, atom_count), dtype=bool),
        }
        np.savez(trajectory_path, **arrays)
        with patch("run_unimol_guidance.UniMolDockingV2FeatureExtractor", return_value=self.extractor):
            result = run_unimol_guidance(
                self.protein, self.ligand, trajectory_path,
                self.root / "checkpoint.pt",
                self.root / "dicts", self.root / "unimol", "cpu", 8, 256,
                self.root / "outputs", 42,
            )
        self.assertEqual(result["atom_feature_shape"], [1, 3, 512])
        self.assertEqual(result["guidance_shapes"]["site_logits"], [1, 3])
        self.assertEqual(result["guidance_shapes"]["direction_logits"], [1, 3])
        self.assertEqual(result["guidance_shapes"]["fragment_vector"], [1, 2048])
        with np.load(self.root / "outputs" / "unimol_atom_features.npz") as saved:
            self.assertEqual(saved["atom_features"].shape, (1, 3, 512))


if __name__ == "__main__":
    unittest.main()
