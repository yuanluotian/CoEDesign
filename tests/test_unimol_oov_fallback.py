import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from models.unimol_docking_v2 import UniMolDockingV2FeatureExtractor


class FakeDictionary:
    def __init__(self):
        self.indices = {name: index for index, name in enumerate(("<pad>", "<bos>", "<eos>", "C", "N", "O"))}

    def __len__(self):
        return len(self.indices)

    def bos(self):
        return self.indices["<bos>"]

    def eos(self):
        return self.indices["<eos>"]

    def index(self, symbol):
        return self.indices[symbol]


class UnsupportedAtomTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = FakeDictionary()
        self.extractor = UniMolDockingV2FeatureExtractor.__new__(UniMolDockingV2FeatureExtractor)
        self.extractor.device = torch.device("cpu")
        self.extractor.mol_dictionary = self.dictionary
        self.extractor.pocket_dictionary = self.dictionary
        self.extractor.pocket_radius = 8.0
        self.extractor.max_pocket_atoms = 256
        self.extractor.atom_feature_dim = 512
        self.tmp = tempfile.TemporaryDirectory()
        self.protein = Path(self.tmp.name) / "protein.pdb"
        self.protein.write_text("ATOM      1  CA  ALA A   1       1.000   0.000   0.000  1.00 20.00           C\nEND\n")
        self.inputs = []

        def forward(mol, pocket, atom_count):
            self.inputs.append((mol, pocket, atom_count))
            return torch.ones((1, atom_count, 512), dtype=torch.float32)

        self.extractor._forward_atom_features = forward

    def tearDown(self):
        self.tmp.cleanup()

    def test_unrecognized_magnesium_uses_carbon_token(self):
        tokens = UniMolDockingV2FeatureExtractor._dictionary_tokens(self.dictionary, ["C", "Mg", "O"])
        self.assertEqual(tokens.tolist(), [1, 3, 3, 5, 2])

    def test_multiple_unknown_atoms_retain_positions(self):
        tokens = UniMolDockingV2FeatureExtractor._dictionary_tokens(self.dictionary, ["Mg", "Fe", "O"])
        self.assertEqual(tokens.tolist(), [1, 3, 3, 5, 2])

    def test_supported_atoms_unchanged(self):
        tokens = UniMolDockingV2FeatureExtractor._dictionary_tokens(self.dictionary, ["C", "N", "O"])
        self.assertEqual(tokens.tolist(), [1, 3, 4, 5, 2])

    def test_missing_carbon_fallback_errors(self):
        dictionary = FakeDictionary()
        dictionary.indices.pop("C")
        with self.assertRaisesRegex(ValueError, "no C token"):
            UniMolDockingV2FeatureExtractor._dictionary_tokens(dictionary, ["Mg"])

    def test_encode_preserves_atom_count_coordinates_and_symbols(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("C[Mg]"))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=11), 0)
        molecule = Chem.RemoveHs(molecule)
        original_symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        original_xyz = np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float32)
        details = self.extractor.encode(self.protein, molecule, return_details=True)
        self.assertEqual(tuple(details["atom_features"].shape), (1, 2, 512))
        self.assertEqual(details["ligand_atom_symbols"], original_symbols)
        np.testing.assert_allclose(details["ligand_pose_xyz"], original_xyz)
        self.assertTrue(details["atom_mask"].all())
        self.assertEqual(details["unimol_substitutions"], [{"atom_index": 1, "original_symbol": "Mg", "unimol_symbol": "C"}])
        self.assertEqual(self.inputs[0][0]["tokens"].tolist(), [[1, 3, 3, 2]])
        self.assertEqual(self.inputs[0][2], 2)
        self.assertEqual([atom.GetSymbol() for atom in molecule.GetAtoms()], original_symbols)


if __name__ == "__main__":
    unittest.main()
