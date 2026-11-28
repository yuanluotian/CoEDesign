import tempfile
import unittest
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from prepare_1a4m_route import unique_mapping
from run_synthesis_route import write_unaligned_sdf


class RouteCompatibilityTests(unittest.TestCase):
    def _molecule(self, smiles):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=42), 0)
        return Chem.RemoveHs(molecule)

    def test_identity_mapping(self):
        molecule = self._molecule("CCO")
        self.assertEqual(unique_mapping(molecule, molecule), [0, 1, 2])

    def test_rejects_different_chemistry(self):
        with self.assertRaises(ValueError):
            unique_mapping(self._molecule("CCO"), self._molecule("CCN"))

    def test_preserves_original_reference_coordinates(self):
        original = self._molecule("CCO")
        source = Chem.Mol(original)
        conformer = source.GetConformer()
        for index in range(source.GetNumAtoms()):
            conformer.SetAtomPosition(index, np.asarray(conformer.GetAtomPosition(index)) + np.asarray([4.0, -2.0, 1.0]))
        product = self._molecule("CC")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "product.sdf"
            output = write_unaligned_sdf(
                product, path, 42, source, original, [(0, 0), (1, 1)],
            )
            self.assertEqual(output, str(path))
            restored = next(molecule for molecule in Chem.SDMolSupplier(str(path), removeHs=False) if molecule is not None)
            error = np.linalg.norm(
                np.asarray(restored.GetConformer().GetPositions())[:2]
                - np.asarray(original.GetConformer().GetPositions())[:2], axis=-1,
            )
            self.assertLess(float(error.max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
