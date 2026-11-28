import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from route_editing.structure_validation import validate_product_structure
from run_pose_alignment import run_alignment
from run_synthesis_route import write_unaligned_sdf, load_atom_state
from prepare_1a4m_route import unique_mapping
from synthesis.chemical_identity import canonical_smiles


class NonStereochemicalIdentityTests(unittest.TestCase):
    def embed(self, smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(mol, randomSeed=13), 0)
        return Chem.RemoveHs(mol)

    def test_same_connectivity(self):
        cases = [
            ('C[C@H](F)Cl', 'C[C@@H](F)Cl'),
            ('F/C=C/F', 'F/C=C\\F'),
            ('C[C@H](F)Cl', 'CC(F)Cl'),
        ]
        for left, right in cases:
            with self.subTest(left=left, right=right):
                verdict = validate_product_structure(Chem.MolFromSmiles(left), right)
                self.assertEqual(verdict['status'], 'connectivity_match')
                self.assertFalse(verdict['stereochemistry_considered'])
                self.assertEqual(verdict['expected_smiles'], verdict['observed_smiles'])
                self.assertNotIn('@', verdict['expected_smiles'])
                self.assertNotIn('/', verdict['expected_smiles'])

    def test_previous_1a4m_failure_is_accepted(self):
        expected = "O=c1[nH]cnc2c1ncn2[CH][C@H](O)[C@H](O)[C@@H](CO)n1cnc2c(CBr)c[nH]c2c1=O"
        observed = "O=c1[nH]cnc2c1ncn2[CH][C@H](O)[C@H](O)[C@H](CO)n1cnc2c(CBr)c[nH]c2c1=O"
        verdict = validate_product_structure(Chem.MolFromSmiles(observed), expected)
        self.assertEqual(verdict['status'], 'connectivity_match')

    def test_normalized_route_has_no_stereochemical_labels(self):
        from route_editing.reaction_editor import load_route, route_from_molecule
        route = route_from_molecule(Chem.MolFromSmiles('C[C@H](F)Cl'))
        loaded = load_route(route.to_dict())
        self.assertEqual(loaded.get_root_node().smi, 'CC(F)Cl')
        self.assertEqual(canonical_smiles(loaded.get_root_mol()), 'CC(F)Cl')

    def test_reaction_products_are_stereo_agnostic(self):
        from synthesis.reaction_ops import run_forward_reaction
        products = run_forward_reaction(
            '[C:1]-[Cl:2]>>[C:1]-[Br:2]',
            [Chem.MolFromSmiles('C[C@H](F)Cl')],
        )
        self.assertTrue(products)
        for product in products:
            self.assertNotIn('@', product.product_smiles)

    def test_connectivity_remains_strict(self):
        for molecule, expected in [('CCN', 'CCO'), ('CC=O', 'CCO'), ('[N+](C)(C)(C)C', 'N(C)(C)(C)C')]:
            with self.subTest(molecule=molecule):
                with self.assertRaises(ValueError):
                    validate_product_structure(Chem.MolFromSmiles(molecule), expected)

    def test_isotope_is_preserved(self):
        self.assertNotEqual(canonical_smiles('C'), canonical_smiles('[13CH4]'))
        with self.assertRaisesRegex(ValueError, 'connectivity'):
            validate_product_structure(Chem.MolFromSmiles('C'), '[13CH4]')

    def test_atom_mapping_ignores_chirality(self):
        first = Chem.MolFromSmiles('C[C@H](F)Cl')
        second = Chem.MolFromSmiles('C[C@@H](F)Cl')
        self.assertEqual(unique_mapping(first, second), list(range(4)))

    def test_ignores_opposite_stereo_with_fixed_anchors(self):
        original = self.embed('N[C@H](C)C(=O)O')
        edited = Chem.MolFromSmiles('N[C@@H](C)C(=O)F')
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'edited.sdf'
            write_unaligned_sdf(edited, path, 42, original, original, [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)])
            saved = next(m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None)
            self.assertEqual(validate_product_structure(saved, 'N[C@H](C)C(=O)F')['status'], 'connectivity_match')
            for i in range(5):
                self.assertLess(np.linalg.norm(saved.GetConformer().GetAtomPosition(i) - original.GetConformer().GetAtomPosition(i)), 1e-4)

    def test_sdf_roundtrip_and_alignment_do_not_distinguish_stereo(self):
        original = self.embed('C[C@H](O)F')
        edited = Chem.MolFromSmiles('CC(F)Cl')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference_path = root / 'reference.sdf'
            edited_path = root / 'edited.sdf'
            with Chem.SDWriter(str(reference_path)) as writer:
                writer.write(original)
            write_unaligned_sdf(edited, edited_path, 42, original, original, [(0, 0), (1, 1), (3, 2)])
            metadata_path = root / 'metadata.json'
            metadata_path.write_text(json.dumps({'smiles': 'C[C@@H](F)Cl', 'atom_mapping': [[0, 0], [1, 1], [3, 2]]}))
            args = SimpleNamespace(source_sdf=reference_path, original_sdf=reference_path,
                                   edited_sdf=edited_path, metadata=metadata_path,
                                   reference_xyz=None, trajectory=None, protein=None,
                                   seed=42, popsize=5, maxiter=2, max_attempts=1,
                                   clash_weight=1.0, anchor_weight=8.0, no_relax=True,
                                   output=root / 'aligned')
            report = run_alignment(args)
            self.assertTrue(report['accepted'])
            self.assertEqual(report['route_product_structure']['status'], 'connectivity_match')
            self.assertEqual(report['aligned_product_structure']['status'], 'connectivity_match')
            self.assertFalse(report['stereochemistry_considered'])

    def test_next_step_accepts_old_isomeric_state(self):
        mol = Chem.MolFromSmiles('C[C@@H](F)Cl')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'state.json'
            path.write_text(json.dumps({
                'atom_ids': [0, 1, 2, 3],
                'next_atom_id': 4,
                'iteration': 1,
                'ligand_smiles': 'C[C@H](F)Cl',
            }))
            state = load_atom_state(path, mol)
            self.assertEqual(state['iteration'], 1)


if __name__ == '__main__':
    unittest.main()
