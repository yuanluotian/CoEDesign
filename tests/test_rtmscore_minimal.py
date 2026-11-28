import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from models.rtmscore import RTMScore, RTMScoreScorer, load_rtmscore
from models.rtmscore_features import ligand_graph, protein_graph


class RTMScoreMinimalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.molecule = Chem.AddHs(Chem.MolFromSmiles('CCO'))
        AllChem.EmbedMolecule(cls.molecule, randomSeed=7)
        cls.molecule = Chem.RemoveHs(cls.molecule)
        xyz = cls.molecule.GetConformer().GetPositions()
        cls.pdb = cls.root / 'protein.pdb'
        pdb = []
        residues = [('ALA', 1, ['N', 'CA', 'C', 'O', 'CB']), ('GLY', 2, ['N', 'CA', 'C', 'O'])]
        base = xyz.mean(axis=0)
        serial = 1
        for name, number, atoms in residues:
            for k, atom in enumerate(atoms):
                pos = base + [number * 1.7 + k * 0.15, 1.0 + k * 0.12, 0.8 + k * 0.08]
                element = atom[:1]
                pdb.append(f'ATOM  {serial:5d} {atom:<4s} {name:>3s} A{number:4d}    {pos[0]:8.3f}{pos[1]:8.3f}{pos[2]:8.3f}{1.00:6.2f}{20.00:6.2f}          {element:>2s}\n')
                serial += 1
        pdb.append('END\n')
        cls.pdb.write_text(''.join(pdb))
        cls.reference = cls.root / 'reference.sdf'
        writer = Chem.SDWriter(str(cls.reference))
        writer.write(cls.molecule)
        writer.close()
        cls.ckpt = cls.root / 'test.pth'
        torch.manual_seed(7)
        network = RTMScore(ligand_dim=32, protein_dim=32, ligand_layers=2, protein_layers=2)
        torch.save({'model_state_dict': network.state_dict()}, cls.ckpt)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_ligand_features(self):
        graph = ligand_graph(self.molecule)
        self.assertEqual(tuple(graph.nodes.shape), (3, 41))
        self.assertEqual(tuple(graph.edges.shape), (4, 10))
        self.assertEqual(tuple(graph.positions.shape), (3, 3))

    def test_protein_features(self):
        graph = protein_graph(self.pdb, self.molecule.GetConformer().GetPositions())
        self.assertEqual(tuple(graph.nodes.shape), (2, 41))
        self.assertEqual(tuple(graph.edges.shape), (2, 5))
        self.assertEqual(tuple(graph.positions.shape), (2, 24, 3))

    def test_state_dict_strict_loading(self):
        network = load_rtmscore(self.ckpt)
        self.assertEqual(network.z_pi.weight.shape[0], 10)
        self.assertEqual(len(network.prot_model.gt_block), 2)

    def test_deterministic_score(self):
        scorer = RTMScoreScorer(self.ckpt, reference_ligand=self.reference)
        first = scorer(self.pdb, self.molecule)
        second = scorer(self.pdb, self.molecule)
        self.assertTrue(np.isfinite(first))
        self.assertGreaterEqual(first, 0.0)
        self.assertAlmostEqual(first, second, places=5)
        self.assertEqual(len(scorer._cache), 1)

    def test_distance_cutoff(self):
        scorer = RTMScoreScorer(self.ckpt, reference_ligand=self.reference)
        xyz = self.molecule.GetConformer().GetPositions() + 100.0
        score = scorer(self.pdb, self.molecule, xyz)
        self.assertEqual(score, 0.0)

    def test_reject_missing_model(self):
        with self.assertRaises(FileNotFoundError):
            load_rtmscore(self.root / 'missing.pth')

    def test_state_dict_matches_named_modules(self):
        model = RTMScore(ligand_dim=32, protein_dim=32, ligand_layers=2, protein_layers=2)
        expected = [
            'lig_model.gt_block.0.mha_module.edge_feats_projection.weight',
            'prot_model.gt_block.1.O_node_feats.weight',
            'MLP.1.running_mean',
            'z_sigma.weight',
            'bond_types.weight',
        ]
        for name in expected:
            self.assertIn(name, model.state_dict())


if __name__ == '__main__':
    unittest.main()
