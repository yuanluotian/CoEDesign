import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from pose.diffdock_runtime import extract_rotatable_bond_metadata
from pose.evolution import assemble_trajectory_features, evolve_binding_pose
from run_diffdock_pose import save_pose_result


class Graph:
    def __init__(self, edge_index, edge_mask, rotation_mask, atom_count):
        self.nodes = {
            "ligand": SimpleNamespace(
                pos=np.zeros((atom_count, 3), dtype=np.float32),
                edge_mask=torch.as_tensor(edge_mask, dtype=torch.bool),
                mask_rotate=rotation_mask,
            ),
            ("ligand", "lig_bond", "ligand"): SimpleNamespace(
                edge_index=torch.as_tensor(edge_index, dtype=torch.int64),
            ),
        }
        self.atom_ids = list(range(atom_count))

    def __getitem__(self, key):
        return self.nodes[key]


def synthetic_records(atom_count, torsion_count):
    records = []
    position = np.zeros((atom_count, 3), dtype=np.float32)
    for step in range(5):
        previous = position.copy()
        position = previous + np.float32(0.1 * (step + 1))
        records.append({
            "step_index": step + 3,
            "time": 0.9 - step * 0.1,
            "translation": np.array([0.1, 0.2, 0.3], dtype=np.float32),
            "rotation": np.array([0.01, 0.02, 0.03], dtype=np.float32),
            "torsion": np.arange(torsion_count, dtype=np.float32) + np.float32(step),
            "score_head_features": np.full(12, step, dtype=np.float32),
            "previous_pose_xyz": previous,
            "pose_xyz": position.copy(),
        })
    return records


class TrajectoryFeatureTests(unittest.TestCase):
    def test_bond_order_matches_diffdock_mask(self):
        graph = Graph(
            [[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]],
            [False, False, True, False, False, False, True, False],
            np.asarray([[False, False, True, True, True], [False, False, False, False, True]]),
            5,
        )
        metadata = extract_rotatable_bond_metadata(graph)
        np.testing.assert_array_equal(metadata["rotatable_bond_indices"], [[1, 2], [3, 4]])
        self.assertEqual(metadata["rotation_mask"].shape, (2, 5))
        self.assertTrue(metadata["bond_mask"].all())
        np.testing.assert_array_equal(metadata["rotation_mask"][0], [False, False, True, True, True])

    def test_rotation_mask_bad_orientation_rejected(self):
        graph = Graph([[0, 1], [1, 0]], [True, False], [[True, False]], 2)
        with self.assertRaisesRegex(ValueError, "orientation"):
            extract_rotatable_bond_metadata(graph)

    def test_rotation_mask_length_mismatch_rejected(self):
        graph = Graph([[0, 1], [1, 0]], [False, True], np.zeros((0, 2), dtype=bool), 2)
        with self.assertRaisesRegex(ValueError, "shape"):
            extract_rotatable_bond_metadata(graph)

    def test_zero_torsion_metadata(self):
        graph = Graph([[0, 1], [1, 0]], [False, False], np.zeros((0, 2), dtype=bool), 2)
        metadata = extract_rotatable_bond_metadata(graph)
        self.assertEqual(metadata["rotatable_bond_indices"].shape, (0, 2))
        self.assertEqual(metadata["rotation_mask"].shape, (0, 2))

    def test_variable_torsion_dimensions(self):
        for torsion_count in (0, 1, 3, 8):
            with self.subTest(torsion_count=torsion_count):
                records = synthetic_records(atom_count=11, torsion_count=torsion_count)
                bonds = np.array([[i, i + 1] for i in range(torsion_count)], dtype=np.int64).reshape(-1, 2)
                mask = np.zeros((torsion_count, 11), dtype=bool)
                for index in range(torsion_count):
                    mask[index, index + 1:] = True
                result = assemble_trajectory_features(
                    records,
                    atom_count=11,
                    rotatable_bond_indices=bonds,
                    rotation_mask=mask,
                )
                self.assertEqual(result["torsion_updates"].shape, (1, 5, torsion_count))
                self.assertEqual(result["rotatable_bond_indices"].shape, (1, torsion_count, 2))
                self.assertEqual(result["rotation_mask"].shape, (1, torsion_count, 11))
                self.assertEqual(result["bond_mask"].shape, (1, torsion_count))
                self.assertEqual(result["atom_displacements"].shape, (1, 5, 11, 3))
                self.assertEqual(result["feature_sequence"].shape, (1, 5, 23))
                self.assertEqual(result["global_feature_sequence"].shape, (1, 5, 18))
                np.testing.assert_allclose(
                    result["atom_displacements"][0],
                    np.stack([item["pose_xyz"] - item["previous_pose_xyz"] for item in records]),
                )
                np.testing.assert_array_equal(result["torsion_updates"][0, 4], records[4]["torsion"])
                np.testing.assert_allclose(result["final_pose_xyz"][0], records[-1]["pose_xyz"])

    def test_unequal_bond_counts_rejected(self):
        records = synthetic_records(6, 3)
        records[3]["torsion"] = np.zeros(2)
        with self.assertRaisesRegex(ValueError, "bond count"):
            assemble_trajectory_features(records, atom_count=6)

    def test_wrong_bond_index_count_rejected(self):
        records = synthetic_records(6, 3)
        with self.assertRaisesRegex(ValueError, "indices"):
            assemble_trajectory_features(records, atom_count=6, rotatable_bond_indices=np.zeros((2, 2), dtype=int), rotation_mask=np.zeros((3, 6), dtype=bool))

    def test_missing_previous_pose_partially_rejected(self):
        records = synthetic_records(6, 0)
        del records[3]["previous_pose_xyz"]
        with self.assertRaisesRegex(ValueError, "previous_pose_xyz"):
            assemble_trajectory_features(records, atom_count=6)


    def test_export_npz_preserves_raw_features(self):
        molecule = Chem.MolFromSmiles("CCO")
        molecule = Chem.AddHs(molecule)
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=42), 0)
        molecule = Chem.RemoveHs(molecule)
        atom_count = molecule.GetNumAtoms()
        records = synthetic_records(atom_count, 1)
        features = assemble_trajectory_features(records, atom_count=atom_count, rotatable_bond_indices=np.asarray([[0, 1]]), rotation_mask=np.asarray([[False, True, True]]))
        state = {"ligand": {"mol": molecule}, "receptor": {"path": "protein.pdb"}, "atom_ids": list(range(atom_count))}
        result = {"pose_xyz": features["final_pose_xyz"][0], "trajectory_features": features, "accepted_updates": 5, "stop_reason": "converged", "sampling_history": []}
        runtime = SimpleNamespace(checkpoint_root=Path("/checkpoints"), weights_path=Path("/checkpoints/score_model/model.pt"), parameters_path=Path("/checkpoints/score_model/params.yml"), device="cpu")
        with tempfile.TemporaryDirectory() as directory:
            save_pose_result(result, state, Path(directory), runtime)
            archive = np.load(Path(directory) / "trajectory_features.npz")
            self.assertEqual(archive["torsion_updates"].shape, (1, 5, 1))
            self.assertEqual(archive["atom_displacements"].shape, (1, 5, atom_count, 3))
            self.assertEqual(archive["rotation_mask"].shape, (1, 1, atom_count))
            self.assertEqual(archive["global_feature_sequence"].shape, (1, 5, 18))


if __name__ == "__main__":
    unittest.main()
