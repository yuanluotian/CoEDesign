import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from pose.alignment import align_binding_pose, generate_conformer, get_torsion_angles
from pose.evolution import assemble_trajectory_features, calculate_pose_rmsd, evaluate_pose_update
from pose.validation import validate_binding_pose


class PoseModuleTests(unittest.TestCase):
    def test_rmsd_without_superposition(self):
        old = np.zeros((3, 3), dtype=np.float32)
        new = old + np.array([1, 0, 0], dtype=np.float32)
        self.assertAlmostEqual(calculate_pose_rmsd(old, new), 1)
        self.assertFalse(evaluate_pose_update(old, new + 1)["accepted"])
        self.assertTrue(evaluate_pose_update(old, old + 0.1)["stop"])

    def test_feature_shapes(self):
        records = []
        for i in range(5):
            records.append({
                "step_index": i,
                "time": 1.0 - i * 0.1,
                "translation": np.ones(3),
                "rotation": np.zeros(3),
                "torsion": np.array([0.1]),
                "score_head_features": np.ones(12),
                "pose_xyz": np.ones((3, 3)),
            })
        result = assemble_trajectory_features(records, atom_count=3)
        self.assertEqual(result["translation"].shape, (1, 5, 3))
        self.assertEqual(result["torsion_statistics"].shape, (1, 5, 5))
        self.assertEqual(result["score_head_features"].shape, (1, 5, 12))

    def test_de_alignment_with_mapping(self):
        source = generate_conformer(Chem.MolFromSmiles("CCCO"), seed=12)
        source_xyz = source.GetConformer().GetPositions().copy() + np.array([7.0, -3.0, 2.0])
        updated = Chem.MolFromSmiles("CCCCO")
        alignment = align_binding_pose(
            {"pose_xyz": source_xyz},
            {
                "ligand": {"mol": updated},
                "atom_mapping": [(0, 0), (1, 1), (2, 2), (3, 4)],
                "atom_ids": list(range(updated.GetNumAtoms())),
            },
            source_molecule=source,
            mode="differential_evolution",
            seed=12,
            popsize=5,
            maxiter=3,
        )
        self.assertTrue(alignment["accepted"], alignment.get("reason"))
        self.assertEqual(alignment["pose_xyz"].shape, (5, 3))
        self.assertTrue(np.isfinite(alignment["pose_xyz"]).all())
        self.assertLess(alignment["alignment_rmsd"], 2.0)

    def test_validation_not_faked(self):
        result = validate_binding_pose({"accepted": True, "pose_xyz": np.ones((3, 3))})
        self.assertEqual(result["validation_status"], "skipped")
        self.assertIsNone(result["rtmscore"])
        self.assertTrue(result["accepted"])
        scored = validate_binding_pose(
            {"accepted": True, "pose_xyz": np.ones((3, 3))},
            scorer=lambda *_args: 0.4,
            threshold=0.5,
        )
        self.assertFalse(scored["accepted"])
        self.assertEqual(scored["validation_status"], "rejected")

    def test_no_import_of_torch_scatter(self):
        from pathlib import Path
        import ast

        root = Path(__file__).resolve().parents[1] / "diffdock"
        for path in root.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertTrue(all(not alias.name.startswith("torch_scatter") for alias in node.names))
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith("torch_scatter"))


if __name__ == "__main__":
    unittest.main()
