import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from models.unimol_docking_v2 import UniMolDockingV2FeatureExtractor
from run_unimol_guidance import main


class UniMolSourcePathTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.package = self.root / "unimol"
        self.models = self.package / "models"
        self.models.mkdir(parents=True)
        (self.package / "__init__.py").write_text("")
        (self.models / "docking_pose_v2.py").write_text("")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_unimol_package_as_source_dir(self):
        self.assertEqual(UniMolDockingV2FeatureExtractor._source_model_path(self.package), self.models / "docking_pose_v2.py")
        self.assertEqual(UniMolDockingV2FeatureExtractor._source_python_path(self.package), self.root)

    def test_repository_root_as_source_dir(self):
        self.assertEqual(UniMolDockingV2FeatureExtractor._source_model_path(self.root), self.models / "docking_pose_v2.py")
        self.assertEqual(UniMolDockingV2FeatureExtractor._source_python_path(self.root), self.root)

    def test_check_only_with_flat_unimol_directory(self):
        checkpoint = self.root / "checkpoint.pt"
        checkpoint.touch()
        dictionaries = self.root / "dictionaries"
        dictionaries.mkdir()
        for name in ("dict_mol.txt", "dict_pkt.txt"):
            (dictionaries / name).touch()
        protein = self.root / "protein.pdb"
        ligand = self.root / "ligand.sdf"
        trajectory = self.root / "trajectory.npz"
        for path in (protein, ligand, trajectory):
            path.touch()
        args = [
            "run_unimol_guidance.py", "--check-only", "--source-dir", str(self.package),
            "--checkpoint", str(checkpoint), "--dictionary-dir", str(dictionaries),
            "--protein", str(protein), "--ligand", str(ligand), "--trajectory", str(trajectory),
        ]
        with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()) as capture:
            main()
        report = json.loads(capture.getvalue())
        self.assertTrue(all(value["exists"] for value in report.values()))
        self.assertEqual(report["unimol_source"]["path"], str(self.models / "docking_pose_v2.py"))

    def test_missing_source_raises(self):
        with self.assertRaisesRegex(FileNotFoundError, "Cannot find Uni-Mol"):
            UniMolDockingV2FeatureExtractor._source_python_path(self.root / "missing")


if __name__ == "__main__":
    unittest.main()
