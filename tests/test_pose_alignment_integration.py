import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
from rdkit import Chem

from pose.alignment import generate_conformer, get_torsion_angles, optimize_conformer
from run_pose_alignment import read_sdf, reference_coordinates, run_alignment


class DifferentialEvolutionPoseAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]

    def test_torsion_search_and_anchor_preservation(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=9)
        edited = generate_conformer(Chem.MolFromSmiles("CCOCC"), seed=10)
        reference = np.asarray(source.GetConformer().GetPositions()).copy()
        for index, point in enumerate(reference + np.asarray([7.0, -3.0, 4.0])):
            source.GetConformer().SetAtomPosition(index, point)
        result = optimize_conformer(
            edited, source, [(0, 0), (1, 1), (2, 2)],
            seed=9, popsize=4, maxiter=3, max_attempts=2,
        )
        self.assertTrue(result["accepted"])
        self.assertGreater(result["torsion_count"], 0)
        self.assertGreater(result["torsion_optimization_runs"], 0)
        self.assertEqual(result["mapped_atom_count"], 3)
        self.assertEqual(result["new_atom_count"], 2)
        positions = result["molecule"].GetConformer().GetPositions()
        np.testing.assert_allclose(positions[:3], source.GetConformer().GetPositions()[:3], atol=1e-8)
        self.assertTrue(np.isfinite(positions).all())

    def test_geometry_preserving_fit_does_not_project_anchors(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=9)
        edited = generate_conformer(Chem.MolFromSmiles("CCO"), seed=10)
        positions = source.GetConformer().GetPositions()
        source.GetConformer().SetAtomPosition(1, positions[1] + np.array([1.0, 0.0, 0.0]))
        result = optimize_conformer(edited, source, [(0, 0), (1, 1), (2, 2)], project_anchors=False, max_attempts=1)
        self.assertFalse(result["anchor_projection"])
        self.assertGreater(result["alignment_rmsd"], 0.0)
        before = edited.GetConformer().GetPositions()
        after = result["molecule"].GetConformer().GetPositions()
        np.testing.assert_allclose(np.linalg.norm(before[0] - before[1]), np.linalg.norm(after[0] - after[1]), atol=1e-6)

    def test_rigid_removal_does_not_fake_de_optimization(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=13)
        edited = Chem.RWMol(source)
        edited.RemoveAtom(2)
        edited = Chem.Mol(edited)
        result = optimize_conformer(edited, source, [(0, 0), (1, 1)], max_attempts=3)
        self.assertEqual(result["torsion_count"], 0)
        self.assertEqual(result["torsion_optimization_runs"], 0)
        self.assertEqual(result["mapped_atom_count"], 2)
        self.assertTrue(result["reference_coordinates_preserved"])

    def test_rejects_duplicate_mapping(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=8)
        target = generate_conformer(Chem.MolFromSmiles("CCOC"), seed=9)
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            optimize_conformer(target, source, [(0, 0), (1, 0)])

    def test_rejects_element_mismatch(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=8)
        target = generate_conformer(Chem.MolFromSmiles("CCOC"), seed=9)
        with self.assertRaisesRegex(ValueError, "elements differ"):
            optimize_conformer(target, source, [(2, 0)])

    def test_refinement_original_coordinates_take_priority(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=8)
        original = Chem.Mol(source)
        source_xyz = np.asarray(source.GetConformer().GetPositions())
        for index, point in enumerate(source_xyz + np.asarray([5.0, 5.0, 5.0])):
            source.GetConformer().SetAtomPosition(index, point)
        positions, origin = reference_coordinates(source, original)
        self.assertEqual(origin, "matched_original_sdf_reference")
        np.testing.assert_allclose(positions, original.GetConformer().GetPositions(), atol=1e-6)
        self.assertGreater(np.linalg.norm(positions - source.GetConformer().GetPositions()), 1)

    def test_parse_protein_and_penalize_added_atom_overlap(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=14)
        target = generate_conformer(Chem.MolFromSmiles("CCOCC"), seed=15)
        xyz = source.GetConformer().GetPositions()
        with tempfile.TemporaryDirectory() as directory:
            pdb = Path(directory) / "protein.pdb"
            point = xyz[0] + np.asarray([2, 1, 1])
            pdb.write_text(
                f"ATOM      1  CA  ALA A   1    {point[0]:8.3f}{point[1]:8.3f}{point[2]:8.3f}  1.00  0.00           C\nEND\n",
                encoding="utf-8",
            )
            result = optimize_conformer(
                target, source, [(0, 0), (1, 1), (2, 2)],
                protein_path=pdb, popsize=4, maxiter=2, max_attempts=1,
            )
            self.assertEqual(result["protein_atoms_considered"], 1)
            self.assertTrue(np.isfinite(result["unmapped_atom_clash_penalty"]))

    def test_missing_protein_fails_explicitly(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=8)
        with self.assertRaises(FileNotFoundError):
            optimize_conformer(source, source, [(0, 0)], protein_path="/not/there/protein.pdb")

    def test_editing_metadata_roundtrip(self):
        source = generate_conformer(Chem.MolFromSmiles("CCO"), seed=14)
        edited = generate_conformer(Chem.MolFromSmiles("CCOCC"), seed=15)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_path = root / "original.sdf"
            source_path = root / "source.sdf"
            edited_path = root / "edited.sdf"
            metadata = root / "metadata.json"
            with Chem.SDWriter(str(original_path)) as writer:
                writer.write(source)
            with Chem.SDWriter(str(source_path)) as writer:
                writer.write(source)
            with Chem.SDWriter(str(edited_path)) as writer:
                writer.write(edited)
            metadata.write_text(json.dumps({"atom_mapping": [[0, 0], [1, 1], [2, 2]], "smiles": Chem.MolToSmiles(edited)}))
            args = Namespace(
                source_sdf=source_path, original_sdf=original_path,
                edited_sdf=edited_path, metadata=metadata, reference_xyz=None,
                trajectory=None, protein=None, output=root / "aligned",
                seed=17, popsize=4, maxiter=2, max_attempts=2,
                clash_weight=1.0, anchor_weight=8.0, no_relax=False,
            )
            report = run_alignment(args)
            self.assertTrue(report["accepted"])
            self.assertFalse(report["coordinates_taken_from_route"])
            self.assertEqual(report["rtmscore_status"], "not_run")
            final = read_sdf(args.output / "aligned_ligand.sdf")
            np.testing.assert_allclose(
                final.GetConformer().GetPositions()[:3], source.GetConformer().GetPositions()[:3], atol=1e-3,
            )
            self.assertTrue((args.output / "alignment_report.json").exists())
            self.assertTrue((args.output / "aligned_pose_xyz.npz").exists())


    def test_1a4m_saved_artifacts_if_available(self):
        base = Path("/mnt/data/_1a4m_compatible/test_anchored")
        original_path = Path("/mnt/data/_1a4m_inspect/1a4m/ligand_heavy.sdf")
        if not (base / "edited_ligand_unaligned.sdf").exists() or not original_path.exists():
            self.skipTest("External 1a4m artifacts not available")
        original = read_sdf(original_path)
        edited = read_sdf(base / "edited_ligand_unaligned.sdf")
        metadata = json.loads((base / "edit_metadata.json").read_text())
        output = optimize_conformer(
            edited, original, metadata["atom_mapping"], popsize=4, maxiter=2,
        )
        self.assertEqual(output["mapped_atom_count"], 10)
        self.assertEqual(output["new_atom_count"], 0)
        self.assertEqual(output["torsion_optimization_runs"], 0)
        self.assertLess(output["max_anchor_deviation_angstrom"], 1e-5)


if __name__ == "__main__":
    unittest.main()
