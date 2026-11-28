import tempfile
import unittest
from pathlib import Path

from inference.coedesign import CoEDesign
from inference.step import Step
from pose.evolution import evolve_binding_pose
from pose.alignment import align_binding_pose
from route_editing.editor import edit_synthesis_route


class InferenceConfigurationTests(unittest.TestCase):
    def test_default_modes(self):
        self.assertEqual(Step().module_modes, {
            "pose_evolution": "diffdock",
            "modification_guidance": "neural",
            "synthesis_route_editing": "reaction",
            "pose_alignment": "differential_evolution",
        })

    def test_unsupported_modes(self):
        for name in Step().module_modes:
            with self.assertRaises(ValueError):
                Step(module_modes={name: "fixed"})
        with self.assertRaises(ValueError):
            evolve_binding_pose({}, mode="fixed")
        with self.assertRaises(ValueError):
            align_binding_pose({}, {}, mode="fixed")
        with self.assertRaises(ValueError):
            edit_synthesis_route({}, {}, {}, mode="fixed")

    def test_missing_initial_ligand(self):
        with tempfile.TemporaryDirectory() as directory:
            protein = Path(directory) / "protein.pdb"
            protein.touch()
            model = CoEDesign(protein)
            with self.assertRaises(NotImplementedError):
                model.denovo()
            with self.assertRaises(ValueError):
                model.load_initial_state("optimization", None, None, "sample", 42)


if __name__ == "__main__":
    unittest.main()
