import json
import tempfile
import unittest
from pathlib import Path

from run_coedesign import argument_parser, inspect_inputs, last_json, resolve_paths, run_pipeline


class CoEDesignSingleStepIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.protein = self.root / "protein.pdb"
        self.ligand = self.root / "ligand.sdf"
        self.protein.write_text("ATOM\n")
        self.ligand.write_text("ligand\n")
        self.routes = self.root / "routes"
        self.routes.mkdir()
        (self.routes / "route_0000.json").write_text('{"route":"0"}')
        (self.routes / "route_0001.json").write_text('{"route":"1"}')
        self.checkpoints = self.root / "checkpoints"
        required = [
            "score_model/model_parameters.yml",
            "score_model/best_ema_inference_epoch_model.pt",
            "unimol_docking_v2_240517.pt",
            "Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth",
            "unimol_dicts/dict_mol.txt",
            "unimol_dicts/dict_pkt.txt",
        ]
        for name in required:
            path = self.checkpoints / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test")
        source = self.project / "unimol" / "models" / "docking_pose_v2.py"
        source.parent.mkdir(parents=True)
        source.write_text("pass")
        for name in (
            "run_diffdock_pose.py", "run_unimol_guidance.py", "prepare_1a4m_route.py",
            "run_synthesis_route.py", "run_pose_alignment.py", "run_rtmscore.py",
        ):
            (self.project / name).write_text("pass")
        self.output = self.root / "result"
        self.args = argument_parser().parse_args([
            "--protein", str(self.protein),
            "--ligand", str(self.ligand),
            "--route", str(self.routes),
            "--checkpoint-root", str(self.checkpoints),
            "--output", str(self.output),
            "--route-index", "1",
            "--device", "cpu",
            "--guidance-checkpoint", str(self.checkpoints / "unimol_docking_v2_240517.pt"),
        ])
        self.calls = []

    @staticmethod
    def parameter(command, name):
        return Path(command[command.index(name) + 1])

    def runner(self, stage, command, root, log_path):
        self.calls.append((stage, command))
        output = self.parameter(command, "--output") if "--output" in command else self.parameter(command, "--output-dir")
        output.mkdir(parents=True, exist_ok=True) if not stage.startswith("rtmscore") else output.parent.mkdir(parents=True, exist_ok=True)
        if stage == "pose_evolution":
            (output / "refined_pose.sdf").write_text("refined")
            (output / "trajectory_features.npz").write_text("features")
            (output / "pose_summary.json").write_text(json.dumps({"ligand_atoms": 19, "accepted_updates": 9, "stop_reason": "converged"}))
        if stage == "modification_guidance":
            (output / "unimol_atom_features.npz").write_text("features")
            (output / "guidance_predictions.npz").write_text("features")
        if stage == "route_preparation":
            filename = "route_0001.json" if "route_0001.json" in [file.name for file in self.routes.iterdir()] else "route_0000.json"
            (output / filename).write_text("prepared")
            (output / "original_reference_xyz.npz").write_text("xyz")
            (output / "route_preparation_report.json").write_text("{}")
        if stage == "synthesis_route_editing":
            if getattr(self, "reject_reaction", False):
                return json.dumps({"status": "rejected_no_valid_reaction", "guidance_status": "random_initialization_not_trained"})
            (output / "edited_ligand_unaligned.sdf").write_text("edited")
            (output / "edited_route.json").write_text("route")
            (output / "edit_metadata.json").write_text("{}")
            return "[RDKit] warning\n" + json.dumps({"status": "accepted", "route_validation_valid": True, "operation": "removal", "product_smiles": "CCO"})
        if stage.startswith("pose_alignment"):
            (output / "aligned_ligand.sdf").write_text("aligned")
            (output / "alignment_report.json").write_text(json.dumps({"accepted": not getattr(self, "reject_alignment", False), "method": "anchored_rigid_alignment_no_torsions", "torsion_optimization_runs": 0}))
        if stage.startswith("rtmscore"):
            pose = self.parameter(command, "--ligand")
            reference = Path(command[command.index("--ligand") + 2])
            score = getattr(self, "candidate_score", 29.960247)
            output.write_text(json.dumps({"ranking": [{"path": str(pose), "score": score}, {"path": str(reference), "score": 30.0}]}))
        return "{}"

    def test_end_to_end_entry_wires_all_stages_and_saves_outputs(self):
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertEqual(result["status"], "completed")
        self.assertEqual([stage for stage, _ in self.calls], [
            "pose_evolution", "modification_guidance", "route_preparation",
            "synthesis_route_editing", "pose_alignment", "rtmscore",
        ])
        self.assertEqual(result["rtmscore"], 29.960247)
        self.assertEqual((self.output / "final_ligand.sdf").read_text(), "aligned")
        self.assertEqual((self.output / "final_route.json").read_text(), "route")
        self.assertEqual(result["selected_route"], str(self.routes / "route_0001.json"))
        route_command = self.calls[3][1]
        self.assertIn("--scan", route_command)
        self.assertEqual(self.parameter(route_command, "--original-sdf"), self.ligand)
        self.assertEqual(self.parameter(self.calls[4][1], "--original-sdf"), self.ligand)
        self.assertEqual(self.parameter(self.calls[5][1], "--reference-ligand"), self.ligand)
        self.assertEqual(result["guidance_status"], str(self.checkpoints / "unimol_docking_v2_240517.pt"))
        self.assertNotIn("--sample-actions", route_command)
        self.assertEqual(read_status(self.output), "completed")

    def test_rtmscore_absolute_and_relative_rejection(self):
        self.candidate_score = 14.0
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertEqual(result["status"], "rejected_rtmscore")
        self.assertEqual(len(result["alignment_attempts"]), 2)
        self.assertEqual(result["alignment_attempts"][0]["reason"], "excessive_rtmscore_drop")
        self.assertFalse((self.output / "final_ligand.sdf").exists())

    def test_rtmscore_acceptance_retry(self):
        def runner(stage, command, root, logfile):
            self.candidate_score = 9.0 if stage == "rtmscore" else 20.0
            return self.runner(stage, command, root, logfile)
        result = run_pipeline(self.args, self.project, runner=runner)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["alignment_attempts"][0]["reason"], "below_rtmscore_floor")
        self.assertTrue(result["alignment_attempts"][1]["accepted"])
        self.assertEqual(result["rtmscore"], 20.0)

    def test_guided_requires_checkpoint(self):
        self.args.guidance_checkpoint = None
        with self.assertRaisesRegex(ValueError, "requires --guidance-checkpoint"):
            run_pipeline(self.args, self.project, runner=self.runner)

    def test_rejected_reaction_stops_before_alignment(self):
        self.reject_reaction = True
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertEqual(result["status"], "rejected_no_valid_reaction")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(read_status(self.output), "rejected_no_valid_reaction")
        self.assertFalse((self.output / "final_ligand.sdf").exists())

    def test_rejected_alignment_stops_before_scoring(self):
        self.reject_alignment = True
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertEqual(result["status"], "rejected_pose_alignment")
        self.assertEqual(len(self.calls), 6)
        self.assertFalse((self.output / "rtmscore").exists())

    def test_stage_exception_is_recorded(self):
        def failing(stage, command, root, logfile):
            if stage == "modification_guidance":
                raise RuntimeError("Injected failure")
            return self.runner(stage, command, root, logfile)
        with self.assertRaisesRegex(RuntimeError, "Injected failure"):
            run_pipeline(self.args, self.project, runner=failing)
        result = json.loads((self.output / "inference_summary.json").read_text())
        self.assertEqual(result["failed_stage"], "modification_guidance")
        self.assertEqual(result["stages"]["modification_guidance"]["status"], "failed")

    def test_check_only_and_invalid_route_selection(self):
        self.args.check_only = True
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertTrue(result["ready"])
        self.assertEqual(result["requirements"]["route"]["selected_index"], 1)
        self.assertFalse(self.output.exists())
        self.args.route_index = 99
        result = run_pipeline(self.args, self.project, runner=self.runner)
        self.assertIsNone(result["requirements"]["route"]["selected_file"])
        self.args.check_only = False
        with self.assertRaisesRegex(ValueError, "route-index"):
            run_pipeline(self.args, self.project, runner=self.runner)

    def test_json_file_route_is_staged_under_route_input(self):
        self.args.route = self.routes / "route_0000.json"
        self.args.route_index = 0
        result = run_pipeline(self.args, self.project, runner=self.single_route_runner)
        self.assertEqual(result["status"], "completed")
        staged = self.output / "route_input" / "route_0000.json"
        self.assertEqual(staged.read_text(), '{"route":"0"}')

    def single_route_runner(self, stage, command, root, logfile):
        if stage == "route_preparation":
            output = self.parameter(command, "--output")
            output.mkdir(parents=True, exist_ok=True)
            (output / "route_0000.json").write_text("prepared")
            (output / "original_reference_xyz.npz").write_text("xyz")
            (output / "route_preparation_report.json").write_text("{}")
            self.calls.append((stage, command))
            return "{}"
        return self.runner(stage, command, root, logfile)

    def test_missing_resource_is_explicit(self):
        (self.checkpoints / "unimol_dicts" / "dict_pkt.txt").unlink()
        report = inspect_inputs(self.args, resolve_paths(self.args, self.project))
        self.assertFalse(report["pocket_dictionary"]["exists"])
        with self.assertRaisesRegex(FileNotFoundError, "pocket_dictionary"):
            run_pipeline(self.args, self.project, runner=self.runner)

    def test_refuses_to_overwrite_existing_run(self):
        self.output.mkdir()
        (self.output / "saved.txt").write_text("keep")
        with self.assertRaisesRegex(FileExistsError, "not empty"):
            run_pipeline(self.args, self.project, runner=self.runner)
        self.assertEqual((self.output / "saved.txt").read_text(), "keep")

    def test_last_json_handles_logs(self):
        self.assertEqual(last_json("log\n{\"status\": \"accepted\"}\n"), {"status": "accepted"})
        with self.assertRaises(ValueError):
            last_json("log without JSON")


def read_status(output):
    return json.loads((output / "inference_summary.json").read_text())["status"]


if __name__ == "__main__":
    unittest.main()
