import json
import tempfile
import unittest
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem

from run_coedesign import argument_parser, run_multistep_pipeline
from run_synthesis_route import load_atom_state
from prepare_1a4m_route import unique_mapping


class MultiStepInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.protein = self.root / "protein.pdb"
        self.protein.write_text("ATOM\n")
        self.ligand = self.root / "ligand.sdf"
        self.write_molecule("CCO", self.ligand)
        self.routes = self.root / "routes"
        self.routes.mkdir()
        (self.routes / "route_0000.json").write_text(json.dumps({"example": 0}))
        self.checkpoints = self.root / "checkpoints"
        for filename in (
            "score_model/model_parameters.yml",
            "score_model/best_ema_inference_epoch_model.pt",
            "unimol_docking_v2_240517.pt",
            "Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth",
            "unimol_dicts/dict_mol.txt",
            "unimol_dicts/dict_pkt.txt",
        ):
            path = self.checkpoints / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("test")
        source = self.project / "unimol" / "models" / "docking_pose_v2.py"
        source.parent.mkdir(parents=True)
        source.write_text("pass")
        for filename in (
            "run_diffdock_pose.py", "run_unimol_guidance.py",
            "prepare_1a4m_route.py", "run_synthesis_route.py",
            "run_pose_alignment.py", "run_rtmscore.py",
        ):
            (self.project / filename).write_text("pass")
        self.output = self.root / "output"
        self.args = argument_parser().parse_args([
            "--protein", str(self.protein),
            "--ligand", str(self.ligand),
            "--route", str(self.routes),
            "--checkpoint-root", str(self.checkpoints),
            "--output", str(self.output),
            "--device", "cpu",
            "--guidance-checkpoint", str(self.checkpoints / "unimol_docking_v2_240517.pt"),
            "--steps", "3",
        ])
        self.calls = []
        self.reject_at_step = None
        self.fail_at_step = None
        self.products = {1: "CC", 2: "C", 3: "CCO"}

    def write_molecule(self, smiles, output):
        molecule = Chem.AddHs(Chem.MolFromSmiles(smiles))
        self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=17), 0)
        writer = Chem.SDWriter(str(output))
        writer.write(Chem.RemoveHs(molecule))
        writer.close()

    @staticmethod
    def option(command, name):
        return Path(command[command.index(name) + 1])

    def mock_runner(self, stage, command, project_root, log_path):
        stage_output = self.option(command, "--output") if "--output" in command else self.option(command, "--output-dir")
        step = int(next(part[5:] for part in stage_output.parts if part.startswith("step_")))
        if self.fail_at_step == step and stage == "modification_guidance":
            raise RuntimeError("Simulated second-step failure")
        self.calls.append((step, stage, command))
        output = self.option(command, "--output") if "--output" in command else self.option(command, "--output-dir")
        output.parent.mkdir(parents=True, exist_ok=True)
        if not stage.startswith("rtmscore"):
            output.mkdir(parents=True, exist_ok=True)
        if stage == "pose_evolution":
            source = self.option(command, "--ligand")
            (output / "refined_pose.sdf").write_bytes(source.read_bytes())
            (output / "trajectory_features.npz").write_text("trajectory")
            (output / "pose_summary.json").write_text(json.dumps({"ligand_atoms": 3, "accepted_updates": 5}))
        elif stage == "modification_guidance":
            (output / "unimol_atom_features.npz").write_text("unimol")
            (output / "guidance_predictions.npz").write_text("guidance")
        elif stage == "route_preparation":
            for candidate in self.option(command, "--route-dir").glob("route_*.json"):
                (output / candidate.name).write_bytes(candidate.read_bytes())
            (output / "original_reference_xyz.npz").write_text("xyz")
            (output / "route_preparation_report.json").write_text("{}")
        elif stage == "synthesis_route_editing":
            if step == self.reject_at_step:
                return json.dumps({"status": "rejected_no_valid_reaction"})
            smiles = self.products[step]
            self.write_molecule(smiles, output / "edited_ligand_unaligned.sdf")
            (output / "edited_route.json").write_text(json.dumps({"iteration": step}))
            (output / "edit_metadata.json").write_text("{}")
            state_file = self.option(command, "--state-file") if "--state-file" in command else None
            if state_file:
                previous = json.loads(state_file.read_text())
                atom_ids = previous["atom_ids"][:Chem.MolFromSmiles(smiles).GetNumAtoms()]
                next_id = previous["next_atom_id"]
            else:
                atom_ids = list(range(Chem.MolFromSmiles(smiles).GetNumAtoms()))
                next_id = 3
            (output / "next_state.json").write_text(json.dumps({
                "iteration": step,
                "atom_ids": atom_ids,
                "next_atom_id": next_id,
                "ligand_smiles": Chem.MolToSmiles(Chem.MolFromSmiles(smiles)),
            }))
            return json.dumps({"status": "accepted", "route_validation_valid": True, "operation": "removal", "product_smiles": smiles})
        elif stage.startswith("pose_alignment"):
            (output / "aligned_ligand.sdf").write_bytes(self.option(command, "--edited-sdf").read_bytes())
            (output / "alignment_report.json").write_text(json.dumps({"accepted": True, "method": "anchored_rigid_alignment_no_torsions", "torsion_optimization_runs": 0}))
        elif stage.startswith("rtmscore"):
            output.write_text(json.dumps({"ranking": [{"path": str(self.option(command, "--ligand")), "score": 20.0 + step}, {"path": command[command.index("--ligand") + 2], "score": 30.0}]}))
        return "{}"

    def test_three_steps_pass_ligand_route_and_atom_ids(self):
        self.products = {1: "CC", 2: "C", 3: "N"}
        result = run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["completed_steps"], 3)
        self.assertEqual(len(self.calls), 18)
        for step in (2, 3):
            calls = {stage: command for actual, stage, command in self.calls if actual == step}
            self.assertEqual(self.option(calls["pose_evolution"], "--ligand"), self.output / f"step_{step-1:03d}" / "final_ligand.sdf")
            self.assertEqual(self.option(calls["route_preparation"], "--original-sdf"), self.output / f"step_{step-1:03d}" / "final_ligand.sdf")
            self.assertEqual(self.option(calls["synthesis_route_editing"], "--route"), self.output / f"step_{step:03d}" / "route_prepared" / "route_0000.json")
            self.assertEqual(self.option(calls["synthesis_route_editing"], "--state-file"), self.output / f"step_{step-1:03d}" / "route_edit" / "next_state.json")
            self.assertEqual(self.option(calls["pose_alignment"], "--original-sdf"), self.output / f"step_{step-1:03d}" / "final_ligand.sdf")
            self.assertEqual(self.option(calls["rtmscore"], "--reference-ligand"), self.ligand)
        self.assertEqual(json.loads((self.output / "final_atom_state.json").read_text())["iteration"], 3)
        self.assertEqual(Chem.MolToSmiles(next(iter(Chem.SDMolSupplier(str(self.output / "final_ligand.sdf"))))), "N")

    def test_rejected_step_keeps_last_good_output(self):
        self.reject_at_step = 2
        result = run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)
        self.assertEqual(result["status"], "stopped_early")
        self.assertEqual(result["completed_steps"], 1)
        self.assertEqual(result["stopped_at_step"], 2)
        self.assertEqual(result["stop_reason"], "rejected_no_valid_reaction")
        self.assertEqual((self.output / "final_ligand.sdf").read_bytes(), (self.output / "step_001" / "final_ligand.sdf").read_bytes())
        self.assertEqual(len([item for item in self.calls if item[0] == 2]), 4)

    def test_revisited_molecule_stops_without_overwriting(self):
        self.args.steps = 3
        result = run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)
        self.assertEqual(result["status"], "stopped_early")
        self.assertEqual(result["completed_steps"], 2)
        self.assertEqual(result["stop_reason"], "revisited_molecule")
        self.assertEqual(result["steps"][2]["status"], "rejected_revisited_molecule")
        self.assertEqual(json.loads((self.output / "final_atom_state.json").read_text())["iteration"], 2)

    def test_second_step_failure_keeps_prior_files(self):
        self.fail_at_step = 2
        with self.assertRaisesRegex(RuntimeError, "Simulated second-step failure"):
            run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)
        report = json.loads((self.output / "inference_summary.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["failed_step"], 2)
        self.assertEqual(report["completed_steps"], 1)
        self.assertTrue((self.output / "final_ligand.sdf").exists())

    def test_validation_and_check_only(self):
        self.args.check_only = True
        report = run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)
        self.assertTrue(report["ready"])
        self.assertEqual(report["requested_steps"], 3)
        self.assertFalse(self.output.exists())
        self.args.check_only = False
        self.args.steps = 0
        with self.assertRaisesRegex(ValueError, "requires"):
            run_multistep_pipeline(self.args, self.project, runner=self.mock_runner)

    def test_symmetric_molecule_with_same_atom_order(self):
        first = Chem.MolFromSmiles("CC")
        second = Chem.MolFromSmiles("CC")
        self.assertEqual(unique_mapping(first, second), [0, 1])

    def test_atom_state_checks(self):
        molecule = Chem.MolFromSmiles("CCO")
        initial = load_atom_state(None, molecule)
        self.assertEqual(initial["atom_ids"], [0, 1, 2])
        path = self.root / "state.json"
        payload = {"atom_ids": [4, 7, 11], "next_atom_id": 12, "iteration": 2, "ligand_smiles": "CCO"}
        path.write_text(json.dumps(payload))
        self.assertEqual(load_atom_state(path, molecule), {"atom_ids": [4, 7, 11], "next_atom_id": 12, "iteration": 2})
        for changes in ({"atom_ids": [4, 4, 11]}, {"next_atom_id": 11}, {"ligand_smiles": "CO"}):
            bad = dict(payload)
            bad.update(changes)
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                load_atom_state(path, molecule)


if __name__ == "__main__":
    unittest.main()
