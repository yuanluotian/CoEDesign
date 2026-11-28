import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from training.trajectory_dataset import validate_trajectory


class RouteFixture:
    def __init__(self, molecule):
        self.molecule = molecule

    def get_root_mol(self):
        return self.molecule


class TrajectoryFixture:
    def __init__(self):
        self.states = []
        self.frames = []
        self.transitions = []
        molecules = ["CC", "CCO", "CCN", "CCCl", "CCBr", "CCF"]
        ids = [[1, 2], [1, 2, 3], [1, 2, 4], [1, 2, 5], [1, 2, 6], [1, 2, 7]]
        for step, (smiles, identifiers) in enumerate(zip(molecules, ids)):
            mol = Chem.MolFromSmiles(smiles)
            n = mol.GetNumAtoms()
            self.states.append(SimpleNamespace(route=RouteFixture(mol), n_atoms=n, noise_level=step / 5))
            self.frames.append(SimpleNamespace(
                traj_atom_id=np.asarray(identifiers, dtype=np.int64),
                atomic_num=np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int16),
                atom_idx=np.arange(n, dtype=np.int32),
                coords=np.zeros((n, 3), dtype=np.float32),
            ))
        for index in range(5):
            parent = set(ids[index])
            child = set(ids[index + 1])
            self.transitions.append(SimpleNamespace(
                action=SimpleNamespace(operation="ATTACH", site_traj_atom_ids=[1], selected_branch_uid="b"),
                inverse_action=SimpleNamespace(policy_operation="SWAP", site_traj_atom_ids=[2], selected_branch_uid="b", policy_executable=True),
                atom_transition=SimpleNamespace(
                    surviving_traj_atom_ids=sorted(parent & child),
                    removed_traj_atom_ids=sorted(parent - child),
                    added_traj_atom_ids=sorted(child - parent),
                ),
            ))
        self.length = 5


class InvalidSitePolicyTests(unittest.TestCase):
    def setUp(self):
        self.workdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.workdir.cleanup)
        self.path = Path(self.workdir.name) / "1a4m" / "route_0000" / "traj_0000"
        self.path.mkdir(parents=True)
        (self.path / "trajectory.json").write_text(json.dumps({
            "schema_version": 3,
            "storage_format": "compact_v3",
            "coordinate_encoding": "s0_full_plus_added_atom_deltas",
            "coordinate_dtype": "float32",
            "coordinate_file": "coordinates.npz",
            "trajectory_length": 5,
            "states": [{} for _ in range(6)],
            "transitions": [{} for _ in range(5)],
        }))
        (self.path / "coordinates.npz").write_bytes(b"test stub")

    def test_variable_length_and_removal_target(self):
        fixture = TrajectoryFixture()
        fixture.length = 3
        fixture.states = fixture.states[:4]
        fixture.frames = fixture.frames[:4]
        fixture.transitions = fixture.transitions[:3]
        fixture.transitions[0].inverse_action.policy_operation = "REMOVAL"
        manifest_path = self.path / "trajectory.json"
        manifest = json.loads(manifest_path.read_text())
        manifest.update(trajectory_length=3, states=[{}]*4, transitions=[{}]*3)
        manifest_path.write_text(json.dumps(manifest))
        records, stats = validate_trajectory(self.path, lambda _: fixture)
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["operation_target"], 0)
        self.assertIsNone(records[0]["branch_smiles"])

    def test_strict_mode_still_rejects_invalid_inverse_site(self):
        fixture = TrajectoryFixture()
        fixture.transitions[0].inverse_action.site_traj_atom_ids = [777]
        with self.assertRaisesRegex(ValueError, "Inverse action site not present in child"):
            validate_trajectory(self.path, lambda _: fixture)

    def test_skip_drops_only_invalid_transition_and_audits_it(self):
        fixture = TrajectoryFixture()
        fixture.transitions[0].inverse_action.site_traj_atom_ids = [777]
        errors = []
        records, stats = validate_trajectory(
            self.path, lambda _: fixture, invalid_site_policy="skip", invalid_records=errors,
        )
        self.assertEqual([r["transition_index"] for r in records], [1, 2, 3, 4])
        self.assertEqual(stats["invalid_site_transitions"], 1)
        self.assertEqual(stats["invalid_inverse_site"], 1)
        self.assertEqual(stats["indexed"], 4)
        self.assertEqual(errors[0]["missing_inverse_traj_atom_ids"], [777])
        self.assertEqual(errors[0]["child_traj_atom_ids"], [1, 2, 3])
        self.assertEqual(errors[0]["inverse_operation"], "SWAP")

    def test_skip_reports_forward_inverse_mismatch_once(self):
        fixture = TrajectoryFixture()
        fixture.transitions[0].action.site_traj_atom_ids = [999]
        fixture.transitions[0].inverse_action.site_traj_atom_ids = [777]
        errors = []
        records, stats = validate_trajectory(
            self.path, lambda _: fixture, invalid_site_policy="skip", invalid_records=errors,
        )
        self.assertEqual(len(records), 4)
        self.assertEqual(len(errors), 1)
        self.assertEqual(stats["invalid_site_transitions"], 1)
        self.assertEqual(stats["invalid_forward_site"], 1)
        self.assertEqual(stats["invalid_inverse_site"], 1)

    def test_does_not_skip_broken_atom_correspondence(self):
        fixture = TrajectoryFixture()
        fixture.transitions[0].atom_transition.added_traj_atom_ids = [777]
        with self.assertRaisesRegex(ValueError, "Atom correspondence sets disagree"):
            validate_trajectory(self.path, lambda _: fixture, invalid_site_policy="skip")

    def test_full_valid_trajectory_unaffected(self):
        records, stats = validate_trajectory(
            self.path, lambda _: TrajectoryFixture(), invalid_site_policy="skip",
        )
        self.assertEqual(len(records), 5)
        self.assertEqual(stats.get("invalid_site_transitions", 0), 0)

    def test_invalid_policy_rejected(self):
        with self.assertRaisesRegex(ValueError, "invalid_site_policy"):
            validate_trajectory(self.path, lambda _: TrajectoryFixture(), invalid_site_policy="repair")


if __name__ == "__main__":
    unittest.main()
