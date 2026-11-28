import copy
import unittest

import numpy as np
from rdkit import Chem

from route_editing.editor import edit_synthesis_route
from route_editing.reaction_editor import edit_reaction_route, load_route, route_from_molecule


class ReactionRouteTests(unittest.TestCase):
    def setUp(self):
        molecule = Chem.MolFromSmiles("CCO")
        self.library = [{
            "name": "ether_formation_example",
            "operation": "extension",
            "smiles": "C",
            "forward_template": "[O;H1:1].[C;H4:2]>>[O:1]-[C:2]",
            "provenance": "synthetic_unit_test_only",
        }]
        self.state = {
            "sample_id": "synthetic_route_test",
            "iteration": 0,
            "receptor": {"path": "example.pdb"},
            "ligand": {"mol": molecule, "atoms": ["C", "C", "O"]},
            "pose_xyz": np.array([[0., 0., 0.], [1.5, 0., 0.], [2.1, 1.2, 0.]], dtype=np.float32),
            "atom_ids": [20, 21, 22],
            "next_atom_id": 23,
            "synthesis_route": route_from_molecule(molecule).to_dict(),
            "branch_library": self.library,
        }
        self.head = {
            "site_logits": np.array([[-5., -4., 5.]], dtype=np.float32),
            "direction_logits": np.array([[-2., 4., -3.]], dtype=np.float32),
            "fragment_vector": np.zeros((1, 2048), dtype=np.float32),
        }

    def test_route_from_molecule_index_and_chemistry(self):
        route = route_from_molecule(self.state["ligand"]["mol"])
        self.assertEqual(Chem.MolToSmiles(route.get_root_mol()), "CCO")
        route.validate_topology(validate_atom_map=True)
        self.assertEqual([int(atom.GetProp("ORIG_ATOM_IDX")) for atom in route.get_root_mol().GetAtoms()], [0, 1, 2])

    def test_extension_produces_real_reaction_and_route(self):
        result = edit_reaction_route(self.state, self.head)
        self.assertIsNotNone(result)
        self.assertEqual(result["smiles"], "CCOC")
        self.assertEqual(result["action"], "extension")
        self.assertEqual(result["site_atom_id"], 22)
        self.assertEqual(len(result["atom_mapping"]), 3)
        self.assertEqual(set(result["atom_ids"]), {20, 21, 22, 23})
        self.assertTrue(result["route_validation"]["is_valid"])
        route = load_route(result["synthesis_route"])
        route.validate_topology(validate_atom_map=True)
        self.assertEqual(len(list(route.iter_rxn_nodes())), 1)
        self.assertEqual(len(route.nodes), 4)
        for src, target in result["atom_mapping"]:
            self.assertEqual(self.state["atom_ids"][src], result["atom_ids"][target])

    def test_state_is_unchanged(self):
        original = self.state["synthesis_route"]["nodes"]
        edit_reaction_route(self.state, self.head)
        self.assertEqual(self.state["synthesis_route"]["nodes"], original)

    def test_missing_route_requires_explicit_bootstrap(self):
        state = dict(self.state)
        state["synthesis_route"] = None
        with self.assertRaisesRegex(ValueError, "No synthesis route"):
            edit_reaction_route(state, self.head)
        state["allow_single_molecule_route"] = True
        self.assertIsNotNone(edit_reaction_route(state, self.head))

    def test_mismatched_source_route_rejected(self):
        state = dict(self.state)
        state["synthesis_route"] = route_from_molecule(Chem.MolFromSmiles("CCN")).to_dict()
        with self.assertRaisesRegex(ValueError, "different molecules"):
            edit_reaction_route(state, self.head)

    def test_protected_site_skipped(self):
        result = edit_reaction_route(self.state, self.head, constraints={"protected_atom_ids": [22]})
        self.assertIsNone(result)

    def test_protected_subgraph_preserved(self):
        result = edit_reaction_route(self.state, self.head, constraints={"protected_atom_ids": [20]})
        self.assertIsNotNone(result)

    def test_missing_branch_rejected(self):
        state = dict(self.state)
        state["branch_library"] = []
        self.assertIsNone(edit_reaction_route(state, self.head))

    def test_nonreacting_template_rejected(self):
        state = dict(self.state)
        branch = dict(self.library[0])
        branch["forward_template"] = "[N;H1:1].[C:2]>>[N:1]-[C:2]"
        state["branch_library"] = [branch]
        self.assertIsNone(edit_reaction_route(state, self.head))

    def test_scan_fallback_does_not_claim_strict_guidance(self):
        prediction = copy.deepcopy(self.head)
        prediction["direction_logits"] = np.asarray([[5., 4., -2.]])
        self.assertIsNone(edit_reaction_route(self.state, prediction, mode="reaction"))
        result = edit_reaction_route(self.state, prediction, mode="reaction_scan")
        self.assertIsNotNone(result)
        self.assertEqual(result["selection_mode"], "reaction_scan")
        self.assertEqual(result["direction_rank"], 1)

    def test_original_synthesis_interface(self):
        result = edit_synthesis_route(self.state, None, self.head, mode="reaction")
        self.assertEqual(result["smiles"], "CCOC")

    def test_branch_library_extraction_from_real_route(self):
        from route_editing.library import extract_reaction_branches
        result = edit_reaction_route(self.state, self.head)
        route = load_route(result["synthesis_route"])
        library = extract_reaction_branches(route, "created_by_real_reaction.json")
        self.assertEqual(len(library), 4)
        extensions = [item for item in library if item["operation"] == "extension"]
        self.assertEqual(len(extensions), 2)
        self.assertTrue(all(item["forward_template"] for item in extensions))

    def test_removal_on_existing_synthesis_route(self):
        extended = edit_reaction_route(self.state, self.head)
        extended["branch_library"] = []
        head = {
            "site_logits": np.asarray([[0., 5., 0., 0.]]),
            "direction_logits": np.asarray([[5., -2., -3.]]),
            "fragment_vector": np.zeros((1, 2048)),
        }
        result = edit_reaction_route(extended, head)
        self.assertIsNotNone(result)
        self.assertEqual(result["action"], "removal")
        self.assertEqual(result["smiles"], "CCO")
        self.assertTrue(result["route_validation"]["is_valid"])

    def test_replacement_on_existing_synthesis_route(self):
        extended = edit_reaction_route(self.state, self.head)
        extended["branch_library"] = [{"smiles": "CO", "operation": "replacement"}]
        head = {
            "site_logits": np.asarray([[5., 0., 0., 0.]]),
            "direction_logits": np.asarray([[-3., -2., 5.]]),
            "fragment_vector": np.zeros((1, 2048)),
        }
        result = edit_reaction_route(extended, head, constraints={"min_surviving_fraction": 0.2})
        self.assertIsNotNone(result)
        self.assertEqual(result["action"], "replacement")
        self.assertEqual(result["smiles"], "COC")
        self.assertTrue(result["route_validation"]["is_valid"])




if __name__ == "__main__":
    unittest.main()
