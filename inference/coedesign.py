import copy
import json
from pathlib import Path

import numpy as np

from inference.step import Step


class CoEDesign:
    def __init__(self, protein_path, *, module_modes=None, seed=42, pose_model=None, pose_graph_builder=None, pose_config=None, pose_device="cpu", validation_scorer=None, validation_threshold=None, sampling_steps=20, guidance_model=None, guidance_feature_provider=None, branch_library=None, allow_single_molecule_route=False):
        self.protein_path = Path(protein_path)
        if not self.protein_path.is_file():
            raise FileNotFoundError(self.protein_path)
        self.seed = int(seed)
        self.branch_library = branch_library
        self.allow_single_molecule_route = bool(allow_single_molecule_route)
        self.step = Step(
            module_modes=module_modes,
            pose_model=pose_model,
            pose_graph_builder=pose_graph_builder,
            pose_config=pose_config,
            pose_device=pose_device,
            validation_scorer=validation_scorer,
            validation_threshold=validation_threshold,
            sampling_steps=sampling_steps,
            guidance_model=guidance_model,
            guidance_feature_provider=guidance_feature_provider,
        )

    def load_initial_state(self, scenario, ligand_path, route_path, sample_id, seed):
        if ligand_path is None:
            raise ValueError("An initial ligand SDF is required; de novo initialization is not implemented")
        if Path(ligand_path).suffix.lower() in {".sdf", ".sd"}:
            from rdkit import Chem
            supplier = Chem.SDMolSupplier(str(ligand_path), removeHs=False)
            molecule = next((entry for entry in supplier if entry is not None), None)
            if molecule is None:
                raise ValueError(f"Unable to read ligand SDF: {ligand_path}")
            molecule = Chem.RemoveHs(molecule)
            if molecule.GetNumConformers() != 1:
                raise ValueError("SDF ligand must contain one conformer")
            atoms = [atom.GetSymbol() for atom in molecule.GetAtoms()]
            atom_ids = list(range(len(atoms)))
            coordinates = np.asarray(molecule.GetConformer().GetPositions(), dtype=np.float32)
        else:
            raise ValueError("Initial ligand must be a 3D SDF")

        if len(atoms) == 0 or len(atom_ids) != len(atoms) or len(set(atom_ids)) != len(atom_ids):
            raise ValueError("Invalid initial ligand atom identities")
        if any(not isinstance(atom_id, int) or atom_id < 0 for atom_id in atom_ids):
            raise ValueError("Atom IDs must be nonnegative integers")
        Step.validate_coordinates(coordinates, len(atom_ids))

        if route_path is None:
            if not self.allow_single_molecule_route:
                raise ValueError("A synthesis route is required, or explicitly enable allow_single_molecule_route")
            route = None
        else:
            from route_editing.reaction_editor import load_route, route_to_source_mapping
            route = json.loads(Path(route_path).read_text(encoding="utf-8"))
            route_to_source_mapping(load_route(route), molecule)
        if self.branch_library is None:
            branch_library = []
        elif isinstance(self.branch_library, (str, Path)):
            branch_library = json.loads(Path(self.branch_library).read_text(encoding="utf-8"))
        else:
            branch_library = self.branch_library
        state = {
            "sample_id": sample_id,
            "iteration": 0,
            "receptor": {"path": str(self.protein_path)},
            "ligand": {"atoms": atoms, **({"mol": molecule} if molecule is not None else {})},
            "atom_ids": atom_ids,
            "next_atom_id": max(atom_ids) + 1,
            "pose_xyz": coordinates,
            "synthesis_route": route,
            "branch_library": branch_library,
            "allow_single_molecule_route": self.allow_single_molecule_route,
        }
        return state

    def run_from_state(self, state, *, modification_steps=1, constraints=None, seed=None):
        if not isinstance(modification_steps, int) or modification_steps < 1:
            raise ValueError("modification_steps must be a positive integer")
        current_state = copy.deepcopy(state)
        initial_state = copy.deepcopy(current_state)
        history = []
        status = "completed"
        initial_seed = self.seed if seed is None else int(seed)

        for iteration in range(modification_steps):
            step_result = self.step.run(
                current_state,
                constraints=constraints,
                seed=initial_seed + iteration * 4,
            )
            history.append(step_result)
            if step_result["status"] != "accepted":
                status = step_result["status"]
                break
            current_state = step_result["state"]

        return {
            "status": status,
            "initial_state": initial_state,
            "final_state": current_state,
            "history": history,
        }

    def run(self, scenario, *, ligand_path=None, route_path=None, modification_steps=3,
            num_samples=1, constraints=None):
        if not isinstance(num_samples, int) or num_samples < 1:
            raise ValueError("num_samples must be a positive integer")
        if scenario not in {"optimization", "denovo", "patent"}:
            raise ValueError(f"Unknown scenario: {scenario}")
        if scenario == "denovo" and ligand_path is None:
            raise NotImplementedError("De novo initialization is not implemented")
        if scenario == "patent" and constraints is None:
            raise ValueError("Patent overcoming requires constraints")

        results = []
        for index in range(num_samples):
            sample_seed = self.seed + index * 10000
            sample_id = f"{scenario}_{index:04d}"
            state = self.load_initial_state(
                scenario, ligand_path, route_path, sample_id, sample_seed
            )
            result = self.run_from_state(
                state,
                modification_steps=modification_steps,
                constraints=constraints,
                seed=sample_seed,
            )
            result["scenario"] = scenario
            results.append(result)
        return results

    def optimization(self, ligand_path, *, modification_steps=3, num_samples=1, route_path=None):
        return self.run(
            "optimization", ligand_path=ligand_path, route_path=route_path,
            modification_steps=modification_steps, num_samples=num_samples,
        )

    def denovo(self, *, modification_steps=3, num_samples=1):
        return self.run(
            "denovo", modification_steps=modification_steps, num_samples=num_samples
        )

    def patent_overcome(self, ligand_path, *, constraints, modification_steps=3,
                       num_samples=1, route_path=None):
        return self.run(
            "patent", ligand_path=ligand_path, route_path=route_path,
            modification_steps=modification_steps, num_samples=num_samples,
            constraints=constraints,
        )
