import numpy as np

from models.guidance import predict_modification
from pose.alignment import align_binding_pose
from pose.evolution import evolve_binding_pose
from pose.validation import validate_binding_pose
from route_editing.editor import edit_synthesis_route


class Step:
    def __init__(self, module_modes=None, *, pose_model=None, pose_graph_builder=None, pose_config=None, pose_device="cpu", validation_scorer=None, validation_threshold=None, sampling_steps=20, guidance_model=None, guidance_feature_provider=None):
        self.module_modes = {
            "pose_evolution": "diffdock",
            "modification_guidance": "neural",
            "synthesis_route_editing": "reaction",
            "pose_alignment": "differential_evolution",
        }
        if module_modes:
            unknown = set(module_modes) - set(self.module_modes)
            if unknown:
                raise ValueError(f"Unknown module modes: {sorted(unknown)}")
            self.module_modes.update(module_modes)
        allowed_modes = {
            "pose_evolution": {"diffdock"},
            "modification_guidance": {"neural"},
            "synthesis_route_editing": {"reaction", "reaction_scan", "reaction_sample"},
            "pose_alignment": {"differential_evolution"},
        }
        for name, mode in self.module_modes.items():
            if mode not in allowed_modes[name]:
                raise ValueError(f"Invalid {name} mode: {mode}")
        self.pose_model = pose_model
        self.pose_graph_builder = pose_graph_builder
        self.pose_config = pose_config
        self.pose_device = pose_device
        self.validation_scorer = validation_scorer
        self.validation_threshold = validation_threshold
        self.sampling_steps = sampling_steps
        self.guidance_model = guidance_model
        self.guidance_feature_provider = guidance_feature_provider

    @staticmethod
    def ligand_atoms(ligand):
        if isinstance(ligand, dict) and "atoms" in ligand:
            return list(ligand["atoms"])
        molecule = ligand.get("mol") if isinstance(ligand, dict) else ligand
        if molecule is None:
            raise ValueError("Ligand must provide atoms or an RDKit molecule")
        return [atom.GetSymbol() for atom in molecule.GetAtoms()]

    @staticmethod
    def validate_coordinates(coordinates, atom_count):
        array = np.asarray(coordinates)
        if array.shape != (atom_count, 3) or not np.isfinite(array).all():
            raise ValueError(f"Expected finite coordinates with shape ({atom_count}, 3)")

    @staticmethod
    def validate_mapping(source_ids, target_ids, mapping):
        source_indices = [source_index for source_index, _ in mapping]
        target_indices = [target_index for _, target_index in mapping]
        if len(set(source_indices)) != len(source_indices):
            raise ValueError("Duplicated source atoms in mapping")
        if len(set(target_indices)) != len(target_indices):
            raise ValueError("Duplicated target atoms in mapping")
        for source_index, target_index in mapping:
            if not (0 <= source_index < len(source_ids) and 0 <= target_index < len(target_ids)):
                raise ValueError("Mapping references an invalid atom index")
            if source_ids[source_index] != target_ids[target_index]:
                raise ValueError("Mapped atom identities do not match")

    def run(self, state, *, constraints=None, seed=42):
        source_ids = list(state["atom_ids"])
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("State has duplicate atom IDs")
        if len(source_ids) != len(self.ligand_atoms(state["ligand"])):
            raise ValueError("State atoms and atom IDs are inconsistent")
        self.validate_coordinates(state["pose_xyz"], len(source_ids))

        graph = None
        if self.module_modes["pose_evolution"] == "diffdock":
            if not callable(self.pose_graph_builder):
                raise ValueError("DiffDock-L mode requires a pose_graph_builder(state) function")
            graph = self.pose_graph_builder(state)
        pose_evolution = evolve_binding_pose(
            state,
            mode=self.module_modes["pose_evolution"],
            seed=seed,
            model=self.pose_model,
            graph=graph,
            config=self.pose_config,
            device=self.pose_device,
            sampling_steps=self.sampling_steps,
        )
        self.validate_coordinates(pose_evolution["pose_xyz"], len(source_ids))
        if pose_evolution["atom_ids"] != source_ids:
            raise ValueError("Pose evolution changed the atom ordering")

        atom_features = None
        if self.module_modes["modification_guidance"] == "neural":
            if not callable(self.guidance_feature_provider):
                raise ValueError("Neural guidance requires a Uni-Mol feature provider")
            atom_features = self.guidance_feature_provider(state, pose_evolution)
        modification_guidance = predict_modification(
            state,
            pose_evolution,
            mode=self.module_modes["modification_guidance"],
            seed=seed + 1,
            model=self.guidance_model,
            atom_features=atom_features,
        )
        if modification_guidance["atom_ids"] != source_ids:
            raise ValueError("Modification guidance changed the atom ordering")
        expected_shapes = {
            "site_logits": (1, len(source_ids)),
            "direction_logits": (1, 3),
            "fragment_vector": (1, 2048),
        }
        for name, shape in expected_shapes.items():
            values = np.asarray(modification_guidance[name])
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {name}: expected finite values with shape {shape}")

        synthesis_editing = edit_synthesis_route(
            state,
            pose_evolution,
            modification_guidance,
            constraints=constraints,
            mode=self.module_modes["synthesis_route_editing"],
            seed=seed + 2,
        )
        if synthesis_editing is None:
            return {"status": "rejected", "state": state, "reason": "No valid synthesis edit"}

        target_ids = list(synthesis_editing["atom_ids"])
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("Synthesis editing returned duplicate atom IDs")
        if len(target_ids) != len(self.ligand_atoms(synthesis_editing["ligand"])):
            raise ValueError("Edited molecule atom count is inconsistent")
        if isinstance(synthesis_editing["synthesis_route"], dict) and "root_atoms" in synthesis_editing["synthesis_route"]:
            if synthesis_editing["synthesis_route"]["root_atoms"] != self.ligand_atoms(synthesis_editing["ligand"]):
                raise ValueError("Synthesis route root differs from edited molecule")
        self.validate_mapping(source_ids, target_ids, synthesis_editing["atom_mapping"])

        protected_ids = set((constraints or {}).get("protected_atom_ids", []))
        source_elements = dict(zip(source_ids, self.ligand_atoms(state["ligand"])))
        target_elements = dict(zip(target_ids, self.ligand_atoms(synthesis_editing["ligand"])))
        for atom_id in protected_ids & source_elements.keys():
            if target_elements.get(atom_id) != source_elements[atom_id]:
                raise ValueError("Protected atom was altered")

        pose_alignment = align_binding_pose(
            pose_evolution,
            synthesis_editing,
            mode=self.module_modes["pose_alignment"],
            seed=seed + 3,
            source_molecule=(state["ligand"].get("mol") if isinstance(state["ligand"], dict) else state["ligand"]),
            reference_pose_xyz=pose_evolution["pose_xyz"],
            receptor=state.get("receptor"),
        )
        if not pose_alignment["accepted"]:
            return {
                "status": "rejected",
                "state": state,
                "reason": pose_alignment.get("reason", "Pose alignment rejected"),
            }
        self.validate_coordinates(pose_alignment["pose_xyz"], len(target_ids))
        pose_validation = validate_binding_pose(
            pose_alignment,
            receptor=state["receptor"],
            ligand=synthesis_editing["ligand"],
            scorer=self.validation_scorer,
            threshold=self.validation_threshold,
        )
        if not pose_validation["accepted"]:
            return {
                "status": "rejected",
                "state": state,
                "reason": pose_validation["reason"],
                "pose_alignment": pose_alignment,
                "pose_validation": pose_validation,
            }
        pose_alignment["rtmscore"] = pose_validation["rtmscore"]
        pose_alignment["validation_status"] = pose_validation["validation_status"]

        next_ligand = synthesis_editing["ligand"]
        if pose_alignment.get("molecule") is not None:
            if isinstance(next_ligand, dict):
                next_ligand = {**next_ligand, "mol": pose_alignment["molecule"]}
            else:
                next_ligand = pose_alignment["molecule"]
        next_state = {
            "sample_id": state["sample_id"],
            "iteration": state["iteration"] + 1,
            "receptor": state["receptor"],
            "ligand": next_ligand,
            "atom_ids": target_ids,
            "next_atom_id": synthesis_editing["next_atom_id"],
            "pose_xyz": pose_alignment["pose_xyz"],
            "synthesis_route": synthesis_editing["synthesis_route"],
        }
        for carried_key in ("branch_library", "allow_single_molecule_route", "route_origin"):
            if carried_key in state:
                next_state[carried_key] = state[carried_key]
        return {
            "status": "accepted",
            "state": next_state,
            "pose_evolution": pose_evolution,
            "modification_guidance": modification_guidance,
            "synthesis_route_editing": synthesis_editing,
            "pose_alignment": pose_alignment,
            "pose_validation": pose_validation,
        }
