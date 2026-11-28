import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GlobalTrajectoryEncoder(nn.Module):
    def __init__(self, sequence_length=5, feature_dim=18, hidden_dim=256):
        super().__init__()
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.network = nn.Sequential(
            nn.LayerNorm(sequence_length * feature_dim),
            nn.Linear(sequence_length * feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, features):
        if features.ndim != 3 or tuple(features.shape[1:]) != (self.sequence_length, self.feature_dim):
            raise ValueError("Invalid global trajectory feature dimensions")
        return self.network(features.flatten(start_dim=1))


class BondTrajectoryEncoder(nn.Module):
    def __init__(self, sequence_length=5, atom_feature_dim=512, hidden_dim=128):
        super().__init__()
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim
        self.torsion_network = nn.Sequential(
            nn.LayerNorm(2 * sequence_length),
            nn.Linear(2 * sequence_length, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.context_network = nn.Linear(2 * atom_feature_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, torsion_updates, bond_context, bond_mask):
        if torsion_updates.ndim != 3 or torsion_updates.shape[1] != self.sequence_length:
            raise ValueError("Invalid torsion trajectory dimensions")
        batch_size, _, bond_count = torsion_updates.shape
        if tuple(bond_context.shape) != (batch_size, bond_count, self.context_network.in_features):
            raise ValueError("Invalid bond context dimensions")
        if tuple(bond_mask.shape) != (batch_size, bond_count):
            raise ValueError("Invalid bond mask dimensions")
        if bond_count == 0:
            return torsion_updates.new_zeros((batch_size, 0, self.hidden_dim))
        updates = torsion_updates.transpose(1, 2)
        periodic_features = torch.cat((torch.sin(updates), torch.cos(updates) - 1), dim=-1)
        embeddings = self.torsion_network(periodic_features) + self.context_network(bond_context)
        return self.output_norm(embeddings) * bond_mask.unsqueeze(-1)


class AtomMotionEncoder(nn.Module):
    def __init__(self, sequence_length=5, hidden_dim=64):
        super().__init__()
        self.sequence_length = sequence_length
        self.network = nn.Sequential(
            nn.LayerNorm(2 * sequence_length - 1),
            nn.Linear(2 * sequence_length - 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, displacements):
        if displacements.ndim != 4 or displacements.shape[1] != self.sequence_length or displacements.shape[-1] != 3:
            raise ValueError("Invalid atom displacement dimensions")
        norms = torch.linalg.vector_norm(displacements, dim=-1)
        if self.sequence_length > 1:
            adjacent = F.cosine_similarity(displacements[:, :-1], displacements[:, 1:], dim=-1, eps=1e-8)
        else:
            adjacent = norms[:, :0]
        features = torch.cat((norms, adjacent), dim=1).transpose(1, 2)
        return self.network(features)


class ModificationGuidanceNetwork(nn.Module):
    direction_labels = ("removal", "extension", "replacement")

    def __init__(
        self,
        atom_feature_dim=512,
        global_feature_dim=18,
        trajectory_steps=5,
        hidden_dim=512,
        global_hidden_dim=256,
        bond_hidden_dim=128,
        motion_hidden_dim=64,
        fragment_dim=2048,
    ):
        super().__init__()
        self.atom_feature_dim = atom_feature_dim
        self.trajectory_steps = trajectory_steps
        self.global_encoder = GlobalTrajectoryEncoder(trajectory_steps, global_feature_dim, global_hidden_dim)
        self.bond_encoder = BondTrajectoryEncoder(trajectory_steps, atom_feature_dim, bond_hidden_dim)
        self.motion_encoder = AtomMotionEncoder(trajectory_steps, motion_hidden_dim)
        total_dim = atom_feature_dim + global_hidden_dim + bond_hidden_dim + motion_hidden_dim + 1
        self.fusion_network = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Linear(total_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, atom_feature_dim),
        )
        self.fusion_gate = nn.Linear(total_dim, atom_feature_dim)
        nn.init.zeros_(self.fusion_gate.weight)
        nn.init.constant_(self.fusion_gate.bias, -2.0)
        self.fusion_norm = nn.LayerNorm(atom_feature_dim)
        self.site_head = nn.Sequential(
            nn.Linear(atom_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.direction_head = nn.Sequential(
            nn.Linear(atom_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.fragment_head = nn.Sequential(
            nn.Linear(atom_feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, fragment_dim),
        )

    def forward(self, atom_features, trajectory_features, atom_mask=None, return_embeddings=False):
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        def floating(key):
            if key not in trajectory_features:
                raise ValueError(f"Missing trajectory feature: {key}")
            value = torch.as_tensor(trajectory_features[key], device=device, dtype=dtype)
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"Non-finite trajectory feature: {key}")
            return value

        def boolean(key):
            if key not in trajectory_features:
                raise ValueError(f"Missing trajectory feature: {key}")
            value = torch.as_tensor(trajectory_features[key], device=device)
            if value.dtype != torch.bool:
                if not bool(((value == 0) | (value == 1)).all()):
                    raise ValueError(f"Invalid boolean feature: {key}")
                value = value.bool()
            return value

        features = torch.as_tensor(atom_features, device=device, dtype=dtype)
        if features.ndim != 3 or features.shape[-1] != self.atom_feature_dim or features.shape[1] < 1:
            raise ValueError("Atom features must have shape [B, N, atom_feature_dim]")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("Atom features must be finite")
        batch_size, atom_count, _ = features.shape
        global_features = floating("global_feature_sequence")
        torsion_updates = floating("torsion_updates")
        displacements = floating("atom_displacements")
        rotation_mask = boolean("rotation_mask")
        bond_mask = boolean("bond_mask")
        trajectory_atom_mask = boolean("atom_mask")

        if atom_mask is None:
            atom_mask = trajectory_atom_mask
        else:
            atom_mask = torch.as_tensor(atom_mask, device=device, dtype=torch.bool)
            if not torch.equal(atom_mask, trajectory_atom_mask):
                raise ValueError("Atom feature mask differs from pose trajectory mask")
        if atom_mask.shape != (batch_size, atom_count) or not bool(atom_mask.any(dim=1).all()):
            raise ValueError("Invalid atom mask dimensions or empty molecule")
        if global_features.shape != (batch_size, self.trajectory_steps, self.global_encoder.feature_dim):
            raise ValueError("Global trajectory shape does not match the network")
        if torsion_updates.ndim != 3 or torsion_updates.shape[:2] != (batch_size, self.trajectory_steps):
            raise ValueError("Invalid torsion update dimensions")
        bond_count = torsion_updates.shape[2]
        if displacements.shape != (batch_size, self.trajectory_steps, atom_count, 3):
            raise ValueError("Invalid atom displacement dimensions")
        if rotation_mask.shape != (batch_size, bond_count, atom_count):
            raise ValueError("Rotation mask does not match atom/bond dimensions")
        if bond_mask.shape != (batch_size, bond_count):
            raise ValueError("Bond mask does not match torsion updates")
        if "rotatable_bond_indices" not in trajectory_features:
            raise ValueError("Missing trajectory feature: rotatable_bond_indices")
        raw_indices = torch.as_tensor(trajectory_features["rotatable_bond_indices"], device=device)
        if raw_indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError("Rotatable bond indices must be integers")
        if raw_indices.shape != (batch_size, bond_count, 2):
            raise ValueError("Invalid rotatable bond index dimensions")
        if bond_count and bool(((raw_indices < 0) | (raw_indices >= atom_count)).logical_and(bond_mask.unsqueeze(-1)).any()):
            raise ValueError("Active rotatable bond references an invalid atom")
        if bool((rotation_mask & ~atom_mask[:, None, :] & bond_mask[:, :, None]).any()):
            raise ValueError("Active torsion mask includes a padded atom")
        indices = raw_indices.long().clamp(0, atom_count - 1)
        if bond_count:
            batch_index = torch.arange(batch_size, device=device).unsqueeze(1)
            first_atoms = features[batch_index, indices[:, :, 0]]
            second_atoms = features[batch_index, indices[:, :, 1]]
            bond_context = torch.cat(((first_atoms + second_atoms) / 2, (first_atoms - second_atoms).abs()), dim=-1)
        else:
            bond_context = features.new_zeros((batch_size, 0, 2 * self.atom_feature_dim))
        global_embedding = self.global_encoder(global_features)
        bond_embeddings = self.bond_encoder(torsion_updates, bond_context, bond_mask)
        motion_embeddings = self.motion_encoder(displacements)
        active_mask = (rotation_mask & bond_mask[:, :, None] & atom_mask[:, None, :]).to(dtype)
        counts = active_mask.sum(dim=1)
        bond_atom_embeddings = torch.einsum("brn,brh->bnh", active_mask, bond_embeddings) / counts.clamp_min(1).unsqueeze(-1)
        count_features = torch.log1p(counts).unsqueeze(-1)
        conditions = torch.cat((
            features,
            global_embedding[:, None, :].expand(-1, atom_count, -1),
            bond_atom_embeddings,
            motion_embeddings,
            count_features,
        ), dim=-1)
        delta = self.fusion_network(conditions)
        gate = torch.sigmoid(self.fusion_gate(conditions))
        fused = self.fusion_norm(features + gate * delta) * atom_mask.unsqueeze(-1)
        site_logits = self.site_head(fused).squeeze(-1).masked_fill(~atom_mask, -1e4)
        pooled = fused.sum(dim=1) / atom_mask.sum(dim=1, keepdim=True)
        result = {
            "site_logits": site_logits,
            "direction_logits": self.direction_head(pooled),
            "fragment_vector": self.fragment_head(pooled),
        }
        if return_embeddings:
            result["pooled_embedding"] = pooled
            result["fused_atom_features"] = fused
            result["global_trajectory_embedding"] = global_embedding
            result["bond_trajectory_embeddings"] = bond_embeddings
            result["atom_motion_embeddings"] = motion_embeddings * atom_mask.unsqueeze(-1)
        return result


def predict_modification(state, pose_evolution, *, mode="neural", seed=42, model=None, atom_features=None):
    coordinates = np.asarray(pose_evolution["pose_xyz"])
    final_coordinates = np.asarray(pose_evolution["trajectory_features"]["final_pose_xyz"])
    if final_coordinates.shape != (1, len(state["atom_ids"]), 3):
        raise ValueError("Invalid final pose feature shape")
    if not np.allclose(final_coordinates[0], coordinates, atol=1e-5, rtol=0):
        raise ValueError("Guidance pose and trajectory are inconsistent")

    if mode == "neural":
        if model is None or atom_features is None:
            raise ValueError("Neural guidance requires a model and Uni-Mol atom features")
        model.eval()
        with torch.inference_mode():
            predictions = model(atom_features, pose_evolution["trajectory_features"])
        site_logits = predictions["site_logits"].detach().cpu().numpy()
        direction_logits = predictions["direction_logits"].detach().cpu().numpy()
        fragment_vector = predictions["fragment_vector"].detach().cpu().numpy()
    else:
        raise ValueError(f"Unsupported modification guidance mode: {mode}")

    return {
        "atom_ids": list(state["atom_ids"]),
        "site_logits": site_logits,
        "direction_logits": direction_logits,
        "fragment_vector": fragment_vector,
    }
