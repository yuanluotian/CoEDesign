from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem

from models.rtmscore_features import ligand_graph, protein_graph


class MultiHeadAttentionLayer(nn.Module):
    def __init__(self, num_input_feats, num_output_feats, num_heads, using_bias=False, update_edge_feats=True):
        super().__init__()
        self.num_output_feats = num_output_feats
        self.num_heads = num_heads
        self.update_edge_feats = update_edge_feats
        self.Q = nn.Linear(num_input_feats, num_output_feats * num_heads, bias=using_bias)
        self.K = nn.Linear(num_input_feats, num_output_feats * num_heads, bias=using_bias)
        self.V = nn.Linear(num_input_feats, num_output_feats * num_heads, bias=using_bias)
        self.edge_feats_projection = nn.Linear(num_input_feats, num_output_feats * num_heads, bias=using_bias)

    def forward(self, graph, node_feats, edge_feats):
        source, target = graph.source, graph.target
        n = node_feats.shape[0]
        q = self.Q(node_feats).view(n, self.num_heads, self.num_output_feats)
        k = self.K(node_feats).view(n, self.num_heads, self.num_output_feats)
        v = self.V(node_feats).view(n, self.num_heads, self.num_output_feats)
        projection = self.edge_feats_projection(edge_feats).view(-1, self.num_heads, self.num_output_feats)
        edge_score = ((k[source] * q[target]) / np.sqrt(self.num_output_feats)).clamp(-5.0, 5.0) * projection
        scalar = torch.exp(edge_score.sum(-1, keepdim=True).clamp(-5.0, 5.0))
        weighted = torch.zeros_like(v)
        weights = scalar.new_zeros((n, self.num_heads, 1))
        weighted.index_add_(0, target, v[source] * scalar)
        weights.index_add_(0, target, scalar)
        return weighted / (weights + 1e-6), edge_score if self.update_edge_feats else None


class GraphTransformerModule(nn.Module):
    def __init__(self, num_hidden_channels, activ_fn=None, residual=True, num_attention_heads=4,
                 norm_to_apply='batch', dropout_rate=0.15, num_layers=6):
        super().__init__()
        self.residual = residual
        self.dropout_rate = dropout_rate
        self.apply_layer_norm = 'layer' in norm_to_apply.lower()
        if self.apply_layer_norm:
            self.layer_norm1_node_feats = nn.LayerNorm(num_hidden_channels)
            self.layer_norm1_edge_feats = nn.LayerNorm(num_hidden_channels)
        else:
            self.batch_norm1_node_feats = nn.BatchNorm1d(num_hidden_channels)
            self.batch_norm1_edge_feats = nn.BatchNorm1d(num_hidden_channels)
        self.mha_module = MultiHeadAttentionLayer(num_hidden_channels, num_hidden_channels // num_attention_heads,
                                                  num_attention_heads, update_edge_feats=True)
        self.O_node_feats = nn.Linear(num_hidden_channels, num_hidden_channels)
        self.O_edge_feats = nn.Linear(num_hidden_channels, num_hidden_channels)
        self.node_feats_MLP = nn.ModuleList([
            nn.Linear(num_hidden_channels, num_hidden_channels * 2, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(num_hidden_channels * 2, num_hidden_channels, bias=False),
        ])
        if self.apply_layer_norm:
            self.layer_norm2_node_feats = nn.LayerNorm(num_hidden_channels)
            self.layer_norm2_edge_feats = nn.LayerNorm(num_hidden_channels)
        else:
            self.batch_norm2_node_feats = nn.BatchNorm1d(num_hidden_channels)
            self.batch_norm2_edge_feats = nn.BatchNorm1d(num_hidden_channels)
        self.edge_feats_MLP = nn.ModuleList([
            nn.Linear(num_hidden_channels, num_hidden_channels * 2, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(num_hidden_channels * 2, num_hidden_channels, bias=False),
        ])

    def forward(self, graph, node_feats, edge_feats):
        node_initial, edge_initial = node_feats, edge_feats
        if self.apply_layer_norm:
            node_feats = self.layer_norm1_node_feats(node_feats)
            edge_feats = self.layer_norm1_edge_feats(edge_feats)
        else:
            node_feats = self.batch_norm1_node_feats(node_feats)
            edge_feats = self.batch_norm1_edge_feats(edge_feats)
        node_result, edge_result = self.mha_module(graph, node_feats, edge_feats)
        node_feats = self.O_node_feats(F.dropout(node_result.reshape(node_result.shape[0], -1), p=self.dropout_rate, training=self.training))
        edge_feats = self.O_edge_feats(F.dropout(edge_result.reshape(edge_result.shape[0], -1), p=self.dropout_rate, training=self.training))
        if self.residual:
            node_feats = node_initial + node_feats
            edge_feats = edge_initial + edge_feats
        node_initial, edge_initial = node_feats, edge_feats
        if self.apply_layer_norm:
            node_feats = self.layer_norm2_node_feats(node_feats)
            edge_feats = self.layer_norm2_edge_feats(edge_feats)
        else:
            node_feats = self.batch_norm2_node_feats(node_feats)
            edge_feats = self.batch_norm2_edge_feats(edge_feats)
        for layer in self.node_feats_MLP:
            node_feats = layer(node_feats)
        for layer in self.edge_feats_MLP:
            edge_feats = layer(edge_feats)
        if self.residual:
            node_feats = node_initial + node_feats
            edge_feats = edge_initial + edge_feats
        return node_feats, edge_feats


class FinalGraphTransformerModule(nn.Module):
    def __init__(self, num_hidden_channels, activ_fn=None, residual=True, num_attention_heads=4,
                 norm_to_apply='batch', dropout_rate=0.15, num_layers=6):
        super().__init__()
        self.residual = residual
        self.dropout_rate = dropout_rate
        self.apply_layer_norm = 'layer' in norm_to_apply.lower()
        if self.apply_layer_norm:
            self.layer_norm1_node_feats = nn.LayerNorm(num_hidden_channels)
            self.layer_norm1_edge_feats = nn.LayerNorm(num_hidden_channels)
        else:
            self.batch_norm1_node_feats = nn.BatchNorm1d(num_hidden_channels)
            self.batch_norm1_edge_feats = nn.BatchNorm1d(num_hidden_channels)
        self.mha_module = MultiHeadAttentionLayer(num_hidden_channels, num_hidden_channels // num_attention_heads,
                                                  num_attention_heads, update_edge_feats=False)
        self.O_node_feats = nn.Linear(num_hidden_channels, num_hidden_channels)
        self.node_feats_MLP = nn.ModuleList([
            nn.Linear(num_hidden_channels, num_hidden_channels * 2, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(num_hidden_channels * 2, num_hidden_channels, bias=False),
        ])
        if self.apply_layer_norm:
            self.layer_norm2_node_feats = nn.LayerNorm(num_hidden_channels)
        else:
            self.batch_norm2_node_feats = nn.BatchNorm1d(num_hidden_channels)

    def forward(self, graph, node_feats, edge_feats):
        initial = node_feats
        if self.apply_layer_norm:
            node_feats = self.layer_norm1_node_feats(node_feats)
            edge_feats = self.layer_norm1_edge_feats(edge_feats)
        else:
            node_feats = self.batch_norm1_node_feats(node_feats)
            edge_feats = self.batch_norm1_edge_feats(edge_feats)
        value, _ = self.mha_module(graph, node_feats, edge_feats)
        node_feats = self.O_node_feats(F.dropout(value.reshape(value.shape[0], -1), p=self.dropout_rate, training=self.training))
        if self.residual:
            node_feats = initial + node_feats
        initial = node_feats
        if self.apply_layer_norm:
            node_feats = self.layer_norm2_node_feats(node_feats)
        else:
            node_feats = self.batch_norm2_node_feats(node_feats)
        for layer in self.node_feats_MLP:
            node_feats = layer(node_feats)
        return initial + node_feats if self.residual else node_feats


class DGLGraphTransformer(nn.Module):
    def __init__(self, in_channels, edge_features, num_hidden_channels, num_attention_heads=4,
                 norm_to_apply='batch', dropout_rate=0.15, num_layers=6):
        super().__init__()
        self.node_encoder = nn.Linear(in_channels, num_hidden_channels)
        self.edge_encoder = nn.Linear(edge_features, num_hidden_channels)
        block = [GraphTransformerModule(num_hidden_channels, num_attention_heads=num_attention_heads,
                                        norm_to_apply=norm_to_apply, dropout_rate=dropout_rate)
                 for _ in range(num_layers - 1)]
        block.append(FinalGraphTransformerModule(num_hidden_channels, num_attention_heads=num_attention_heads,
                                                 norm_to_apply=norm_to_apply, dropout_rate=dropout_rate))
        self.gt_block = nn.ModuleList(block)

    def forward(self, graph):
        nodes = self.node_encoder(graph.nodes)
        edges = self.edge_encoder(graph.edges)
        for module in self.gt_block[:-1]:
            nodes, edges = module(graph, nodes, edges)
        return self.gt_block[-1](graph, nodes, edges)


class RTMScore(nn.Module):
    def __init__(self, ligand_dim=128, protein_dim=128, n_gaussians=10, ligand_layers=6, protein_layers=6,
                 dropout_rate=0.15):
        super().__init__()
        if ligand_dim != protein_dim:
            raise ValueError('Original RTMScore requires equal hidden dimensions for ligand and protein')
        self.lig_model = DGLGraphTransformer(41, 10, ligand_dim, num_layers=ligand_layers, dropout_rate=dropout_rate)
        self.prot_model = DGLGraphTransformer(41, 5, protein_dim, num_layers=protein_layers, dropout_rate=dropout_rate)
        self.MLP = nn.Sequential(nn.Linear(protein_dim * 2, protein_dim), nn.BatchNorm1d(protein_dim),
                                 nn.ELU(), nn.Dropout(dropout_rate))
        self.z_pi = nn.Linear(protein_dim, n_gaussians)
        self.z_sigma = nn.Linear(protein_dim, n_gaussians)
        self.z_mu = nn.Linear(protein_dim, n_gaussians)
        self.atom_types = nn.Linear(protein_dim, 17)
        self.bond_types = nn.Linear(protein_dim * 2, 4)

    def forward(self, protein, ligand, dist_threshold=5.0):
        lig_repr = self.lig_model(ligand)
        prot_repr = self.prot_model(protein)
        pairs = torch.cat([
            lig_repr[:, None, :].expand(-1, prot_repr.shape[0], -1),
            prot_repr[None, :, :].expand(lig_repr.shape[0], -1, -1),
        ], dim=-1).reshape(-1, lig_repr.shape[-1] * 2)
        hidden = self.MLP(pairs)
        pi = F.softmax(self.z_pi(hidden), dim=-1)
        sigma = F.elu(self.z_sigma(hidden)) + 1.1
        mu = F.elu(self.z_mu(hidden)) + 1.0
        pocket_xyz = protein.positions.reshape(-1, 3)
        valid = torch.isfinite(pocket_xyz).all(dim=-1)
        ligand_xyz = ligand.positions.double()
        atom_dist = torch.cdist(ligand_xyz, pocket_xyz[valid].double())
        mapping = torch.arange(pocket_xyz.shape[0], device=pocket_xyz.device)[valid] // 24
        residue_dist = atom_dist.new_full((ligand_xyz.shape[0], protein.positions.shape[0]), torch.inf)
        for i in range(protein.positions.shape[0]):
            index = torch.where(mapping == i)[0]
            if index.numel():
                residue_dist[:, i] = atom_dist[:, index].min(dim=1).values
        distance = residue_dist.reshape(-1, 1)
        prob = torch.distributions.Normal(mu, sigma).log_prob(distance.to(mu.dtype)).add(pi.clamp_min(1e-30).log()).exp().sum(dim=-1)
        prob = prob.masked_fill(distance.flatten() > dist_threshold, 0.0)
        return prob.sum()


def _checkpoint_state(checkpoint_path):
    try:
        object_ = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    except TypeError:
        object_ = torch.load(checkpoint_path, map_location='cpu')
    if not isinstance(object_, dict):
        raise ValueError('RTMScore checkpoint must be a state dict or a dictionary containing model_state_dict')
    state = object_.get('model_state_dict', object_.get('state_dict', object_))
    if not isinstance(state, dict):
        raise ValueError('RTMScore checkpoint has no usable model weights')
    if all(key.startswith('module.') for key in state):
        state = {key[len('module.'):]: value for key, value in state.items()}
    return state


def load_rtmscore(checkpoint_path, device='cpu'):
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f'RTMScore checkpoint not found: {path}')
    state = _checkpoint_state(path)
    needed = ('lig_model.node_encoder.weight', 'prot_model.node_encoder.weight', 'z_pi.weight')
    missing = [key for key in needed if key not in state]
    if missing:
        raise ValueError(f'Checkpoint is not a supported RTMScore model. Missing: {missing}')
    ligand_dim = int(state['lig_model.node_encoder.weight'].shape[0])
    protein_dim = int(state['prot_model.node_encoder.weight'].shape[0])
    gaussian_count = int(state['z_pi.weight'].shape[0])
    def layers(prefix):
        indices = {int(parts[0]) for key in state if key.startswith(prefix) for parts in [key[len(prefix):].split('.')]
                   if parts[0].isdigit()}
        return max(indices) + 1 if indices else 0
    n_lig = layers('lig_model.gt_block.')
    n_prot = layers('prot_model.gt_block.')
    if min(n_lig, n_prot) <= 0:
        raise ValueError('Checkpoint does not contain graph-transformer layers')
    model = RTMScore(ligand_dim=ligand_dim, protein_dim=protein_dim, n_gaussians=gaussian_count,
                     ligand_layers=n_lig, protein_layers=n_prot)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    return model


class RTMScoreScorer:
    def __init__(self, checkpoint_path, device='cpu', pocket_cutoff=10.0, dist_threshold=5.0, reference_ligand=None):
        self.model = load_rtmscore(checkpoint_path, device=device)
        self.device = torch.device(device)
        self.pocket_cutoff = float(pocket_cutoff)
        self.dist_threshold = float(dist_threshold)
        self.reference_ligand = reference_ligand
        self._cache = {}

    def _receptor_path(self, receptor):
        if isinstance(receptor, (str, Path)):
            return str(receptor)
        if isinstance(receptor, dict):
            for key in ('protein_path', 'pdb_path', 'path'):
                if receptor.get(key):
                    return str(receptor[key])
        raise ValueError('Receptor must be a protein PDB path or a dictionary with protein_path')

    @staticmethod
    def _molecule(ligand, xyz=None):
        mol = ligand.get('mol') if isinstance(ligand, dict) else ligand
        if isinstance(mol, (str, Path)):
            mol = Chem.MolFromMolFile(str(mol), removeHs=True)
        if mol is None:
            raise ValueError('A valid RDKit ligand or ligand SDF is required')
        mol = Chem.RemoveHs(Chem.Mol(mol), sanitize=False)
        if mol.GetNumConformers() == 0:
            raise ValueError('Ligand needs a 3D conformer')
        if xyz is not None:
            xyz = np.asarray(xyz, dtype=np.float64)
            if xyz.shape != (mol.GetNumAtoms(), 3):
                raise ValueError('Ligand position shape does not match atom count')
            conformer = mol.GetConformer()
            for i, position in enumerate(xyz):
                conformer.SetAtomPosition(i, position.tolist())
        return mol

    @torch.inference_mode()
    def __call__(self, receptor, ligand, coordinates=None):
        protein_path = self._receptor_path(receptor)
        molecule = self._molecule(ligand, coordinates)
        if self.reference_ligand is None:
            reference_xyz = molecule.GetConformer().GetPositions()
        else:
            ref = self._molecule(self.reference_ligand)
            reference_xyz = ref.GetConformer().GetPositions()
        cache_key = (str(Path(protein_path).resolve()), reference_xyz.tobytes(), self.pocket_cutoff)
        if cache_key not in self._cache:
            self._cache[cache_key] = protein_graph(protein_path, reference_xyz, pocket_cutoff=self.pocket_cutoff).to(self.device)
        protein = self._cache[cache_key]
        ligand_data = ligand_graph(molecule).to(self.device)
        score = self.model(protein, ligand_data, dist_threshold=self.dist_threshold)
        number = float(score.detach().cpu().item())
        if not np.isfinite(number):
            raise ValueError('RTMScore produced a non-finite prediction')
        return number
