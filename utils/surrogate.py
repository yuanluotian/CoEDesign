import torch
import numpy as np
import torch.nn as nn
from torch.optim import Adam
from sklearn.ensemble import RandomForestRegressor

from utils.similarity import smi_to_fp, FP_DIM
from utils.tools import to_numpy, to_tensor, get_grad, weight_init

class ValueNet(nn.Module):
    def __init__(self, n_layers, fp_dim, latent_dim, device) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.fp_dim = fp_dim
        self.latent_dim = latent_dim
        self.device = device
        self.params = nn.ModuleDict()
        self.params['fc0'] = nn.Linear(fp_dim, latent_dim)
        for i in range(self.n_layers-1):
            self.params['layer_{}'.format(i)] = nn.Linear(latent_dim, latent_dim)
        self.params['layer_{}'.format(self.n_layers-1)] = nn.Linear(latent_dim, 1)
        self.params['relu'] = nn.ReLU()
        # self.params['softmax'] = nn.Softmax(dim=1)

    def forward(self, fps):
        x = self.params['fc0'](fps)
        for i in range(self.n_layers):
            x = self.params['relu'](x)
            x = self.params['layer_{}'.format(i)](x)
        # x = self.params['softmax'](x)
        return x.squeeze(dim=-1)
    
class SurrogateModel(object):
    def __init__(self, device, batch_size):
        self.debug = False
        self.random_forest = RandomForestRegressor()
        self.random_forest.fit([smi_to_fp("C")], [0])
        self.value_network = ValueNet(n_layers=2, fp_dim=FP_DIM, latent_dim=FP_DIM, device=device).double().to(device)
        self.device = device
        self.mae = nn.L1Loss(reduction="mean")
        self.optim = Adam(self.value_network.parameters(), lr=0.001) 
        self.flag = False
        self.batch_size = batch_size

    def train(self, smiles_list, values):
        fps = [smi_to_fp(smi) for smi in smiles_list]
        self.random_forest.fit(fps, values)
        self.value_network.apply(weight_init)
        _loss = []
        fp_tensor = to_tensor(np.array(fps), torch.device(self.device))
        value_tensor = to_tensor(np.array(values), torch.device(self.device))
        for i in range(200):
            self.value_network.zero_grad()
            preds = self.value_network(fp_tensor)
            loss = self.mae(preds, value_tensor)        
            loss.backward()
            _grad = get_grad(self.value_network)
            self.optim.step()
            _loss.append(to_numpy(loss).item())
        self.flag = True
        return np.average(_loss), _loss[-1]

    def predict(self, smiles_list):
        # assert self.flag
        fps = [smi_to_fp(smi) for smi in smiles_list]
        rf_preds = self.random_forest.predict(fps)
        with torch.no_grad():
            nn_preds = to_numpy(self.value_network(to_tensor(np.array(fps), torch.device(self.device))))
        return rf_preds, nn_preds.tolist()
    
    def estimate(self, smiles_list, topk):
        _len = len(smiles_list)
        n_bins = _len // self.batch_size + int(_len // self.batch_size * self.batch_size < _len)
        rfs, nns = [], []
        for i in range(n_bins):
            _smiles_list = smiles_list[i*self.batch_size: self.batch_size*(i+1)]
            _rf, _nn = self.predict(_smiles_list)
            rfs.extend(_rf)
            nns.extend(_nn)
        scores = (np.array(rfs) + np.array(nns)).tolist()
        _indexs = (np.arange(len(smiles_list)))
        _indexs = sorted(_indexs, key=lambda x: -scores[x])
        __smiles_list = [smiles_list[i] for i in _indexs[:topk]]
        __score_list = [scores[i] for i in _indexs[:topk]]
        return __smiles_list, __score_list, _indexs[:topk]