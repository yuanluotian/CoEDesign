import re
import torch
import random
import argparse
import numpy as np
from rdkit import Chem
import torch.nn as nn
from torch.autograd import Variable
from rdkit.Chem import AllChem
import pickle as pkl

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def str2ftuple(v):
    if not isinstance(v, str):
        raise TypeError
    return tuple([float(x) for x in v.split(",")])

def str2list(v):
    if not isinstance(v, str):
        raise TypeError
    return [x for x in v.split(",")]

def safe_canonicalize(smi: str):
    try:
        mol = Chem.MolFromSmiles(smi)
        cano_smi = Chem.MolToSmiles(mol)
        if cano_smi==None or cano_smi=="":
            return None
        return cano_smi
    except:
        return None
    
def tokenize(smiles):
    pattern = "(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>>?|\*|\$|\%\([0-9]{3}\)|\%[0-9]{2}|[0-9])"
    regex = re.compile(pattern)
    tokens = [token for token in regex.findall(smiles)]
    # assert smiles == ''.join(tokens), smiles + "\n" + ''.join(tokens)
    return ' '.join(tokens)


def to_tensor(ndarray, device=None, _long=False):
    if type(ndarray)==list:
        ndarray = np.array(ndarray)
    if device!=None:
        if not _long:
            return Variable(torch.from_numpy(ndarray).cuda(device=device).type(torch.cuda.DoubleTensor))
        else:
            return Variable(torch.from_numpy(ndarray).cuda(device=device).type(torch.cuda.LongTensor))
    else:
        if not _long:
            return Variable(torch.from_numpy(ndarray).type(torch.DoubleTensor))
        else:
            return Variable(torch.from_numpy(ndarray).type(torch.LongTensor))

def get_grad(m):
    l = []
    for _, p in m.named_parameters():
        l.append(torch.flatten(p.grad.data))
    return to_numpy(torch.mean(torch.cat(l))).item()

def to_numpy(d):
    return d.detach().cpu().data.numpy().astype(np.float64)

def weight_init(m):
    if isinstance(m, nn.Linear):
        # nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0)
        nn.init.normal_(m.weight, mean=0, std=0.01)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Embedding):
        nn.init.kaiming_normal_(m.weight, mode='fan_out')

def generate_mol_conformer(mol):
    ps = AllChem.ETKDGv2()
    failures, id = 0, -1
    while failures < 3 and id == -1:
        if failures > 0:
            print(f'rdkit coords could not be generated. trying again {failures}.')
        id = AllChem.EmbedMolecule(mol, ps)
        failures += 1
    if id == -1:
        print('rdkit coords could not be generated without using random coords. using random coords now.')
        ps.useRandomCoords = True
        AllChem.EmbedMolecule(mol, ps)
        AllChem.MMFFOptimizeMolecule(mol, confId=0)
        return True
    #else:
    #    AllChem.MMFFOptimizeMolecule(mol, confId=0)
    return False


def save_pickle(data, path):
    with open(path, "wb") as f:
        pkl.dump(data, f)
    
def load_pickle(path):
    with open(path, "rb") as f:
        data = pkl.load(f)
    return data

def read_sdf(sdf_file):
    supp = Chem.SDMolSupplier(sdf_file)
    mol = [mol for mol in supp if mol][0]
    return mol

def write_sdf(mol, path):
    w = Chem.SDWriter(path)
    w.write(mol)
    w.close()

def flatten_list(l_l):
    _l, _i = [], []
    for l in l_l:
        indexs = []
        for x in l:
            indexs.append(len(_l))
            _l.append(x)
        _i.append(indexs)
    return _l, _i

def fold_list(_l, _i):
    l_l = []
    for indexs in _i:
        l = []
        for i in indexs:
            l.append(_l[i])
        l_l.append(l)
    return l_l