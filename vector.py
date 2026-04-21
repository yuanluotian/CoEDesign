import numpy as np
import subprocess
import os
from tqdm import tqdm
from rdkit import Chem
from joblib import Parallel, delayed

def safe_generate_mol_with_conformation(smi, pose_path, i):
    cmd = "obabel -:'{smi}' -osdf -O {save_file} --gen3d".format(smi=smi, save_file=os.path.join(pose_path, "reference_{}.sdf".format(i)))
    # os.system(cmd)
    subprocess.run(cmd, shell=True, capture_output=True, text=True)


class References:
    def __init__(self):
        self.library = []

    @classmethod
    def load_csv(cls, csv_path, pose_path):
        rs = cls()
        lines = open(csv_path, "r").read().splitlines()
        lines = lines[1:]
        smis = [line.split(",")[0] for line in lines]
        Parallel(n_jobs=16, backend="multiprocessing")(delayed(safe_generate_mol_with_conformation)(smi, pose_path, i) for i, smi in tqdm(enumerate(smis), total=len(smis), desc="obabel generates reference conformations"))
        for i, line in enumerate(lines):
            if os.path.exists(os.path.join(pose_path, "reference_{}.sdf".format(i))):
                smi, site = line.split(",")
                site = tuple(map(int, site.split()))
                _d = {
                    "index": len(rs.library),
                    "smiles": smi,
                    "site": site,
                    "n visit": 0,
                    "obabel pose path": os.path.join(pose_path, "reference_{}.sdf".format(i)),
                }
                rs.library.append(_d)
        return rs
    
    def __str__(self, ):
        return "{} reference molecules".format(len(self.library))

    def __repr__(self, ):
        return self.__str__()
    
    def __len__(self, ):
        return len(self.library)

    def sample(self, _n):
        _indexs = np.arange(len(self))
        np.random.shuffle(_indexs)
        __indexs = _indexs[:_n]
        return [self.library[__i] for __i in __indexs]

class QueueDict:
    def __init__(self, max_len=50000):
        self._dict = {}
        self.length = 0
        self.max_len = max_len

    def append(self, k, v): # v: (score, path)
        if self.length>=self.max_len:
            _k = min(self._dict.values(), key=lambda x: self._dict[x][0])
            self._dict.pop(_k)
            self.length = self.length-1
        self._dict[k] = v
        self.length += 1

    def __getitem__(self, _k):
        if _k in self._dict: return self._dict[_k]
        return None
    
    def reset(self, ):
        self._dict = {}
        self.length = 0

    def to_train_data(self, ):
        smis, scores = [], []
        for smi, (score, path) in self._dict.items():
            smis.append(smi)
            scores.append(score)
        return smis, scores
    
class Evolution:
    def __init__(self, reference):
        self.trace = {}
        self.length = 0
        self.reference = reference
        self.ongoing_step = None

    def __len__(self, ):
        return self.length
    
    def last_step(self, ):
        if self.length==0: return None
        else: return self.trace[self.length-1]

    def append_step(self, _step):
        self.trace[self.length] = _step
        self.length += 1

    def reset_buffer(self, ):
        self.ongoing_step = None


class OptimizationStep:
    def __init__(self):
        self.source = {}
        self.target = {}
        self.optimization = {
            "site": [],
        }

    @classmethod
    def init_from_reference(cls, reference):
        _step = cls()

        _step.source['smiles'] = reference['smiles']
        _step.source['pose path'] = reference['obabel pose path']
        _step.optimization['site'] = reference['site']

        return _step

    @classmethod
    def init_from_last_step(cls, _step):
        __step = cls()

        __step.source['smiles'] = _step.target['smiles']
        __step.source['pose path'] = _step.target['pose path']
        
        return __step
    