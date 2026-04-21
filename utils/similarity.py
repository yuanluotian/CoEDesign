import os
import faiss
import numpy as np
from tqdm import tqdm
from rdkit import Chem
from joblib import Parallel, delayed
from rdkit.Chem import rdFingerprintGenerator

from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

import logging
logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# with open("/root/paddlejob/workspace/env_run/luotian/HelixSyn/data/BBs/0728_building_blocks", "r") as f:
#     BBs = f.read().splitlines()

# print(len(BBs))

# BB_index = faiss.read_index("/root/paddlejob/workspace/env_run/luotian/HelixSyn/data/BBs/0728_building_blocks.index")

gen6 = rdFingerprintGenerator.GetMorganGenerator(radius=6, fpSize=1024) 
gen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024) 

FP_DIM=2048

def smi_to_fp(smi):
    mol = Chem.MolFromSmiles(smi)
    _fp2 = gen2.GetFingerprint(mol)
    _onbits2 = list(_fp2.GetOnBits())
    _arr2 = np.zeros(_fp2.GetNumBits(), dtype=np.bool_)
    _arr2[_onbits2] = 1
    _fp6 = gen6.GetFingerprint(mol)
    _onbits6 = list(_fp6.GetOnBits())
    _arr6 = np.zeros(_fp6.GetNumBits(), dtype=np.bool_)
    _arr6[_onbits6] = 1
    return np.concatenate([_arr2,_arr6])

def mol_to_fp(mol):
    _fp2 = gen2.GetFingerprint(mol)
    _onbits2 = list(_fp2.GetOnBits())
    _arr2 = np.zeros(_fp2.GetNumBits(), dtype=np.bool_)
    _arr2[_onbits2] = 1
    _fp6 = gen6.GetFingerprint(mol)
    _onbits6 = list(_fp6.GetOnBits())
    _arr6 = np.zeros(_fp6.GetNumBits(), dtype=np.bool_)
    _arr6[_onbits6] = 1
    return np.concatenate([_arr2,_arr6])

def prepare_similarity_matrix(smis, index_file, debug=False):
    if os.path.isfile(index_file):
        if debug: logger.info("Read cache from {}".format(index_file))
        _index = faiss.read_index(index_file)
    else:
        _index = faiss.IndexFlatIP(4096)
        if debug: 
            logger.info("Preprocessing similarity matrix, saved at {}".format(index_file))
            _fps = Parallel(n_jobs=48, backend="multiprocessing")(delayed(smi_to_fp)(smi) for smi in tqdm(smis, total=len(smis), desc="Preprocess similarity matrix"))
        else:
            _fps = Parallel(n_jobs=48, backend="multiprocessing")(delayed(smi_to_fp)(smi) for smi in smis)
        _index.add(np.array(_fps).astype("float32"))
        faiss.write_index(_index, index_file)
    return _index

def top_k_similarity(_smis, _index, smis=[], mols=[], k=None):
    if smis:
        _fps = np.array([smi_to_fp(smi) for smi in smis]).astype("float32")
    else:
        _fps = np.array([mol_to_fp(mol) for mol in mols]).astype("float32")

    _dists, _ids = _index.search(_fps, k)
    return [[_smis[i] for i in l] for l in _ids], _ids, _dists