import os
import random
import subprocess
import pickle as pkl

def save_pickle(data, path):
    with open(path, "wb") as f:
        pkl.dump(data, f)
    
def load_pickle(path):
    with open(path, "rb") as f:
        data = pkl.load(f)
    return data

def batch_DTI_func(model_pt, lig_list, protein_pdb_path, device, batch_size, num_cores, log_file):
    seed = random.randint(1, 1000000)
    inp = {
        "model_pt": model_pt,
        "lig_list": lig_list,
        "protein_pdb_path": protein_pdb_path,
        "device": device,
        "batch_size": batch_size,
        "num_cores": num_cores
    }
    _file = os.path.join("/home/luotian/HelixSyn_v2/DTI", "{}.pkl".format(seed))
    save_pickle(inp, _file)
    cmd = "bash /home/luotian/HelixSyn_v2/DTI/RTMScore_DTI.sh {} {}".format(_file, _file)
    subprocess.run(cmd, shell=True, text=True, stdout=open(log_file, "a"), stderr=subprocess.STDOUT)
    results = load_pickle(_file)
    os.remove(_file)
    return results