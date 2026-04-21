import os
import random
import subprocess
import pickle as pkl

import logging
logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def save_pickle(data, path):
    with open(path, "wb") as f:
        pkl.dump(data, f)
    
def load_pickle(path):
    with open(path, "rb") as f:
        data = pkl.load(f)
    return data

def batch_rtmscore_func(model_pt, lig_list, protein_pdb_path, device, batch_size, num_cores, log_file, tmp_dir, rtmscore_dir, rtmscore_python):
    seed = random.randint(1, 1000000)
    inp = {
        "model_pt": model_pt,
        "lig_list": lig_list,
        "protein_pdb_path": protein_pdb_path,
        "device": 0,
        "batch_size": batch_size,
        "num_cores": num_cores
    }
    _file = os.path.join(tmp_dir, "{}.pkl".format(seed))
    save_pickle(inp, _file)

    cmd = f"cd {rtmscore_dir} && CUDA_VISIBLE_DEVICES={device} {rtmscore_python} rtmscore.py -i {_file} -o {_file} --rtmscore-dir {rtmscore_dir}"
    logger.info(cmd)
    open(log_file, "a").writelines([cmd+"\n"])
    subprocess.run(cmd, shell=True, text=True, stdout=open(log_file, "a"), stderr=subprocess.STDOUT)
    results = load_pickle(_file)
    assert type(results)==list, "rtmscore failed"
    os.remove(_file)
    return results

if __name__=="__main__":
    open("/home/luotian/CoeDesign/tmp/rtmscore.log", "w")
    print(batch_rtmscore_func(
        model_pt="/home/luotian/data/CoeDesign/checkpoints/rtmscore/Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth",
        lig_list=["/home/luotian/CoeDesign/tmp/1a0q_ligand_sdf_rank_0.mol2", "/home/luotian/CoeDesign/tmp/1a1b_ligand_sdf_rank_0.mol2", "/home/luotian/CoeDesign/tmp/1a0t_ligand_sdf_rank_0.mol2"],
        protein_pdb_path="/home/luotian/data/CoeDesign/data/4zyi.pdb",
        device=6,
        batch_size=100,
        num_cores=32,
        log_file="/home/luotian/CoeDesign/tmp/rtmscore.log",
        tmp_dir="/home/luotian/CoeDesign/tmp",
        rtmscore_dir="/home/luotian/CoeDesign/rtmscore",
        rtmscore_python="/home/anaconda3/envs/helixsyn_py39/bin/python",

    ))