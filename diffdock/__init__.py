import os
import subprocess
import pickle as pkl
from multiprocessing import Pool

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

def diffdock_inference_subp_run(content):
    device, ckpt, protein_file, inp_pkl, ret_dir, inference_steps, log_file, n_confs, diffdock_dir, diffdock_python = content
    cmd = "cd {diffdock_dir} && {diffdock_python} inference_diffdock.py --device {device} --diffdock-checkpoint {ckpt} --protein-file {protein_file} --inp-pkl {inp_pkl} --ret-dir {ret_dir} --inference-steps {inference_steps} --n-confs {n_confs}".format(
        diffdock_dir=diffdock_dir, diffdock_python=diffdock_python, device=device, ckpt=ckpt, protein_file=protein_file, inp_pkl=inp_pkl, ret_dir=ret_dir, inference_steps=inference_steps, n_confs=n_confs
    )
    logger.info(cmd)
    open(log_file, "a").writelines([cmd+"\n"])
    r = subprocess.run(cmd, shell=True, text=True, stdout=open(log_file, "a"), stderr=subprocess.STDOUT)
    # print(r.stdout.strip())
    # print(r.stderr.strip())

def inference_diffdock_trajectroy(protein_file, ligand_files, ret_dir, diffdock_ckpt, log_file, inference_step, num_process, device, n_confs, diffdock_dir, diffdock_python):
    assert num_process<=len(ligand_files)

    _N = len(ligand_files)//num_process
    if _N * num_process<len(ligand_files): _N+=1
    assert _N * num_process >= len(ligand_files)

    inp_pkls = []
    for i in range(num_process):
        _ligand_files = ligand_files[_N*i: _N*i +_N]
        complex_name_list = [os.path.split(x)[1].replace(".", "_") for x in _ligand_files]
        ligand_description_list = _ligand_files
        inp_pkls.append(os.path.join(ret_dir, "{}.pkl".format(i)))
        save_pickle((complex_name_list, ligand_description_list), os.path.join(ret_dir, "{}.pkl".format(i)))

    content_list = [
        (device, diffdock_ckpt, protein_file, inp_pkls[i], ret_dir, inference_step, log_file, n_confs, diffdock_dir, diffdock_python) for i in range(num_process)
    ]

    with Pool(num_process) as pool:
        for _ in pool.imap(diffdock_inference_subp_run, content_list):
            pass

    for i in range(num_process):
        os.system("rm {} -f".format(os.path.join(ret_dir, "{}.pkl".format(i))))

    ret = []

    for lig_file in ligand_files:
        sdf_file = os.path.join(ret_dir, os.path.split(lig_file)[1].replace(".", "_") + "_rank_0.sdf")
        if os.path.exists(sdf_file):
            ret.append({
                "sdf": os.path.join(ret_dir, os.path.split(lig_file)[1].replace(".", "_") + "_rank_0.sdf"),
                "trajectory": os.path.join(ret_dir, os.path.split(lig_file)[1].replace(".", "_") + "_rank_0_trajectory.pkl"),
                "feature": os.path.join(ret_dir, os.path.split(lig_file)[1].replace(".", "_") + "_rank_0_features.pt"),
            })
        else:
            ret.append({
                "sdf": None,
                "trajectory": None,
                "feature": None
            })
    return ret

    

def diffdock_inference(protein_file, ligand_files, ret_dir, diffdock_ckpt, log_file, inference_steps=[25], num_process=1, device=0, n_confs=10):
    assert len(inference_steps)==num_process
    inp_pkls = []
    for i in range(num_process):
        complex_name_list = [os.path.split(x)[1].replace(".", "_")+"_{}".format(i) for x in ligand_files]
        ligand_description_list = ligand_files
        inp_pkls.append(os.path.join(ret_dir, "{}.pkl".format(i)))
        save_pickle((complex_name_list, ligand_description_list), os.path.join(ret_dir, "{}.pkl".format(i)))


    content_list = [
        (device, diffdock_ckpt, protein_file, inp_pkls[i], ret_dir, inference_steps[i], log_file, n_confs) for i in range(num_process)
    ]
    with Pool(num_process) as pool:
        for _ in pool.imap(diffdock_inference_subp_run, content_list):
            pass

    for i in range(num_process):
        os.system("rm {} -f".format(os.path.join(ret_dir, "{}.pkl".format(i))))
    #         if inner_output[0] is not None:
    #             txn_write.put(f"{i}".encode("ascii"), inner_output[0])
    #             i+=1
    #         elif inner_output[0] is None:
    #             failed_num[inner_output[1]]+=1

# diffdock_inference_subp_run(
#     0, 
#     "/home/luotian/data/HelixSyn/diffdock", 
#     "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb",
#     "/home/luotian/HelixSyn_v2/tmp/1110.pkl",
#     "/home/luotian/HelixSyn_v2/tmp",
#     20
#     )

if __name__=="__main__":

    open("/home/luotian/CoeDesign/tmp/diffdock.log", "w")

    # diffdock_inference("/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb", [
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf", 
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a0t/1a0t_ligand.sdf",
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a1b/1a1b_ligand.sdf"],
    #     "/home/luotian/HelixSyn_v2/tmp",
    #     "/home/luotian/data/HelixSyn/diffdock",
    #     "/home/luotian/HelixSyn_v2/tmp/diffdock.log"
    #     )
    
    ret = inference_diffdock_trajectroy(
        protein_file="/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb",
        ligand_files=["/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf", 
            "/home/luotian/data/pdbbind_2020_crystal_docking/1a0t/1a0t_ligand.sdf",
            "/home/luotian/data/pdbbind_2020_crystal_docking/1a1b/1a1b_ligand.sdf",
        ],
        ret_dir="/home/luotian/CoeDesign/tmp",
        diffdock_ckpt="/home/luotian/data/HelixSyn/diffdock",
        log_file="/home/luotian/CoeDesign/tmp/diffdock.log",
        inference_step=25,
        num_process=1,
        device=6,
        n_confs=10,
        diffdock_dir="/home/luotian/CoeDesign/diffdock",
        diffdock_python="/home/anaconda3/envs/diffdock/bin/python"
    )

    print(ret)