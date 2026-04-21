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

def VINA_dock_func(
        smiles_list, 
        protein_file_path, 
        protein_pocket_info, 
        num_cores, 
        save_docked_file_path,
        log_file
    ):
        seed = random.randint(1, 1000000)
        inp = {
            "smiles_list": smiles_list,
            "protein_file_path": protein_file_path,
            "protein_pocket_info": protein_pocket_info,
            "num_cores": num_cores,
            "save_docked_file_path": save_docked_file_path
        }
        _file = os.path.join("/home/luotian/HelixSyn_v2/VINA", "{}.pkl".format(seed))
        save_pickle(inp, _file)
        cmd = "bash /home/luotian/HelixSyn_v2/VINA/VINA_dock.sh {} {}".format(_file, _file)
        subprocess.run(cmd, shell=True, text=True, stdout=open(log_file, "a"), stderr=subprocess.STDOUT)
        results = load_pickle(_file)
        os.remove(_file)
        return results

def batch_VINA_dock_func(
        smiles_list,
        protein_file_path_list,
        protein_pocket_info_list,
        num_cores,
        save_docked_file_path,
        log_file):
    
    
    map_dict = {}
    for i, (smiles, protein_file_path, protein_pocket_info) in enumerate(zip(smiles_list, protein_file_path_list, protein_pocket_info_list)):
        if (protein_file_path, tuple(protein_pocket_info)) not in map_dict:
            map_dict[(protein_file_path, tuple(protein_pocket_info))] = []
        map_dict[(protein_file_path, tuple(protein_pocket_info))].append((i, smiles))
    _results = []
    for (protein_file_path, protein_pocket_info), _smiles_list in map_dict.items():
        _results.append(VINA_dock_func([x[1] for x in _smiles_list], protein_file_path, list(protein_pocket_info), num_cores, save_docked_file_path, log_file))
    results = [None for _ in smiles_list]
    for _result, _list in zip(_results, map_dict.values()):
        for r, x in zip(_result, _list):
            results[x[0]] = r
    return results

if __name__=="__main__":
    # batch_VINA_dock_func(
    #     ["CCCCCCC", "CCCCC", "COC"],
    #     ["/home/luotian/HelixSyn/targets/4zyi/protein.pdb", "/home/luotian/HelixSyn/targets/4zyi/protein.pdb", "/home/luotian/HelixSyn/targets/4zyi/protein.pdb"],
    #     [(11.54,7.62,14.36,23.0,23.0,23.0), (11.54,7.62,14.36,23.0,23.0,23.0), (11.54,7.62,14.36,23.0,23.0,23.0)],
    #     3,
    #     "/home/luotian/HelixSyn_v2/VINA"
    # )

    ret = batch_VINA_dock_func(
        ["O=C(N)C1=CN(CCO2)C(C3=C2C=CC=C3)=N1", "O=C(N)C1=CN(CCO2)C(C3=C2C=CC(C#CC(C)(C)O)=C3)=N1"],
        ["/home/luotian/data/CoeDesign/tmp/nik.pdb", "/home/luotian/data/CoeDesign/tmp/nik.pdb"],
        [(42.349,19.185,-2.421,23.0,23.0,23.0), (42.349,19.185,-2.421,23.0,23.0,23.0)],
        24,
        "/home/luotian/MD/FEP_example",
        log_file="/home/luotian/MD/FEP_example/vina.log"
    )

    save_pickle(ret, "/home/luotian/MD/FEP_example/VINA_1217.pkl")