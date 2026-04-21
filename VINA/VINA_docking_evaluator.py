import json
import os
import sys
sys.path.append("/home/luotian/HelixSyn_v2/VINA")
sys.path.append("/home/luotian/HelixSyn_v2/utils/docking_pipeline")

from docking_http_interface.dock_parallel import parallel_dock

def VINA_docking_func(
        smiles_list, 
        protein_file_path, 
        protein_pocket_info, 
        num_cores, 
        save_docked_file_path,
    ):
    # dock_results = parallel_dock(protein_file_path, smiles_list, pocket_number=None,
    #                     user_defined=protein_pocket_info[-3:]+protein_pocket_info[:3], cpu_cores=num_cores, compute_aff=False) 

    dock_results = parallel_dock(protein_file_path, smiles_list, pocket_number=None,
                        user_defined=protein_pocket_info[-3:]+protein_pocket_info[:3], cpu_cores=1, compute_aff=False) 
    
    result_list = []

    for _item in dock_results:
        if 'modes' in _item:
            save_docked_dir = os.path.join(save_docked_file_path, os.path.basename(os.path.split(_item['modes']['1']['docked_file'])[0]))
            result_list.append({
                "score": _item['modes']['1']['docking_score'],
                "dir": save_docked_dir
            })
            os.system('mv {} {}'.format(os.path.dirname(_item['modes']['1']['docked_file']), save_docked_dir))
        else:
            result_list.append(
                {
                    "score": None,
                    "dir": None
                }
            )
    return result_list

if __name__=="__main__":
    import argparse
    import pickle as pkl

    def save_pickle(data, path):
        with open(path, "wb") as f:
            pkl.dump(data, f)
        
    def load_pickle(path):
        with open(path, "rb") as f:
            data = pkl.load(f)
        return data
    
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input")
    parser.add_argument("-o", "--output")
    opt = parser.parse_args()

    inp = load_pickle(opt.input)

    save_pickle(VINA_docking_func(**inp), opt.output)

    # print(VINA_docking_func(['CCCC', 'COC'], "/home/luotian/HelixSyn/targets/4zyi/protein.pdb", [11.54,7.62,14.36,23.0,23.0,23.0], 32, "/home/luotian/HelixSyn/tmp"))



 