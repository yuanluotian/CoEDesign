import os
import sys
import json
import lmdb
import numpy as np
from rdkit import Chem
import subprocess
import pickle as pkl
from tqdm import tqdm
from copy import deepcopy
from rdkit.Chem import AllChem
from joblib import Parallel, delayed
import pickle

import logging
logging.basicConfig(level = logging.INFO,format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

sys.path.append("/home/luotian/CoeDesign")


# from unimol.processor import Processor
from processor import Processor

def save_pickle(data, path):
    with open(path, "wb") as f:
        pkl.dump(data, f)
        
def load_pickle(path):
    with open(path, "rb") as f:
        data = pkl.load(f)
        return data
    
preprocessor = Processor.build_processors(
    'batch_one2one', 8, 10, False, use_current_ligand_conf=True, num_conf_0=1,
)

def create_grid_file(lig_file, tmp_dir):
    sdf_file = lig_file
    supp = Chem.SDMolSupplier(sdf_file)
    mols = [mol for mol in supp if mol]
    centers = []
    _lims0, _lims1 = [], []

    for mol in mols:
        conf = mol.GetConformer()
        pos = conf.GetPositions()
        centers.append(np.mean(pos, axis=0))
        _lims0.append(np.max(pos, axis=0))
        _lims1.append(np.min(pos, axis=0))
    if not centers:
        return
    _center = np.mean(np.array(centers), axis=0)
    _x, _y, _z = _center
    __lim0 = np.max(_lims0, axis=0)
    __lim1 = np.min(_lims1, axis=0)
    box_size = np.max(np.array(
        [np.abs(__lim0-_center), np.abs(__lim1-_center)]
    ), axis=0)
    x_box_size, y_box_size, z_box_size = box_size
    x_box_size, y_box_size, z_box_size = round(x_box_size+2), round(y_box_size+2), round(z_box_size+2)
    x_box_size = max(x_box_size, 20)
    y_box_size = max(y_box_size, 20)
    z_box_size = max(z_box_size, 20)
    x_box_size = min(x_box_size, 25)
    y_box_size = min(y_box_size, 25)
    z_box_size = min(z_box_size, 25)
    # box_size = max(round(box_size+0.6), 20)
    # print(x_box_size, y_box_size, z_box_size)
    # print(_center)
    # print(__lim0)
    # print(__lim1)
    _d = {
        "center_x": _x,
        "center_y": _y,
        "center_z": _z,
        "size_x": x_box_size,
        "size_y": y_box_size,
        "size_z": z_box_size
    }
    grid_file = os.path.join(tmp_dir, os.path.split(lig_file)[1].replace(".sdf", "_grid.json"))
    with open(grid_file, 'w') as f:
        json.dump(_d, f)
    return grid_file
    
def read_sdf(sdf_file):
    supp = Chem.SDMolSupplier(sdf_file)
    mol = [mol for mol in supp if mol][0]
    return mol

def write_sdf(mol, path):
    w = Chem.SDWriter(path)
    w.write(mol)
    w.close()

def parser(lig_file, pkt_file, tmp_dir):
    try:
        grid_file = create_grid_file(lig_file, tmp_dir)
        patoms, pcoords, residues, side, config = preprocessor.extract_pocket(pkt_file, grid_file)
        mol = read_sdf(lig_file)

        latoms = [a.GetSymbol() for a in mol.GetAtoms() if a.GetSymbol()!='H']
        holo_mol = mol
        holo_coordinates = [mol.GetConformer().GetPositions().astype(np.float32)]
        mol_list = [mol]
        coordinate_list = [mol.GetConformer().GetPositions().astype(np.float32)]
        if len(latoms)<=0: raise
        if len(latoms)>1020: raise
        if len(patoms)<=0: raise
        if len(patoms)>1020: raise

        return pkl.dumps(
            {
                "task": 1,
                "atoms": latoms,
                "coordinates": coordinate_list,
                "mol_list": mol_list,
                "pocket_atoms": patoms,
                "pocket_coordinates": pcoords,
                "side": side,
                "residue": residues,
                "config": config,
                "holo_coordinates": holo_coordinates,
                "holo_mol": holo_mol,
                "holo_pocket_coordinates": pcoords,
                "smi": Chem.MolToSmiles(mol),
                "pocket": pkt_file,
                "edit_site": np.array([0]), # with mask
                "edit_site_mask": np.array([0]), # with mask
                "edit_direction": np.array([0]), # no mask
                "edit_frag": np.array([0])
            },
            protocol=-1,
        ), True
    except:
        return pkl.dumps(
            {
                "task": 1,
                "atoms": ["C"],
                "coordinates": [np.array([[0,0,0]])],
                "mol_list": [Chem.MolFromSmiles("C")],
                "pocket_atoms": ['C', 'O', 'N', 'H'],
                "pocket_coordinates": [np.array([[0,0,0], [0,0,0], [0,0,0], [0,0,0]])],
                "side": [0,0,0,0],
                "residue": [],
                "config": {'center_x': 0, 'center_y': 0, 'center_z': 0, 'size_x': 20, 'size_y': 20, 'size_z': 20},
                "holo_coordinates": [np.array([[0,0,0]])],
                "holo_mol": Chem.MolFromSmiles("C"),
                "holo_pocket_coordinates": [np.array([[0,0,0], [0,0,0], [0,0,0], [0,0,0]])],
                "smi": 'C',
                "pocket": "/home/luotian/data/CoeDesign/data/4zyi.pdb",
                "edit_site": np.array([0]), # with mask
                "edit_site_mask": np.array([0]), # with mask
                "edit_direction": np.array([0]), # no mask
                "edit_frag": np.array([0])
            },
            protocol=-1,
        ), False
    
def generate_conformer(mol):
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
    
def pose_align(        
        unimol_dir,
        unimol_python,
        unimol_log_file,
        tmp_dir,
        mols,
        num_cores,
        unimol_model_path,
        unimol_mol_dict_path,
        device):
    
    dump_list, flags = [], []
    for mol in mols:
        try:
            mol = Chem.RemoveHs(mol)
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
            generate_conformer(mol)
            atoms = [a.GetSymbol() for a in mol.GetAtoms()]
            coordinates = [mol.GetConformer().GetPositions().astype(np.float32)]
            smi = Chem.MolToSmiles(mol)

            dump_list.append(pickle.dumps({
                "atoms": atoms,
                "coordinates": coordinates,
                "smi": smi,
                "target": coordinates[0]
            }, protocol=-1))
            flags.append(True)
        except:
            mol = Chem.MolFromSmiles("C")
            mol = Chem.RemoveHs(mol)
            atoms = [a.GetSymbol() for a in mol.GetAtoms()]
            coordinates = [np.array([[0., 0., 0.]])]
            smi = Chem.MolToSmiles(mol)

            dump_list.append(pickle.dumps({
                "atoms": atoms,
                "coordinates": coordinates,
                "smi": smi,
                "target": coordinates[0]
            }, protocol=-1))
            flags.append(False)


    input_lmdb = os.path.join(tmp_dir, "test_pose_align.lmdb")
    output_pkl = os.path.join(tmp_dir, "test_pose_align.pkl")

    env_new = lmdb.open(
        input_lmdb,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e9),
    )
    txn_write = env_new.begin(write=True)
    for i, data in enumerate(dump_list):
        txn_write.put(
            f"{i}".encode("ascii"), data
        )
    txn_write.commit()
    env_new.close()

    if not os.path.isfile(os.path.join(tmp_dir, os.path.split(unimol_mol_dict_path)[1])):
        os.system("cp {} {}".format(unimol_mol_dict_path, tmp_dir))

    cmd = "cd {unimol_dir} && {unimol_python} pose_align.py -i {inp_lmdb} -o {oup_pkl} --unimol-dir {_unimol_dir} --tmp-dir {tmp_dir} --model-path {model_path} --device {device}".format(
        unimol_dir=unimol_dir, unimol_python=unimol_python, inp_lmdb=input_lmdb, oup_pkl=output_pkl, _unimol_dir=unimol_dir, tmp_dir=tmp_dir, model_path=unimol_model_path, device=device
    )
    open(unimol_log_file, "a").writelines([cmd+"\n"])
    logger.info(cmd)

    subprocess.run(cmd, shell=True, text=True, stdout=open(unimol_log_file, "a"), stderr=subprocess.STDOUT)

    pred_coords = load_pickle(output_pkl)
    os.system(f"rm -f {output_pkl}")

    ret = []

    ink = 0

    for mol, pred_coord, flag in zip(mols, pred_coords, flags):
        if flag:
            mol = deepcopy(mol)
            print(mol.GetConformer().GetPositions().astype(np.float32))
            pred_coord = pred_coord
            pose = pred_coord[np.array([a.GetIdx()+1 for a in mol.GetAtoms() if a.GetSymbol()!='H'])]
            mol.GetConformer().SetPositions(pose.astype(np.float64))
            print(mol.GetConformer().GetPositions().astype(np.float32))
            write_sdf(mol, "/home/luotian/CoeDesign/tmp/{}.sdf".format(ink))
            ink+=1

            print("*"*100)

            ret.append({
                "mol" : mol,
            })
        else:
            ret.append({
                "mol" : None,
            })
    logger.info("pose align: {} failed out of {}".format(len([x for x in ret if x['mol'] is None]), len(ret)))
    return ret
    

def inference_unimol(
        unimol_dir,
        unimol_python,
        unimol_log_file,
        tmp_dir,
        ligand_file_list,
        protein_file,
        num_cores,
        unimol_model_path,
        unimol_mol_dict_path,
        unimol_pkt_dict_path,
        device
):

    _pkls = Parallel(n_jobs=num_cores, backend="multiprocessing")(delayed(parser)(lig_file, protein_file, tmp_dir) for lig_file in tqdm(ligand_file_list, desc="unimol preprocess"))
    pkls, flags = zip(*_pkls)
    logger.info("unimol preprocess: {} failed out of {}".format(flags.count(False), len(flags)))

    input_lmdb = os.path.join(tmp_dir, "test.lmdb")
    output_pkl = os.path.join(tmp_dir, "test.pkl")

    _env_new = lmdb.open(
        input_lmdb,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(10e9),
    )
    txn_write = _env_new.begin(write=True)
    for i, pkl in enumerate(pkls): txn_write.put(f"{i}".encode("ascii"), pkl)
    txn_write.commit()
    _env_new.close()

    if not os.path.isfile(os.path.join(tmp_dir, os.path.split(unimol_mol_dict_path)[1])):
        os.system("cp {} {}".format(unimol_mol_dict_path, tmp_dir))
    if not os.path.isfile(os.path.join(tmp_dir, os.path.split(unimol_pkt_dict_path)[1])):
        os.system("cp {} {}".format(unimol_pkt_dict_path, tmp_dir))

    cmd = "cd {unimol_dir} && {unimol_python} inference_unimol.py -i {inp_lmdb} -o {oup_pkl} --unimol-dir {_unimol_dir} --tmp-dir {tmp_dir} --model-path {model_path} --device {device}".format(
        unimol_dir=unimol_dir, unimol_python=unimol_python, inp_lmdb=input_lmdb, oup_pkl=output_pkl, _unimol_dir=unimol_dir, tmp_dir=tmp_dir, model_path=unimol_model_path, device=device
    )
    open(unimol_log_file, "a").writelines([cmd+"\n"])
    logger.info(cmd)
    # os.system(cmd)
    subprocess.run(cmd, shell=True, text=True, stdout=open(unimol_log_file, "a"), stderr=subprocess.STDOUT)
    # save_pickle()
    # pass
    direction_logits, site_logits, frag_logits = load_pickle(output_pkl)
    os.system(f"rm -f {output_pkl}")

    # direction: removal, replacement, extension
    # site: 0, 1

    ret = []

    for lig_file, direction_logit, site_logit, frag_logit, flag in zip(ligand_file_list, direction_logits, site_logits, frag_logits, flags):
        if flag:
            mol = read_sdf(lig_file)
            atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol()!='H']
            ret.append({
                "mol" : mol,
                "frag fp logits": frag_logit,
                "direction logits": direction_logit,
                "atom idx2logit": {atom_idx: site_logit[i+1] for i, atom_idx in enumerate(atoms)}
            })
        else:
            ret.append({
                "mol" : None,
            })
    return ret


if __name__ == "__main__":
    # open("/home/luotian/CoeDesign/tmp/unimol.log", "w")
    # inference_unimol(
    #     unimol_dir="/home/luotian/CoeDesign/unimol/unimol",
    #     unimol_python="/home/anaconda3/envs/helixsyn_py39/bin/python",
    #     unimol_log_file = "/home/luotian/CoeDesign/tmp/unimol.log",
    #     tmp_dir="/home/luotian/CoeDesign/tmp",
    #     ligand_file_list=[
    #         "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf",
    #         "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf",
    #         "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf",
    #     ],
    #     protein_file="/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_pocket.pdb",
    #     num_cores=12,
    #     unimol_model_path="/home/luotian/data/CoeDesign/checkpoints/1114_unimol_without_finetune_pair_encoder/checkpoint_best.pt",
    #     unimol_mol_dict_path="/home/luotian/data/CoeDesign/checkpoints/1114_unimol_without_finetune_pair_encoder/dict_mol.txt",
    #     unimol_pkt_dict_path="/home/luotian/data/CoeDesign/checkpoints/1114_unimol_without_finetune_pair_encoder/dict_pkt.txt",
    #     device=6
    # )

    

    # sdf_files = [
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf",
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a0t/1a0t_ligand.sdf",
    #     "/home/luotian/data/pdbbind_2020_crystal_docking/1a1b/1a1b_ligand.sdf"
    # ]
    # dump_list = []
    # for sdf_file in sdf_files:
    #     mol = read_sdf(sdf_file)
    #     mol = Chem.RemoveHs(mol)
    #     N = mol.GetNumAtoms()
    #     mask_idxs = np.random.choice(np.arange(N), replace=False, size=np.random.randint(1, N-3))
    #     conf = mol.GetConformer().GetPositions().astype(np.float32)
    #     masked_conf = deepcopy(conf)
    #     masked_conf[mask_idxs] = np.array([0,0,0])
    #     mol.GetConformer().SetPositions(masked_conf.astype(np.float64))

    #     write_sdf(mol, os.path.join("/home/luotian/CoeDesign/tmp", os.path.split(sdf_file)[1]))

    
    open("/home/luotian/CoeDesign/tmp/pose_align.log", "w")

    pose_align(
        unimol_dir="/home/luotian/CoeDesign/unimol/unimol",
        unimol_python="/home/anaconda3/envs/helixsyn_py39/bin/python",
        unimol_log_file = "/home/luotian/CoeDesign/tmp/pose_align.log",
        tmp_dir="/home/luotian/CoeDesign/tmp",
        mols = [ read_sdf("/home/luotian/CoeDesign/tmp/1a0q_ligand.sdf"), read_sdf("/home/luotian/CoeDesign/tmp/1a0t_ligand.sdf"), read_sdf("/home/luotian/CoeDesign/tmp/1a1b_ligand.sdf") ],
        num_cores=12,
        unimol_model_path="/home/luotian/data/CoeDesign/checkpoints/unimol_conf/drugs_220908.pt",
        unimol_mol_dict_path="/home/luotian/data/CoeDesign/data/unimol_conf_gen_data/dict.txt",
        device=6
    )




