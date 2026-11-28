import os
import sys
import yaml
import copy
import torch
import random
import numpy as np
from tqdm import tqdm
from functools import partial
from rdkit.Chem import AddHs, RemoveAllHs
from torch_geometric.data import Batch
from torch_geometric.data import Dataset, HeteroData
from torch_geometric.loader import DataLoader
from scipy.spatial.transform import Rotation as R
from argparse import ArgumentParser, Namespace, FileType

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
    parser.add_argument("--device", type=int, default=0) # 0
    parser.add_argument("--diffdock-checkpoint", type=str) # /home/luotian/data/HelixSyn/diffdock
    parser.add_argument("--protein-file", type=str) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument("--inp-pkl", type=str) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument("--ret-dir", type=str) # /home/luotian/HelixSyn_v2/tmp
    parser.add_argument("--inference-steps", type=int, default=20) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument("--n-confs", type=int, default=10) # /home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_protein.pdb
    parser.add_argument("--esm-dir", default="checkpoints/protein_esm")
    opt = parser.parse_args()

    sys.path.append("/home/luotian/CoeDesign/diffdock")

    from diffdock.utils.utils import get_model, crop_beyond
    from diffdock.utils.diffusion_utils import set_time, modify_conformer_batch
    from diffdock.utils.diffusion_utils import t_to_sigma as t_to_sigma_compl, get_t_schedule
    # from inference_utils import InferenceDataset
    from diffdock.datasets.process_mols import read_molecule, get_lig_graph_with_matching, moad_extract_receptor_structure, write_mol_with_coords

    class InferenceDataset(Dataset):
        def __init__(self, complex_names, protein_file, ligand_descriptions, 
                    receptor_radius=30, c_alpha_max_neighbors=None, 
                    remove_hs=False, all_atoms=False, atom_radius=5, atom_max_neighbors=None, knn_only_graph=False):

            super(InferenceDataset, self).__init__()
            self.receptor_radius = receptor_radius
            self.c_alpha_max_neighbors = c_alpha_max_neighbors
            self.remove_hs = remove_hs
            self.all_atoms = all_atoms
            self.atom_radius, self.atom_max_neighbors = atom_radius, atom_max_neighbors
            self.knn_only_graph = knn_only_graph  

            self.protein_file = protein_file
            self.protein_lm_embeddings = torch.load(
                os.path.join(
                    opt.esm_dir,
                    os.path.basename(self.protein_file).replace(
                        ".pdb", "_esm_embeds.pt"
                    )
                ),
                map_location="cpu",
                weights_only=True,
            )
            self.complex_names = complex_names
            self.ligand_descriptions = ligand_descriptions

        def len(self):
            return len(self.complex_names)
        
        def get(self, idx):

            name, protein_file, ligand_description, lm_embedding = \
                self.complex_names[idx], self.protein_file, self.ligand_descriptions[idx], self.protein_lm_embeddings

            # build the pytorch geometric heterogeneous graph
            complex_graph = HeteroData()
            complex_graph['name'] = name

            # parse the ligand, either from file or smile
            try:
                # mol = MolFromSmiles(ligand_description)  # check if it is a smiles or a path

                # if mol is not None:
                #     mol = AddHs(mol)
                #     generate_conformer(mol)
                # else:
                mol = read_molecule(ligand_description, remove_hs=False, sanitize=True)
                if mol is None:
                    raise Exception('RDKit could not read the molecule ', ligand_description)
                # mol.RemoveAllConformers()
                mol = AddHs(mol)
                # generate_conformer(mol)
            except Exception as e:
                print('Failed to read molecule ', ligand_description, ' We are skipping it. The reason is the exception: ', e)
                complex_graph['success'] = False
                return complex_graph
            
            # from rdkit import Chem
            # complex_graph['smiles'] = Chem.MolToSmiles(mol)

            try:
                # parse the receptor from the pdb file
                get_lig_graph_with_matching(mol, complex_graph, popsize=None, maxiter=None, matching=False, keep_original=False,
                                            num_conformers=1, remove_hs=self.remove_hs)
                

                moad_extract_receptor_structure(
                    path=os.path.join(protein_file),
                    complex_graph=complex_graph,
                    neighbor_cutoff=self.receptor_radius,
                    max_neighbors=self.c_alpha_max_neighbors,
                    lm_embeddings=lm_embedding,
                    knn_only_graph=self.knn_only_graph,
                    all_atoms=self.all_atoms,
                    atom_cutoff=self.atom_radius,
                    atom_max_neighbors=self.atom_max_neighbors)

            except Exception as e:
                print(f'Skipping {name} because of the error:')
                print(e)
                complex_graph['success'] = False
                return complex_graph
            
            # protein_center = torch.mean(complex_graph['receptor'].pos, dim=0, keepdim=True)
            # complex_graph['receptor'].pos -= protein_center
            # if self.all_atoms:
            #     complex_graph['atom'].pos -= protein_center

            # ligand_center = torch.mean(complex_graph['ligand'].pos, dim=0, keepdim=True)
            # complex_graph['ligand'].pos -= ligand_center

            # complex_graph.original_center = protein_center
            # complex_graph.original_lig_center = ligand_center
            complex_graph.mol = mol
            complex_graph['success'] = True
            return complex_graph

    def is_iterable(arr):
        try:
            some_object_iterator = iter(arr)
            return True
        except TypeError as te:
            return False

    def sampling(data_list, model, inference_steps, tr_schedule, rot_schedule, tor_schedule, device, t_to_sigma, model_args,
                no_random=False, ode=False, visualization_list=None, confidence_model=None, confidence_data_list=None, confidence_model_args=None,
                t_schedule=None, batch_size=32, no_final_step_noise=False, pivot=None, return_full_trajectory=False,
                temp_sampling=1.0, temp_psi=0.0, temp_sigma_data=0.5, return_features=False):
        N = len(data_list)
        trajectory = []
        if return_features:
            lig_features, rec_features = [], []
            assert batch_size >= N, "Not implemented yet"

        loader = DataLoader(data_list, batch_size=batch_size)
        assert not (return_full_trajectory or return_features or pivot), "Not implemented yet in new inference version"

        mask_rotate = torch.from_numpy(data_list[0]['ligand'].mask_rotate[0]).to(device)

        confidence = None
        if confidence_model is not None:
            confidence_loader = iter(DataLoader(confidence_data_list, batch_size=batch_size))
            confidence = []

        lig_features, rec_features = [], []

        trajectory = []

        with torch.no_grad():
            for batch_id, complex_graph_batch in enumerate(loader):
                b = complex_graph_batch.num_graphs
                n = len(complex_graph_batch['ligand'].pos) // b
                complex_graph_batch = complex_graph_batch.to(device)

                for t_idx in range(inference_steps):
                    t_tr, t_rot, t_tor = tr_schedule[t_idx], rot_schedule[t_idx], tor_schedule[t_idx]
                    dt_tr = tr_schedule[t_idx] - tr_schedule[t_idx + 1] if t_idx < inference_steps - 1 else tr_schedule[t_idx]
                    dt_rot = rot_schedule[t_idx] - rot_schedule[t_idx + 1] if t_idx < inference_steps - 1 else rot_schedule[t_idx]
                    dt_tor = tor_schedule[t_idx] - tor_schedule[t_idx + 1] if t_idx < inference_steps - 1 else tor_schedule[t_idx]

                    tr_sigma, rot_sigma, tor_sigma = t_to_sigma(t_tr, t_rot, t_tor)

                    if hasattr(model_args, 'crop_beyond') and model_args.crop_beyond is not None:
                        #print('Cropping beyond', tr_sigma * 3 + model_args.crop_beyond, 'for score model')
                        mod_complex_graph_batch = copy.deepcopy(complex_graph_batch).to_data_list()
                        for batch in mod_complex_graph_batch:
                            crop_beyond(batch, tr_sigma * 3 + model_args.crop_beyond, model_args.all_atoms)
                        mod_complex_graph_batch = Batch.from_data_list(mod_complex_graph_batch)
                    else:
                        mod_complex_graph_batch = complex_graph_batch

                    set_time(mod_complex_graph_batch, t_schedule[t_idx] if t_schedule is not None else None, t_tr, t_rot, t_tor, b,
                            'all_atoms' in model_args and model_args.all_atoms, device)
                    
                    with torch.no_grad():
                        tr_score, rot_score, tor_score, _, lig_feature = model(mod_complex_graph_batch)
                    lig_features.append(lig_feature)

                    mean_scores = torch.mean(tr_score, dim=-1)
                    num_nans = torch.sum(torch.isnan(mean_scores))
                    if num_nans > 0:
                        name = complex_graph_batch['name']
                        if isinstance(name, list):
                            name = name[0]

                        # Set the nan values to a small value, just want to disturb slightly
                        # Hopefully won't get nan the next iteration
                        tr_score.nan_to_num_(nan=(eps := 0.01*torch.nanmean(tr_score.abs())), posinf=eps, neginf=-eps)
                        rot_score.nan_to_num_(nan=(eps := 0.01*torch.nanmean(rot_score.abs())), posinf=eps, neginf=-eps)
                        tor_score.nan_to_num_(nan=(eps := 0.01*torch.nanmean(tor_score.abs())), posinf=eps, neginf=-eps)
                        del eps

                    tr_g = tr_sigma * torch.sqrt(torch.tensor(2 * np.log(model_args.tr_sigma_max / model_args.tr_sigma_min)))
                    rot_g = rot_sigma * torch.sqrt(torch.tensor(2 * np.log(model_args.rot_sigma_max / model_args.rot_sigma_min)))

                    if ode:
                        tr_perturb = (0.5 * tr_g ** 2 * dt_tr * tr_score)
                        rot_perturb = (0.5 * rot_score * dt_rot * rot_g ** 2)
                    else:
                        tr_z = torch.zeros((min(batch_size, N), 3), device=device) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                            else torch.normal(mean=0, std=1, size=(min(batch_size, N), 3), device=device)
                        tr_perturb = (tr_g ** 2 * dt_tr * tr_score + tr_g * np.sqrt(dt_tr) * tr_z)

                        rot_z = torch.zeros((min(batch_size, N), 3), device=device) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                            else torch.normal(mean=0, std=1, size=(min(batch_size, N), 3), device=device)
                        rot_perturb = (rot_score * dt_rot * rot_g ** 2 + rot_g * np.sqrt(dt_rot) * rot_z)

                    if not model_args.no_torsion:
                        tor_g = tor_sigma * torch.sqrt(torch.tensor(2 * np.log(model_args.tor_sigma_max / model_args.tor_sigma_min)))
                        if ode:
                            tor_perturb = (0.5 * tor_g ** 2 * dt_tor * tor_score)
                        else:
                            tor_z = torch.zeros(tor_score.shape, device=device) if no_random or (no_final_step_noise and t_idx == inference_steps - 1) \
                                else torch.normal(mean=0, std=1, size=tor_score.shape, device=device)
                            tor_perturb = (tor_g ** 2 * dt_tor * tor_score + tor_g * np.sqrt(dt_tor) * tor_z)
                        torsions_per_molecule = tor_perturb.shape[0] // b
                    else:
                        tor_perturb = None

                    if not is_iterable(temp_sampling):
                        temp_sampling = [temp_sampling] * 3
                    if not is_iterable(temp_psi):
                        temp_psi = [temp_psi] * 3

                    if not is_iterable(temp_sampling): temp_sampling = [temp_sampling] * 3
                    if not is_iterable(temp_psi): temp_psi = [temp_psi] * 3
                    if not is_iterable(temp_sigma_data): temp_sigma_data = [temp_sigma_data] * 3

                    assert len(temp_sampling) == 3
                    assert len(temp_psi) == 3
                    assert len(temp_sigma_data) == 3

                    if temp_sampling[0] != 1.0:
                        tr_sigma_data = np.exp(temp_sigma_data[0] * np.log(model_args.tr_sigma_max) + (1 - temp_sigma_data[0]) * np.log(model_args.tr_sigma_min))
                        lambda_tr = (tr_sigma_data + tr_sigma) / (tr_sigma_data + tr_sigma / temp_sampling[0])
                        tr_perturb = (tr_g ** 2 * dt_tr * (lambda_tr + temp_sampling[0] * temp_psi[0] / 2) * tr_score + tr_g * np.sqrt(dt_tr * (1 + temp_psi[0])) * tr_z)

                    if temp_sampling[1] != 1.0:
                        rot_sigma_data = np.exp(temp_sigma_data[1] * np.log(model_args.rot_sigma_max) + (1 - temp_sigma_data[1]) * np.log(model_args.rot_sigma_min))
                        lambda_rot = (rot_sigma_data + rot_sigma) / (rot_sigma_data + rot_sigma / temp_sampling[1])
                        rot_perturb = (rot_g ** 2 * dt_rot * (lambda_rot + temp_sampling[1] * temp_psi[1] / 2) * rot_score + rot_g * np.sqrt(dt_rot * (1 + temp_psi[1])) * rot_z)

                    if temp_sampling[2] != 1.0:
                        tor_sigma_data = np.exp(temp_sigma_data[2] * np.log(model_args.tor_sigma_max) + (1 - temp_sigma_data[2]) * np.log(model_args.tor_sigma_min))
                        lambda_tor = (tor_sigma_data + tor_sigma) / (tor_sigma_data + tor_sigma / temp_sampling[2])
                        tor_perturb = (tor_g ** 2 * dt_tor * (lambda_tor + temp_sampling[2] * temp_psi[2] / 2) * tor_score + tor_g * np.sqrt(dt_tor * (1 + temp_psi[2])) * tor_z)
                    # Apply noise
                    complex_graph_batch['ligand'].pos = \
                        modify_conformer_batch(complex_graph_batch['ligand'].pos, complex_graph_batch, tr_perturb, rot_perturb,
                                            tor_perturb if not model_args.no_torsion else None, mask_rotate)

                    if visualization_list is not None:
                        for idx_b in range(b):
                            visualization_list[batch_id * batch_size + idx_b].add((
                                    complex_graph_batch['ligand'].pos[idx_b*n:n*(idx_b+1)].detach().cpu() +
                                    data_list[batch_id * batch_size + idx_b].original_center.detach().cpu()),
                                    part=1, order=t_idx + 2)

                    traj = []
                    for i in range(b):
                        traj.append(complex_graph_batch['ligand'].pos[i*n:n*(i+1)].cpu().numpy())
                    trajectory.append(traj)

                for i in range(b):
                    data_list[batch_id * batch_size + i]['ligand'].pos = complex_graph_batch['ligand'].pos[i*n:n*(i+1)]
                

                if visualization_list is not None:
                    for idx, visualization in enumerate(visualization_list):
                        visualization.add((data_list[idx]['ligand'].pos.detach().cpu() + data_list[idx].original_center.detach().cpu()),
                                        part=1, order=2)

                if confidence_model is not None:
                    if confidence_data_list is not None:
                        confidence_complex_graph_batch = next(confidence_loader)
                        confidence_complex_graph_batch['ligand'].pos = complex_graph_batch['ligand'].pos.cpu()

                        if hasattr(confidence_model_args, 'crop_beyond') and confidence_model_args.crop_beyond is not None:
                            confidence_complex_graph_batch = confidence_complex_graph_batch.to_data_list()
                            for batch in confidence_complex_graph_batch:
                                crop_beyond(batch, confidence_model_args.crop_beyond, confidence_model_args.all_atoms)
                            confidence_complex_graph_batch = Batch.from_data_list(confidence_complex_graph_batch)

                        confidence_complex_graph_batch = confidence_complex_graph_batch.to(device)
                        set_time(confidence_complex_graph_batch, 0, 0, 0, 0, b, confidence_model_args.all_atoms, device)
                        out = confidence_model(confidence_complex_graph_batch)
                    else:
                        out = confidence_model(complex_graph_batch)

                    if type(out) is tuple:
                        out = out[0]
                    confidence.append(out)

        if confidence_model is not None:
            confidence = torch.cat(confidence, dim=0)
            confidence = torch.nan_to_num(confidence, nan=-1000)

        if return_full_trajectory:
            return data_list, confidence, trajectory
        elif return_features:
            lig_features = torch.cat(lig_features, dim=0)
            rec_features = torch.cat(rec_features, dim=0)
            return data_list, confidence, lig_features, rec_features

        return data_list, confidence, lig_features, trajectory












    with open('{}/score_model/model_parameters.yml'.format(opt.diffdock_checkpoint)) as f:
        score_model_args = Namespace(**yaml.full_load(f))

    # print(score_model_args)

    with open('{}/confidence_model/model_parameters.yml'.format(opt.diffdock_checkpoint)) as f:
        confidence_args = Namespace(**yaml.full_load(f))

    # print(confidence_args)

    device = torch.device(opt.device)

    complex_name_list, ligand_description_list = load_pickle(opt.inp_pkl)
    if not complex_name_list or not ligand_description_list: 
        print("No input ligand file")
        exit()

    # complex_name_list = ["1a0q", "1a0q_custom"]
    # # protein_path_list = ["/home/luotian/DiffDock-main/data/1a0q/1a0q_protein_processed.pdb", "/home/luotian/DiffDock-main/data/1a0q/1a0q_protein_processed.pdb"]
    # # protein_sequence_list = [None, None]
    # ligand_description_list = ["/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf", "/home/luotian/data/pdbbind_2020_crystal_docking/1a0q/1a0q_ligand.sdf"]

    test_dataset = InferenceDataset(complex_names=complex_name_list, protein_file=opt.protein_file,
                                    ligand_descriptions=ligand_description_list, 
                                    receptor_radius=score_model_args.receptor_radius, remove_hs=score_model_args.remove_hs,
                                    c_alpha_max_neighbors=score_model_args.c_alpha_max_neighbors,
                                    all_atoms=score_model_args.all_atoms, atom_radius=score_model_args.atom_radius,
                                    atom_max_neighbors=score_model_args.atom_max_neighbors,
                                    knn_only_graph=False if not hasattr(score_model_args, 'not_knn_only_graph') else not score_model_args.not_knn_only_graph)

    test_loader = DataLoader(dataset=test_dataset, batch_size=1, shuffle=False)

    confidence_test_dataset = \
        InferenceDataset(complex_names=complex_name_list, protein_file=opt.protein_file,
                            ligand_descriptions=ligand_description_list,
                            receptor_radius=confidence_args.receptor_radius, remove_hs=confidence_args.remove_hs,
                            c_alpha_max_neighbors=confidence_args.c_alpha_max_neighbors,
                            all_atoms=confidence_args.all_atoms, atom_radius=confidence_args.atom_radius,
                            atom_max_neighbors=confidence_args.atom_max_neighbors,
                            knn_only_graph=False if not hasattr(score_model_args, 'not_knn_only_graph') else not score_model_args.not_knn_only_graph)

    t_to_sigma = partial(t_to_sigma_compl, args=score_model_args)

    model = get_model(score_model_args, device, t_to_sigma=t_to_sigma, no_parallel=True, old=False)
    state_dict = torch.load('{}/score_model/best_ema_inference_epoch_model.pt'.format(opt.diffdock_checkpoint), map_location=torch.device('cpu'))
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device)
    model.eval()

    confidence_model = get_model(confidence_args, device, t_to_sigma=t_to_sigma, no_parallel=True,
                                    confidence_mode=True, old=True)
    state_dict = torch.load("{}/confidence_model/best_model_epoch75.pt".format(opt.diffdock_checkpoint), map_location=torch.device('cpu'))
    confidence_model.load_state_dict(state_dict, strict=True)
    confidence_model = confidence_model.to(device)
    confidence_model.eval()

    tr_schedule = get_t_schedule(inference_steps=opt.inference_steps, sigma_schedule='expbeta')

    failures, skipped = 0, 0

    N = opt.n_confs
    test_ds_size = len(test_dataset)

    for idx, orig_complex_graph in tqdm(enumerate(test_loader)):
        try:
            # assert not orig_complex_graph.success[0]
            confidence_complex_graph = confidence_test_dataset[idx]
            # assert not confidence_complex_graph.success
            confidence_data_list = [copy.deepcopy(confidence_complex_graph) for _ in range(N)]
            data_list = [copy.deepcopy(orig_complex_graph) for _ in range(N)]

            # to replace

            # randomize_position(data_list, score_model_args.no_torsion, False, score_model_args.tr_sigma_max,
            #                     initial_noise_std_proportion=1.4601642460337794,
            #                     choose_residue=False)
            
            lig = orig_complex_graph.mol[0]
            
            data_list, confidence, lig_features, trajectory = sampling(data_list=data_list, model=model,
                                            inference_steps=opt.inference_steps,
                                            tr_schedule=tr_schedule, rot_schedule=tr_schedule, tor_schedule=tr_schedule,
                                            device=device, t_to_sigma=t_to_sigma, model_args=score_model_args,
                                            visualization_list=None, confidence_model=confidence_model,
                                            confidence_data_list=confidence_data_list, confidence_model_args=confidence_args,
                                            batch_size=12, no_final_step_noise=True,
                                            temp_sampling=[1.170050527854316, 2.06391612594481,
                                                        7.044261621607846],
                                            temp_psi=[0.727287304570729, 0.9022615585677628, 0.5946212391366862],
                                            temp_sigma_data=[0.9299802531572672, 0.7464326999906034,
                                                            0.6943254174849822])

            # ligand_pos = np.asarray([complex_graph['ligand'].pos.cpu().numpy() + orig_complex_graph.original_center.cpu().numpy() for complex_graph in data_list])
            ligand_pos = np.asarray([complex_graph['ligand'].pos.cpu().numpy() for complex_graph in data_list])

            # reorder predictions based on confidence output
            if confidence is not None and isinstance(confidence_args.rmsd_classification_cutoff, list):
                confidence = confidence[:, 0]

            trajectory = np.array(list(zip(*trajectory)))


            if confidence is not None:
                confidence = confidence.cpu().numpy()
                re_order = np.argsort(confidence)[::-1]
                confidence = confidence[re_order]
                ligand_pos = ligand_pos[re_order]
                trajectory = trajectory[re_order]

            lig_features = torch.stack(lig_features)

            # save predictions
            write_dir = opt.ret_dir
            for rank, (pos, _trajectory) in enumerate(zip(ligand_pos, trajectory)):
                mol_pred = copy.deepcopy(lig)
                if score_model_args.remove_hs: mol_pred = RemoveAllHs(mol_pred)
                if rank == 0: 
                    write_mol_with_coords(mol_pred, pos, os.path.join(write_dir, '{}_rank_0.sdf'.format(complex_name_list[idx])))
                    torch.save(lig_features, os.path.join(write_dir, '{}_rank_0_features.pt'.format(complex_name_list[idx])))
                    save_pickle(_trajectory, os.path.join(write_dir, '{}_rank_0_trajectory.pkl'.format(complex_name_list[idx])))
                # write_mol_with_coords(mol_pred, pos, os.path.join(write_dir, f'rank{rank+1}_confidence{confidence[rank]:.2f}.sdf'))
            print("{} {} diffdock inference success".format(idx, complex_name_list[idx]))
        except:
            continue

