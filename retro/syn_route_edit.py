import random
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from rdkit import Chem
from joblib import Parallel, delayed
from rdkit.Chem import rdFingerprintGenerator

# import sys
# sys.path.append("/home/luotian/CoeDesign")

from retro.vector import MolNode, RxnNode, SynthesisRoute
from retro.retrosynthesis import batch_pseudo_retrosynthesis
# from utils.similarity import prepare_similarity_matrix, top_k_similarity
from utils.tools import safe_canonicalize

# def preprocess_func(smi):
#     try:
#         mol = Chem.MolFromSmiles(smi)
#         ri = list(mol.GetRingInfo().AtomRings())
#         return bool(ri), smi.count("At")
#     except:
#         return False, 0

building_blocks_0 = open("/home/luotian/data/CoeDesign/data/1012_building_blocks_0", "r").read().split("\n")
building_blocks_1 = open("/home/luotian/data/CoeDesign/data/1012_building_blocks_1", "r").read().split("\n")
reaction_templates_1 = open("/home/luotian/data/CoeDesign/data/1012_reaction_templates_1", "r").read().split("\n")

# building_blocks_0_index = prepare_similarity_matrix(
#     "/home/luotian/HelixSyn/data/1012_building_blocks_0",
#     "/home/luotian/HelixSyn/data/1012_building_blocks_0.index"
# )

# bb_infos_0 = Parallel(n_jobs=48, backend="multiprocessing")(
#     delayed(preprocess_func)(smi) for smi in tqdm(building_blocks_0, 
#     total=len(building_blocks_0), desc="Preprocessing building blocks")
# )

# bb_infos_0 = [preprocess_func(smi) for smi in tqdm(building_blocks_0)]

# building_blocks_0_has_ring, building_blocks_0_at_num = zip(*bb_infos_0)

# def building_block_0_topk_similarity_sample(smi, k, match_ring=True):
#     has_ring, at_num = preprocess_func(smi)
#     x, y, z = top_k_similarity(building_blocks_0, building_blocks_0_index, [smi], [], k)
#     x, y, z = x[0], y[0], z[0]
#     results = []
#     if match_ring:
#         for _smi, i in zip(x, y):
#             if building_blocks_0_has_ring[i]==has_ring and building_blocks_0_at_num[i]>=at_num:
#                 results.append(_smi)
#     else:
#         for _smi, i in zip(x, y):
#             if building_blocks_0_at_num[i]>=at_num:
#                 results.append(_smi)
#     return results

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


def Rogerstanimoto(u, v):
    if u.dtype==v.dtype==bool:
        not_u, not_v = ~u, ~v
        nff = (not_u & not_v).sum()
        nft = (not_u & v).sum()
        ntf = (u & not_v).sum()
        ntt = (u & v).sum()
    else:
        dtype = np.result_type(int, u.dtype, v.dtype)
        u = u.astype(dtype)
        v = v.astype(dtype)
        not_u = 1.0 - u
        not_v = 1.0 - v
        nff = (not_u * not_v).sum()
        nft = (not_u * v).sum()
        ntf = (u * not_v).sum()
        ntt = (u * v).sum()
    return float(2.0 * (ntf + nft)) / float(ntt + nff + (2.0 * (ntf + nft)))


def process_root_smi(smi):
    _smi = smi.replace("[At]", "[H]")
    return safe_canonicalize(_smi)

def reverse_tpl(tpl):
    return ">>".join([x for x in tpl.split(">>")][::-1])

def reverse_removal_atom_ink(syn_route0, syn_route1, _syn_route, route_ink_map_info0, route_ink_map_info1):
    new_atom_idx_2_old_atom_idx = {}
    old_route_ink_2_new_route_ink0 = route_ink_map_info0
    old_route_ink_2_new_route_ink1 = route_ink_map_info1
    new_route_ink_2_old_route_ink = {}
    for k,v in old_route_ink_2_new_route_ink0.items():
        new_route_ink_2_old_route_ink[v] = k
    for k,v in old_route_ink_2_new_route_ink1.items():
        new_route_ink_2_old_route_ink[v] = k
    old_route_ink_2_atom_idx = {int(a.GetProp("ROUTE_INK")): a.GetIdx() for a in syn_route0.get_root_mol().GetAtoms()}
    for a in _syn_route.get_root_mol().GetAtoms():
        new_route_ink = int(a.GetProp("ROUTE_INK"))
        if new_route_ink in new_route_ink_2_old_route_ink:
            old_route_ink = new_route_ink_2_old_route_ink[new_route_ink]
            if old_route_ink in old_route_ink_2_atom_idx:
                old_atom_idx = old_route_ink_2_atom_idx[old_route_ink]
                new_atom_idx_2_old_atom_idx[a.GetIdx()] = old_atom_idx
    return new_atom_idx_2_old_atom_idx

def reverse_extension_atom_ink(syn_route, _syn_route, old_route_ink2new_route_ink):
    old_route_ink_2_atom_idx = {int(a.GetProp("ROUTE_INK")): a.GetIdx() for a in syn_route.get_root_mol().GetAtoms()}
    # new_route_ink_2_atom_idx = {int(a.GetProp("ROUTE_INK")): a.GetIdx() for a in _syn_route.get_root_mol().GetAtoms()}
    new_atom_idx_2_old_atom_idx = {}
    new_route_ink_2_old_route_ink = {}
    _tmp = []
    for (old_route_index, old_route_ink), new_route_ink in old_route_ink2new_route_ink.items():
        if old_route_ink>=0:
            new_route_ink_2_old_route_ink[new_route_ink] = old_route_ink
        _tmp.append(new_route_ink)
    for a in _syn_route.get_root_mol().GetAtoms():
        new_route_ink = int(a.GetProp("ROUTE_INK"))
        assert new_route_ink in _tmp
        if new_route_ink in new_route_ink_2_old_route_ink:
            old_route_ink = new_route_ink_2_old_route_ink[new_route_ink]
            old_atom_idx = old_route_ink_2_atom_idx[old_route_ink]
            new_atom_idx_2_old_atom_idx[a.GetIdx()] = old_atom_idx
    return new_atom_idx_2_old_atom_idx

def reverse_replacement_atom_ink(syn_route, _syn_route, replaced_route_ink_map_info0, replaced_route_ink_map_info1):
    # print(replaced_route_ink_map_info0, replaced_route_ink_map_info1)
    old_route_ink_2_new_route_ink = replaced_route_ink_map_info0
    new_route_ink_2_old_route_ink = {v:k for k, v in old_route_ink_2_new_route_ink.items()}
    old_route_ink_2_atom_idx = {int(a.GetProp("ROUTE_INK")): a.GetIdx() for a in syn_route.get_root_mol().GetAtoms()}
    # # new_route_ink_2_atom_idx = {int(a.GetProp("ROUTE_INK")): a.GetIdx() for a in _syn_route.get_root_mol().GetAtoms()}
    new_atom_idx_2_old_atom_idx = {}
    # new_route_ink_2_old_route_ink = {}
    # _tmp = []
    # for (old_route_index, old_route_ink), new_route_ink in old_route_ink2new_route_ink.items():
    #     if old_route_ink>=0:
    #         new_route_ink_2_old_route_ink[new_route_ink] = old_route_ink
    #     _tmp.append(new_route_ink)
    for a in _syn_route.get_root_mol().GetAtoms():
        new_route_ink = int(a.GetProp("ROUTE_INK"))
        if new_route_ink in new_route_ink_2_old_route_ink:
            old_route_ink = new_route_ink_2_old_route_ink[new_route_ink]
            old_atom_idx = old_route_ink_2_atom_idx[old_route_ink]
            new_atom_idx_2_old_atom_idx[a.GetIdx()] = old_atom_idx
    return new_atom_idx_2_old_atom_idx


def pseudo_edit_syn_route(syn_route: SynthesisRoute, site, direction, fp):
    if direction=="REMOVAL":
        _node_ids = syn_route.locate_nodes_in_route_for_removal(site)
        assert _node_ids
        new_syn_routes, new_atom_idx_map_old_atom_idxs = [], []
        for _node_id in _node_ids:
            rm_root_id = _node_id
            if rm_root_id==syn_route.get_root_id(): continue
            sibling_id = syn_route.get_node_sibling_id(rm_root_id)
            parent_id = syn_route.c2p[syn_route.c2p[rm_root_id]]
            if sibling_id:
                sibling_subtree = SynthesisRoute.ExtractSynthesisRouteSubTree_Keep_ROUTE_INK(syn_route, sibling_id)[0]
                __tmp = SynthesisRoute.RPSynthesisRouteWithAnotherRoute(syn_route, sibling_subtree, parent_id)
                for x, y, z in zip(*__tmp):
                    new_atom_idx_map_old_atom_idx = reverse_removal_atom_ink(syn_route, sibling_subtree, x, y, z)
                    new_syn_routes.append(x)
                    new_atom_idx_map_old_atom_idxs.append(new_atom_idx_map_old_atom_idx)
            else:
                raise
    elif direction == "REPLACEMENT":
        _node_ids = syn_route.locate_nodes_in_route_for_replacement(site)
        assert _node_ids
        new_syn_routes, new_atom_idx_map_old_atom_idxs = [], []
        for _node_id in _node_ids:
            to_rep_node_smi = syn_route.get_node_by_id(_node_id).smi
            tmp = to_rep_node_smi.count("At")
            _tmp = [smi for smi in building_blocks_0 if smi.count("At")==tmp]
            rep_smis = random.sample(_tmp, 100)
            rep_smis = sorted(rep_smis, key=lambda smi:  - (1. - Rogerstanimoto(smi_to_fp(smi), fp)))
            rep_smis = rep_smis[:8] + random.sample(_tmp, 2)
            for rep_smi in rep_smis:
                __tmp = SynthesisRoute.RPLeafNodeWithAnotherBuildingBlock(
                    syn_route, 
                    rep_smi, 
                    _node_id
                )
                for x, y, z in zip(*__tmp):
                    new_syn_routes.append(x)
                    new_atom_idx_map_old_atom_idxs.append(reverse_replacement_atom_ink(syn_route, x, y, z))

    elif direction == "EXTENSION":
        _node_id, _route_inks = syn_route.locate_nodes_in_route_for_extension(site)
        assert _node_id
        new_syn_routes, new_atom_idx_map_old_atom_idxs = [], []
        _route_inks = []
        ext_smis = random.sample(building_blocks_1, 100)
        ext_smis = sorted(ext_smis, key=lambda smi:  - (1. - Rogerstanimoto(smi_to_fp(smi), fp)))
        ext_smis = ext_smis[:8] + random.sample(building_blocks_1, 2)
        tpls = random.sample(reaction_templates_1, 1000)
        for ext_smi in ext_smis:
            __tmp = SynthesisRoute.ADDBuildingBlockToSynthesisRoute(
                    syn_route, 
                    ext_smi, 
                    [reverse_tpl(tpl) for tpl in tpls],
                    _route_inks
                )
            for x, y in zip(*__tmp):
                new_syn_routes.append(x)
                new_atom_idx_map_old_atom_idxs.append(reverse_extension_atom_ink(syn_route, x, y))
    else:
        raise
    _new_syn_routes, _new_atom_idx_map_old_atom_idxs = [], []
    for new_syn_route, new_atom_idx_map_old_atom_idx in zip(new_syn_routes, new_atom_idx_map_old_atom_idxs):
        _new_syn_route, _new_atom_idx_map_old_atom_idx = remove_at_atoms(new_syn_route, new_atom_idx_map_old_atom_idx)
        _new_syn_routes.append(_new_syn_route)
        _new_atom_idx_map_old_atom_idxs.append(_new_atom_idx_map_old_atom_idx)
    # for new_syn_route in new_syn_routes:
    #     new_syn_route.processed_smiles = process_root_smi(new_syn_route.get_root_smi())
    return _new_syn_routes, _new_atom_idx_map_old_atom_idxs

def remove_at_atoms(new_syn_route, new_atom_idx_map_old_atom_idx):
    mol = new_syn_route.get_root_mol()
    new_mol = mol
    for atom in new_mol.GetAtoms():
        atom.SetProp("TMP_OLD_IDX", str(atom.GetIdx()))
    _match = Chem.MolFromSmarts('[At]')
    _repl = Chem.MolFromSmarts('[H]')
    while any(atom.GetSymbol()=="At" for atom in new_mol.GetAtoms()):
        new_mol = Chem.ReplaceSubstructs(new_mol, _match, _repl)[0]
    new_mol = Chem.RemoveAllHs(new_mol)
    _new_atom_idx_map_old_atom_idx = {}
    for atom in new_mol.GetAtoms():
        if int(atom.GetProp("TMP_OLD_IDX")) in new_atom_idx_map_old_atom_idx:
            _new_atom_idx_map_old_atom_idx[atom.GetIdx()] = new_atom_idx_map_old_atom_idx[int(atom.GetProp("TMP_OLD_IDX"))]
    new_syn_route.processed_mol = new_mol

    return new_syn_route, _new_atom_idx_map_old_atom_idx

def wrap_pseudo_edit_syn_route(inp):
    i, syn_route, site, direction = inp
    return (i, pseudo_edit_syn_route(syn_route, site, direction))

def batch_pseudo_edit_syn_route(syn_routes, sites, directions, fps, num_cores):
    # inps = []
    # oups = [None for _ in syn_routes]
    # for i, (syn_route, site, direction) in enumerate(zip(syn_routes, sites, directions)):
    #     inps.append((i, syn_route, site, direction))
    # with Pool(10) as __p:
    #     for ret in tqdm(
    #         __p.imap_unordered(
    #             wrap_pseudo_edit_syn_route, inps
    #         ),
    #         total = len(inps)
    #     ):
    #         _i, _ret = ret
    #         oups[_i] = _ret

    oups = Parallel(n_jobs=num_cores, backend="threading")(delayed(pseudo_edit_syn_route)(syn_route, site, direction, fp) 
        for syn_route, site, direction, fp in tqdm(zip(syn_routes, sites, directions, fps), total=len(sites), desc="syn route editing"))

    # ret = []
    # for i, (syn_route, site, direction) in enumerate(zip(syn_routes, sites, directions)):
    #     ret.append(wrap_pseudo_edit_syn_route(i, syn_route, site, direction))
    return oups

def get_random_site_and_directions(mol, n_pairs):
    pass


if __name__=="__main__":
    from rdkit import Chem
    smis = [
        "CC(C=C(C1CC1)C2)=C2C(C3)CC(C4CCC4)CC3C(C5C6CCCCCC6)C(C7CCCCCCC7)CC5C8=CC=CC=C8",
        "Cc1cc(NC(=O)NCc2ccncc2)c2ncccc2c1",
        "CCCc1nn(C)c2c(=O)n(CCOc3ccc(C(C)(OCC)C(=O)O)cc3)c(CC)nc12",
        "COc1cccc(-n2cc(C)c(C=O)n2)c1",
        "CC(C)NC(=O)N1CCN(C(=O)c2cccc3nscc23)CC1",
        "CC(=O)C(C)n1cnc2scc(-c3ccc(F)cc3)c2c1=O",
        "NC(=O)c1csc(C(=O)N2CCCC2c2ccc(F)cc2)c1",
        "CC(=O)NCCNC(=O)C1CC(=O)Nc2ccccc21",
        "Cc1ccc(OCCCNC(=O)NCc2ccc3c(c2)OCO3)cc1",
        "CSc1nc(-c2ccccc2)nc2cn[nH]c(=O)c12"
    ]
    mols = [Chem.MolFromSmiles(smi) for smi in smis]
    syn_routes = batch_pseudo_retrosynthesis(mols, [[] for smi in smis], 10)
    ret = batch_pseudo_edit_syn_route(syn_routes, [[0] for _ in smis], 
        ["REMOVAL", "EXTENSION", "REPLACEMENT", "REMOVAL", "EXTENSION", "REPLACEMENT", "REMOVAL", "EXTENSION", "REPLACEMENT", "REPLACEMENT"],
        # ["REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL", "REMOVAL"],
        # ["REPLACEMENT"]*10,
        fps=[np.array([0.5]*2048)]*10, num_cores=16)
    
    def _tmp(s):
        mol = s.get_root_mol()
        for a in mol.GetAtoms():
            a.SetAtomMapNum(a.GetIdx())
        return Chem.MolToSmiles(mol)
    
    # print([len(l) for l in ret])
    for i, (l0, l1) in enumerate(ret):
        # print(["REMOVAL", "EXTENSION", "REPLACEMENT", "REMOVAL", "EXTENSION", "REPLACEMENT", "REMOVAL", "EXTENSION", "REPLACEMENT", "REPLACEMENT"][i])
        _mol = Chem.MolFromSmiles(smis[i])
        for a in _mol.GetAtoms():
            a.SetAtomMapNum(a.GetIdx())
        for x, y in zip(l0, l1):
            print(Chem.MolToSmiles(_mol), _tmp(x), y)
    # print(syn_routes[0])
    # print(syn_routes[0].__dict__)
    # print(syn_routes[0].get_node_by_id("MOL_20"))
    # for a in syn_routes[0].get_root_node().mol.GetAtoms():
    #     print(a.GetIdx(), a.GetProp("ROUTE_INK"))

    # for n in syn_routes[0].nodes:
    #     if n.is_mol:
    #         print(n.smi)
    #         print([a.GetProp("ROUTE_INK") for a in n.GetAtoms()])

    # print("*"*100)

    # print(pseudo_edit_syn_route(syn_routes[0], [37], "EXTENSION"))
    # print(pseudo_edit_syn_route(syn_routes[0], [42], "REMOVAL")[0])
    # print(pseudo_edit_syn_route(syn_routes[0], [5], "REMOVAL")[0])
    # print(pseudo_edit_syn_route(syn_routes[0], [30], "REMOVAL")[0])