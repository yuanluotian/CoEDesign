from rdkit import Chem
from copy import deepcopy
import copy
from rdkit.Chem import AllChem
import networkx as nx
import numpy as np
from scipy.optimize import differential_evolution
from rdkit.Chem import AllChem, rdMolTransforms


def SetDihedral(conf, atom_idx, new_vale):
    rdMolTransforms.SetDihedralRad(conf, atom_idx[0], atom_idx[1], atom_idx[2], atom_idx[3], new_vale)


def apply_changes(mol, values, rotatable_bonds, conf_id):
    opt_mol = copy.copy(mol)
    [SetDihedral(opt_mol.GetConformer(conf_id), rotatable_bonds[r], values[r]) for r in range(len(rotatable_bonds))]
    return opt_mol

class OptimizeConformer:
    def __init__(self, mol, true_mol, rotatable_bonds, atomMap, probe_id=-1, ref_id=-1, seed=None):
        super(OptimizeConformer, self).__init__()
        if seed:
            np.random.seed(seed)
        self.rotatable_bonds = rotatable_bonds
        self.mol = mol
        self.true_mol = true_mol
        self.probe_id = probe_id
        self.ref_id = ref_id
        self.atomMap = atomMap

    def score_conformation(self, values):
        if self.rotatable_bonds:
            for i, r in enumerate(self.rotatable_bonds):
                SetDihedral(self.mol.GetConformer(self.probe_id), r, values[i])
            return AllChem.AlignMol(self.mol, self.true_mol, self.probe_id, self.ref_id, atomMap=self.atomMap)
        else:
            return AllChem.AlignMol(self.mol, self.true_mol, self.probe_id, self.ref_id, atomMap=self.atomMap)


def get_torsion_angles(mol):
    torsions_list = []
    G = nx.Graph()
    for i, atom in enumerate(mol.GetAtoms()):
        G.add_node(i)
    nodes = set(G.nodes())
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        G.add_edge(start, end)
    for e in G.edges():
        G2 = deepcopy(G)
        G2.remove_edge(*e)
        if nx.is_connected(G2): continue
        l = list(sorted(nx.connected_components(G2), key=len)[0])
        if len(l) < 2: continue
        n0 = list(G2.neighbors(e[0]))
        n1 = list(G2.neighbors(e[1]))
        torsions_list.append(
            (n0[0], e[0], e[1], n1[0])
        )
    return torsions_list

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

def optimize_rotatable_bonds(mol, true_mol, rotatable_bonds, atomMap, probe_id=-1, ref_id=-1, seed=0, popsize=15, maxiter=500,
                             mutation=(0.5, 1), recombination=0.8):
    opt = OptimizeConformer(mol, true_mol, rotatable_bonds, atomMap, seed=seed, probe_id=probe_id, ref_id=ref_id)
    max_bound = [np.pi] * len(opt.rotatable_bonds)
    min_bound = [-np.pi] * len(opt.rotatable_bonds)
    bounds = (min_bound, max_bound)
    bounds = list(zip(bounds[0], bounds[1]))
    if not bounds:
        bounds = [(-np.pi,np.pi)]

    # Optimize conformations
    result = differential_evolution(opt.score_conformation, bounds,
                                    maxiter=maxiter, popsize=popsize,
                                    mutation=mutation, recombination=recombination, disp=False, seed=seed)
    opt_mol = apply_changes(opt.mol, result['x'], opt.rotatable_bonds, conf_id=probe_id)

    return opt_mol

def pose_align(to_align_mol, align_mol, new_atom_idx_2_old_atom_idx):
    _to_align_mol = deepcopy(to_align_mol)
    rotatable_bonds = get_torsion_angles(_to_align_mol)
    _to_align_mol = Chem.AddHs(_to_align_mol)
    generate_conformer(_to_align_mol)
    _to_align_mol = Chem.RemoveHs(_to_align_mol)
    optimize_rotatable_bonds(mol=_to_align_mol, true_mol=align_mol, rotatable_bonds=rotatable_bonds, 
        atomMap=[(new_atom_idx, old_atom_idx) for new_atom_idx, old_atom_idx in new_atom_idx_2_old_atom_idx.items()], 
        popsize=15, maxiter=15)
    return  _to_align_mol

def read_sdf(sdf_file):
    supp = Chem.SDMolSupplier(sdf_file)
    mol = [mol for mol in supp if mol][0]
    return mol

def write_sdf(mol, path):
    w = Chem.SDWriter(path)
    w.write(mol)
    w.close()

mol0 = Chem.MolFromSmiles("BrC1=CC=C2C(C3=NC(C(N)=O)=CN3CCO2)=C1")
mol1 = AllChem.AddHs(mol0)
generate_conformer(mol0)
mol0 = Chem.RemoveAllHs(mol0)

# print(mol0.GetConformer().GetPositions().astype(np.float32)[:5])
# print((mol0.GetConformer().GetPositions().astype(np.float32) + np.array([(5,5,5)])).astype(np.float64))

mol0.GetConformer().SetPositions((mol0.GetConformer().GetPositions().astype(np.float32) + np.array([(10,10,10)])).astype(np.float64))



# mol1 = deepcopy(mol0)
mol1 = Chem.MolFromSmiles("BrC1=CC2=C(C=C1)OCCC3=C2C=C(C(N)=O)N=C3")
mol1.RemoveAllConformers()
mol1 = AllChem.AddHs(mol1)
generate_conformer(mol1)
mol1 = Chem.RemoveHs(mol1, sanitize=True)

rotatable_bonds = get_torsion_angles(mol1)

rotatable_bonds
Chem.MolToSmiles(mol0, canonical=False), Chem.MolToSmiles(mol1, canonical=False)



# print(mol1.GetConformer().GetPositions().astype(np.float32)[:5])
write_sdf(mol0, "/home/luotian/HelixSyn_v2/tmp/0.sdf")
write_sdf(mol1, "/home/luotian/HelixSyn_v2/tmp/1.sdf") # rdkit
# print(mol0.GetConformer().GetPositions().astype(np.float32)[:5])
# print(mol1.GetConformer().GetPositions().astype(np.float32)[:5])

optimize_rotatable_bonds(mol1, mol0, rotatable_bonds, atomMap=[(0,0), (1, 1), (2, 17), (3, 5), (4, 4), (5, 3), (6, 2), (7, 16), (8, 15), (9, 14), (14, 9), (15, 10), (16, 11)], popsize=15, maxiter=15)
# print(mol1.GetConformer().GetPositions().astype(np.float32)[:5])
write_sdf(mol1, "/home/luotian/HelixSyn_v2/tmp/2.sdf")
