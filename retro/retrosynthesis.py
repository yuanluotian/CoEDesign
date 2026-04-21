from joblib import Parallel, delayed

import random
import itertools
from tqdm import tqdm
from rdkit import Chem
from copy import deepcopy
from rdkit.Chem import AllChem, rdChemReactions

from rdkit import RDLogger

RDLogger.DisableLog('rdApp.*')

from retro.vector import MolNode, RxnNode, SynthesisRoute
from utils.tools import tokenize
# from utils.rdchiral.template_extractor import extract_from_reaction


def SetAtomProp(atom, prop_name, value):
    if atom.HasProp(prop_name):
        atom.ClearProp(prop_name)
    atom.SetProp(prop_name, str(value))

def GetAtomIntProp(atom, prop_name):
    if atom.HasProp(prop_name):
        return int(atom.GetProp(prop_name))
    else:
        return None

def cano_smarts(smr):
    mol = Chem.MolFromSmarts(smr)
    _smr = Chem.MolToSmarts(mol)
    return _smr

def cano_tpl(tpl):
    prod, reacts = tpl.split(">>")
    return cano_smarts(prod) + ">>" + cano_smarts(reacts)

def reverse_tpl(tpl):
    return ">>".join([x for x in tpl.split(">>")][::-1])


def get_pseudo_cut_off_bonds(mol):
    mol = deepcopy(mol)
    ri = list(mol.GetRingInfo().AtomRings())
    for i in range(3):
        r_atoms = []
        for t in ri:
            f = False
            for l in r_atoms:
                if set(l) & set(t):
                    l.extend(list(t))
                    f = True
                    break
            if not f:
                r_atoms.append(list(t))
        ri = [list(set(l)) for l in r_atoms]
        atoms_in_rings = ri

    for atom in mol.GetAtoms():
        atom.SetProp('TAG', "")
        # atom.SetProp('ROUTE_INK', str(atom.GetIdx()+1))
        # atom.SetProp("IN_RING", str(0))
        # atom.SetProp("SPECIAL", str(0))
        # ink+=1

    for bond in mol.GetBonds():
        bond.SetProp("TAG", "")

    ri = [list(set(l)) for l in r_atoms]

    atoms_in_rings = ri
    
    for i, atoms_in_ring in enumerate(atoms_in_rings):
        for atom_index in atoms_in_ring:
            atom = mol.GetAtomWithIdx(atom_index)
            atom.SetProp("TAG", "RING{}_0".format(i))

    for _ in range(3):
        for a in mol.GetAtoms():
            if "RING" in a.GetProp("TAG"):
                for e_a in a.GetNeighbors():
                    if "RING" in e_a.GetProp("TAG"): continue
                    if mol.GetBondBetweenAtoms(a.GetIdx(), e_a.GetIdx()).GetBondType() != Chem.BondType.SINGLE:
                        e_a.SetProp("TAG", "RING{}_1".format(a.GetProp("TAG")[4]))

    around_ring_breakable_bonds = []
    for bond in mol.GetBonds():
        a_0, a_1 = bond.GetBeginAtom(), bond.GetEndAtom()
        if "RING" in a_0.GetProp("TAG") and "RING" not in a_1.GetProp("TAG"):
            around_ring_breakable_bonds.append((a_0.GetIdx(), a_1.GetIdx()))
            bond.SetProp("TAG", "AROUND_RING_BREAK")
        elif "RING" not in a_0.GetProp("TAG") and "RING" in a_1.GetProp("TAG"):
            around_ring_breakable_bonds.append((a_0.GetIdx(), a_1.GetIdx()))
            bond.SetProp("TAG", "AROUND_RING_BREAK")
        elif "RING" in a_0.GetProp("TAG") and "RING" in a_1.GetProp("TAG") and a_0.GetProp("TAG")[4]!=a_1.GetProp("TAG")[4]:
            around_ring_breakable_bonds.append((a_0.GetIdx(), a_1.GetIdx()))
            bond.SetProp("TAG", "AROUND_RING_BREAK")

    FGs = [
        "C=[N+]([O-])O",
        "C=[N+](C)O",
        "OS(=O)(=O)O",
        "OS(=O)(=O)N",
        "OS(=O)(=N)O",
        "NS(=O)(=O)N",
        "S(=O)(=O)N",
        "S(=O)(=O)O",
        "OS(=O)O",
        "OS(=O)N",
        "NS(=O)N",
        "OS(=N)O",
        "OP(=O)(=O)O",
        "OP(=O)(=O)N",
        "OP(=O)(=N)O",
        "NP(=O)(=O)N",
        "OP(=O)O",
        "OP(=O)N",
        "NP(=O)N",
        "OP(=N)O",
        "C(=O)OC(=O)",
        "C(=N)OC(=O)",
        "C(=O)NC(=O)",
        "C(=N)OC(=N)",
        "C(=O)NC(=N)",
        "C(=N)NC(=N)",
        "OC(=O)O",
        "OC(=N)O",
        "OC(=O)N",
        "OC(=N)N",
        "NC(=O)N",
        "NC(=N)N",
        "NC(=S)N",
        "C(=O)N",
        "C(=O)O",
        "C(=O)F",
        "C(=O)[Cl]",
        "C(=O)[Br]",
        "C(=O)I",
        "C(=O)S",
        "C(=S)O",
        "C(F)(F)F",
        "C([Cl])([Cl])[Cl]",
        "C([Br])([Br])[Br]",
        "C([Br])(F)F",
        "C([Cl])(F)F",
        "C(F)F",
        "C([Cl])[Cl]",
        "C([Br])[Br]",
        "C(I)I",
        "FC[Cl]",
        "FC[Br]",
        "FCI",
        "[Cl]C[Br]",
        "[Cl]CI",
        "OCCOCCO",
        "OCCNCCO",
        "NCCO",
        "OCCO",
        "NCCN",
        "N=[N+]=N",
    ]

    for i, FG in enumerate(FGs):
        FG_mol = Chem.MolFromSmiles(FG)
        for _atom_idxs in mol.GetSubstructMatches(FG_mol):
            if all("RING" not in mol.GetAtomWithIdx(_i).GetProp("TAG") for _i in _atom_idxs):
                for _i in _atom_idxs:
                    mol.GetAtomWithIdx(_i).SetProp("TAG", "FG_{}".format(i))

    around_FG_breakable_bonds = []
    for bond in mol.GetBonds():
        if bond.GetProp("TAG") != "AROUND_RING_BREAK":
            a_0, a_1 = bond.GetBeginAtom(), bond.GetEndAtom()
            if "RING" in a_0.GetProp("TAG") or "RING" in a_1.GetProp("TAG"): continue
            if a_0.GetProp("TAG") !=a_1.GetProp("TAG"):
                around_FG_breakable_bonds.append((a_0.GetIdx(), a_1.GetIdx()))
                bond.SetProp("TAG", "AROUND_FG_BREAK")

    for bond in mol.GetBonds():
        if "BREAK" in bond.GetProp("TAG"): continue
        a_0, a_1 = bond.GetBeginAtom(), bond.GetEndAtom()
        if "RING" in a_0.GetProp("TAG") or "RING" in a_1.GetProp("TAG"): continue
        if "FG" in a_0.GetProp("TAG") or "FG" in a_1.GetProp("TAG"): continue
        if bond.GetBondType() != Chem.BondType.SINGLE:
            a_0.SetProp("TAG", "SPECIAL_BOND")
            a_1.SetProp("TAG", "SPECIAL_BOND")

    for atom in mol.GetAtoms():
        if atom.GetProp("TAG")=="" and atom.GetAtomicNum()!=6:
            atom.SetProp("TAG", "SPECIAL_ATOM")

    special_breakable_bonds = []
    for bond in mol.GetBonds():
        if bond.GetProp("TAG") != "AROUND_RING_BREAK" and bond.GetProp("TAG") != "AROUND_FG_BREAK":
            a_0, a_1 = bond.GetBeginAtom(), bond.GetEndAtom()
            if "RING" in a_0.GetProp("TAG") and "RING" in a_1.GetProp("TAG"): continue
            if "FG" in a_0.GetProp("TAG") and "FG" in a_1.GetProp("TAG"): continue
            if a_0.GetProp("TAG") == a_1.GetProp("TAG"): continue
            if "SPECIAL" in a_0.GetProp("TAG") and "SPECIAL" in a_1.GetProp("TAG"): continue
            special_breakable_bonds.append((a_0.GetIdx(), a_1.GetIdx()))
            bond.SetProp("TAG", "SPECIAL_BREAK")

    breakable_bonds = around_FG_breakable_bonds + around_ring_breakable_bonds + special_breakable_bonds

    breakable_bonds = list(set([tuple(sorted(l)) for l in breakable_bonds]))

    return breakable_bonds


def break_one_bond(__mol):
    _mol = deepcopy(__mol)
    _atom_map2route_ink = {}
    for _a in _mol.GetAtoms():
        _a.SetAtomMapNum(_a.GetIdx()+1)
        if _a.HasProp("ROUTE_INK"):
            _atom_map2route_ink[_a.GetAtomMapNum()] = int(_a.GetProp("ROUTE_INK"))

    _prod_smi = Chem.MolToSmiles(_mol)
    _rwmol = Chem.RWMol(_mol)
    _breakable_bonds = []
    for _b in _mol.GetBonds():
        if _b.GetProp("BREAK_PRIOR")!="":
            _breakable_bonds.append(((_b.GetBeginAtom().GetIdx(), _b.GetEndAtom().GetIdx()), float(_b.GetProp("BREAK_PRIOR"))))
    if not _breakable_bonds:
        return None, None, None, None
    _a0, _a1 = min(_breakable_bonds, key=lambda x: x[1])[0]
    __a0, __a1 = _a0, _a1
    # if random_pattern=="None":
    #     _a0, _a1 = min(_breakable_bonds, key=lambda x: x[1])[0]
    # elif random_pattern=="Distance":
    #     _a0, _a1 = random.choices(_breakable_bonds, weights=[1/(x[1]** (1 / 3)+1) for x in _breakable_bonds], k=1)[0][0]
    # elif random_pattern=="Random":
    #     _a0, _a1 = random.choices(_breakable_bonds, k=1)[0][0]
    # else:
    #     raise ValueError("random_pattern must be one of ['None', 'Distance', 'Random']")
    _breakable_bonds_next = {}
    for _b in _mol.GetBonds():
        if _b.GetProp("BREAK_PRIOR")!="":
            if _b.GetBeginAtom().GetIdx() not in [_a0, _a1] or _b.GetEndAtom().GetIdx() not in [_a0, _a1]:
                _breakable_bonds_next[(_b.GetBeginAtom().GetAtomMapNum(), _b.GetEndAtom().GetAtomMapNum())] = _b.GetProp("BREAK_PRIOR")
                _breakable_bonds_next[(_b.GetEndAtom().GetAtomMapNum(), _b.GetBeginAtom().GetAtomMapNum())] = _b.GetProp("BREAK_PRIOR")
    _rwmol.RemoveBond(_a0, _a1)
    _rwmol.GetAtomWithIdx(_a0).SetProp("ATOM0", "")
    _rwmol.GetAtomWithIdx(_a1).SetProp("ATOM1", "")
    _a0_connect = Chem.Atom(85)
    _a0_connect.SetProp("NEW_ATOM0", "")
    _a1_connect = Chem.Atom(85)
    _a1_connect.SetProp("NEW_ATOM1", "")
    _rwmol.AddAtom(_a0_connect)
    _rwmol.AddAtom(_a1_connect)
    for _a in _rwmol.GetAtoms():
        if _a.HasProp("ATOM0"):
            _a0 = _a.GetIdx()
            _a0_an = _a.GetAtomicNum()
        if _a.HasProp("ATOM1"):
            _a1 = _a.GetIdx()
            _a1_an = _a.GetAtomicNum()
        if _a.HasProp("NEW_ATOM0"):
            _a0_connect = _a.GetIdx()
        if _a.HasProp("NEW_ATOM1"):
            _a1_connect = _a.GetIdx()
    _rwmol.AddBond(_a0, _a0_connect, Chem.BondType.SINGLE)
    _rwmol.AddBond(_a1, _a1_connect, Chem.BondType.SINGLE)
    assert _rwmol.GetAtomWithIdx(_a0).HasProp("ATOM0") and _rwmol.GetAtomWithIdx(_a1).HasProp("ATOM1")
    _broken_bond = (_rwmol.GetAtomWithIdx(_a0).GetAtomMapNum(), _rwmol.GetAtomWithIdx(_a1).GetAtomMapNum())
    _reactants_smi = Chem.MolToSmiles(_rwmol)

    _reaction = {'_id': 0, 'reactants': _reactants_smi, 'products': _prod_smi}
    """
    Attention here
    """
    # _template = extract_from_reaction(_reaction)
    _template = {}
    # print(_template['reaction_smarts'])
    _template['reaction_smarts'] = "[#{}:1]-[#{}:2]>>[#{}:1]-[#85].[#{}:2]-[#85]".format(_a0_an, _a1_an, _a0_an, _a1_an)
    # print(_template['reaction_smarts'])
    # _template = extract_tpl_from_reaction(_reaction)
    # print(_template['reaction_smarts'])
    # exit()
    _tpl = cano_tpl(_template['reaction_smarts'])
    _tpl = reverse_tpl(_tpl)
    _m0, _m1 = _reactants_smi.split(".")
    _m0, _m1 = Chem.MolFromSmiles(_m0), Chem.MolFromSmiles(_m1)
    if _m0 is None or _m1 is None: return None, None, None, None
    __broken_bond = [None, None]
    for _b in _m0.GetBonds():
        if (_b.GetBeginAtom().GetAtomMapNum(), _b.GetEndAtom().GetAtomMapNum()) in _breakable_bonds_next:
            _b.SetProp("BREAK_PRIOR", _breakable_bonds_next[(_b.GetBeginAtom().GetAtomMapNum(), _b.GetEndAtom().GetAtomMapNum())])
        else:
            _b.SetProp("BREAK_PRIOR", "")
    for _b in _m1.GetBonds():
        if (_b.GetBeginAtom().GetAtomMapNum(), _b.GetEndAtom().GetAtomMapNum()) in _breakable_bonds_next:
            _b.SetProp("BREAK_PRIOR", _breakable_bonds_next[(_b.GetBeginAtom().GetAtomMapNum(), _b.GetEndAtom().GetAtomMapNum())])
        else:
            _b.SetProp("BREAK_PRIOR", "")
    for _a in _m0.GetAtoms():
        if _a.GetAtomMapNum() in _broken_bond: __broken_bond[0] = _a.GetIdx()
        if _a.GetAtomicNum()==85: 
            _a.SetAtomMapNum(0)
            continue
        SetAtomProp(_a, "ROUTE_INK", _atom_map2route_ink[_a.GetAtomMapNum()])
        SetAtomProp(_a, "MOL_INK", _atom_map2route_ink[_a.GetAtomMapNum()])
        _a.SetAtomMapNum(0)
    for _a in _m1.GetAtoms():
        if _a.GetAtomMapNum() in _broken_bond: __broken_bond[1] = _a.GetIdx()
        if _a.GetAtomicNum()==85: 
            _a.SetAtomMapNum(0)
            continue
        SetAtomProp(_a, "ROUTE_INK", _atom_map2route_ink[_a.GetAtomMapNum()])
        SetAtomProp(_a, "MOL_INK", _atom_map2route_ink[_a.GetAtomMapNum()])
        _a.SetAtomMapNum(0)
    return _tpl, _m0, _m1, ((__a0, __a1), tuple(__broken_bond))

def pseudo_retrosynthesis(mol, center):
    breakable_bonds = get_pseudo_cut_off_bonds(mol)
    distance_m = Chem.rdmolops.GetDistanceMatrix(mol)
    breakable_bonds = sorted(breakable_bonds, key=lambda x: sum(distance_m[x[0]][a_index]+distance_m[x[1]][a_index] for a_index in center))
    root_mol = deepcopy(mol)
    ink = 1
    for atom in root_mol.GetAtoms():
        atom.SetProp('MOL_INK', str(atom.GetIdx()+1))
        atom.SetProp('ROUTE_INK', str(atom.GetIdx()+1))
        ink+=1
    for b in root_mol.GetBonds():
        b.SetProp("BREAK_PRIOR", "")    
    for i, (a0, a1) in enumerate(breakable_bonds):
        root_mol.GetBondBetweenAtoms(a0, a1).SetProp("BREAK_PRIOR", str(sum(distance_m[a0][a_index]+distance_m[a1][a_index] for a_index in center)))
    
    route_root_node = MolNode.init_from(Chem.MolToSmiles(root_mol), root_mol, 0)
    route_nodes = [route_root_node]
    atom_info = {}
    p2c = {route_root_node.get_id(): []}
    c2p = {route_root_node.get_id(): None}

    q = [(root_mol, route_root_node.get_id())]
    while q:
        mol, parent_id = q[0]
        q = q[1:]
        tpl, m0, m1, broken_bond = break_one_bond(mol)
        if tpl==None: continue
        rxn_n = RxnNode.init_from(tpl, len(route_nodes), broken_bond)
        mol0_n = MolNode.init_from(Chem.MolToSmiles(m0), m0, len(route_nodes)+1)
        mol1_n = MolNode.init_from(Chem.MolToSmiles(m1), m1, len(route_nodes)+2)
        route_nodes.extend([rxn_n, mol0_n, mol1_n])
        q.extend([(m0, mol0_n.get_id()), (m1, mol1_n.get_id())])
        p2c[parent_id].append(rxn_n.get_id())
        p2c[rxn_n.get_id()] = [mol0_n.get_id(), mol1_n.get_id()]
        p2c[mol0_n.get_id()] = []
        p2c[mol1_n.get_id()] = []
        c2p[rxn_n.get_id()] = parent_id
        c2p[mol0_n.get_id()] = rxn_n.get_id()
        c2p[mol1_n.get_id()] = rxn_n.get_id()

    atom_map_info = {}
    for n in route_nodes:
        if n.is_mol:
            mol_ink = 1
            for a in n.GetAtoms():
                SetAtomProp(a, "MOL_INK", str(mol_ink))
                mol_ink+=1
                if a.HasProp("ROUTE_INK"):
                    route_ink = int(a.GetProp("ROUTE_INK"))
                    if route_ink not in atom_map_info:
                        atom_map_info[route_ink] = []
                    atom_map_info[route_ink].append((n.get_id(), int(a.GetProp("MOL_INK"))))

    for n in route_nodes:
        if n.is_mol:
            for a in n.GetAtoms():
                if not a.HasProp("ROUTE_INK"):
                    route_ink = len(atom_map_info)+1
                    assert route_ink not in atom_map_info
                    atom_map_info[route_ink] = [(n.get_id(), int(a.GetProp("MOL_INK")))]
                    SetAtomProp(a, "ROUTE_INK", str(route_ink))

    route = SynthesisRoute()
    route.nodes = route_nodes
    route.root_index = 0
    route.p2c = p2c
    route.c2p = c2p
    route.atom_map_info = atom_map_info
    route.depth = route.backpropagation_depth(route.get_root_id())
    route.backpropagation_node(route.get_root_id())
    route.convert_broken_bond_to_route_inks()
    return route

def process_tpl(tpl):
    prod, _, reacts = tpl.split(">")
    prod_mol = Chem.MolFromSmarts(prod)
    reacts_mol = Chem.MolFromSmarts(reacts)
    prod_atom_map2atom_idx = {a.GetAtomMapNum(): a.GetIdx() for a in prod_mol.GetAtoms()}
    reacts_atom_map2atom_idx = {a.GetAtomMapNum(): a.GetIdx() for a in reacts_mol.GetAtoms()}

    broken_bonds = []

    for bond in prod_mol.GetBonds():
        atom0, atom1 = bond.GetBeginAtom(), bond.GetEndAtom()
        _bond = reacts_mol.GetBondBetweenAtoms(reacts_atom_map2atom_idx[atom0.GetAtomMapNum()], reacts_atom_map2atom_idx[atom1.GetAtomMapNum()])
        if _bond == None:
            broken_bonds.append((atom0.GetIdx(), atom1.GetIdx()))

    broken_bond = broken_bonds[0]

    return (tpl, prod_mol, reacts_mol, broken_bond)

# def single_step(__mol, center_route_inks):
#     _mol = deepcopy(__mol)
#     _atom_map2route_ink = {}
#     for _a in _mol.GetAtoms():
#         _a.SetAtomMapNum(_a.GetIdx()+1)
#         if _a.HasProp("ROUTE_INK"):
#             _atom_map2route_ink[_a.GetAtomMapNum()] = int(_a.GetProp("ROUTE_INK"))

#     _prod_smi = Chem.MolToSmiles(_mol)
#     _rwmol = Chem.RWMol(_mol)
#     _breakable_bonds = []
#     for _b in _mol.GetBonds():
#         if _b.GetProp("BREAK_PRIOR")!="":
#             _breakable_bonds.append(((_b.GetBeginAtom().GetIdx(), _b.GetEndAtom().GetIdx()), float(_b.GetProp("BREAK_PRIOR"))))
#     if not _breakable_bonds:
#         return None, None, None
#     _a0, _a1 = min(_breakable_bonds, key=lambda x: x[1])[0]

def RunReaction(tpl, reactants):

    rxn = AllChem.ReactionFromSmarts(tpl)
    rdChemReactions.ChemicalReaction.Initialize(rxn)
    ps = []
    for _reactants in itertools.permutations(reactants):
        for p in rxn.RunReactants(_reactants):
            ps.append((_reactants, p))

    reaction_atom_map = {}
    for ri in range(rxn.GetNumReactantTemplates()):
        rt = rxn.GetReactantTemplate(ri)
        for atom in rt.GetAtoms():
            if atom.GetAtomMapNum():
                reaction_atom_map[atom.GetAtomMapNum()] = ri

    new_ps = []

    for _reactants, p in ps: 
        try:
            new_p = []
            for m in p:
                atom_records = {}
                for atom in m.GetAtoms():
                    atom_props = atom.GetPropsAsDict(False, False)
                    atom_records[atom.GetIdx()] = {"AN": atom.GetAtomicNum()}
                    atom.SetAtomMapNum(atom.GetIdx() + 1)
                    if "MOL_INK" in atom_props:
                        atom_records[atom.GetIdx()]["MOL_INK"] = atom_props["MOL_INK"]
                        atom_records[atom.GetIdx()]["ROUTE_INK"] = atom_props["ROUTE_INK"]
                        if "TMP_ROUTE_INDEX" in atom_props:
                            atom_records[atom.GetIdx()]["TMP_ROUTE_INDEX"] = atom_props["TMP_ROUTE_INDEX"]
                    elif "old_mapno" in atom_props:
                        old_mol = _reactants[reaction_atom_map[atom_props["old_mapno"]]]
                        old_atom_props = old_mol.GetAtomWithIdx(atom_props["react_atom_idx"]).GetPropsAsDict(False, False)
                        atom_records[atom.GetIdx()]["MOL_INK"] = old_atom_props["MOL_INK"]
                        atom_records[atom.GetIdx()]["ROUTE_INK"] = old_atom_props["ROUTE_INK"]
                        if "TMP_ROUTE_INDEX" in old_atom_props:
                            atom_records[atom.GetIdx()]["TMP_ROUTE_INDEX"] = old_atom_props["TMP_ROUTE_INDEX"]
                m = Chem.MolFromSmiles(Chem.MolToSmiles(m))
                for atom in m.GetAtoms():
                    _d = atom_records[atom.GetAtomMapNum()-1]
                    atom.SetAtomMapNum(0)
                    assert _d['AN'] == atom.GetAtomicNum()
                    if "MOL_INK" in _d:
                        atom.SetProp("MOL_INK", str(_d["MOL_INK"]))
                    if "ROUTE_INK" in _d:
                        atom.SetProp("ROUTE_INK", str(_d["ROUTE_INK"]))
                    if "TMP_ROUTE_INDEX" in _d:
                        atom.SetProp("TMP_ROUTE_INDEX", str(_d["TMP_ROUTE_INDEX"]))
                new_p.append(m)
            new_ps.append(tuple(new_p))
        except: continue
    return new_ps

def extract_broken_bonds(prod_mol, react_mols):
    broken_bonds = []
    react_mol_bonds = [
        tuple(sorted((
            b.GetBeginAtom().GetProp("MOL_INK") if b.GetBeginAtom().HasProp("MOL_INK") else "",
            b.GetEndAtom().GetProp("MOL_INK") if b.GetEndAtom().HasProp("MOL_INK") else ""
        ))) for m in react_mols for b in m.GetBonds()]
    for bond in prod_mol.GetBonds():
        atom0, atom1 = bond.GetBeginAtom(), bond.GetEndAtom()
        b = tuple(sorted((atom0.GetProp("MOL_INK"), atom1.GetProp("MOL_INK"))))
        if b in react_mol_bonds: continue
        else:
            broken_bonds.append(tuple(sorted((atom0.GetIdx(), atom1.GetIdx()))))
    return list(set(broken_bonds))

def get_mol_ring_num(_mol):
    ri = list(_mol.GetRingInfo().AtomRings())
    return len(ri)

def is_material(mol):
    if mol.GetNumAtoms()<=6: return True
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    if atoms.count(6)<=4: return True
    ri = list(mol.GetRingInfo().AtomRings())
    if len(ri)<=1 and mol.GetNumAtoms() - len(set([x for l in ri for x in l])) <=4: return True
    if atoms.count(8) + atoms.count(9) + atoms.count(7) + atoms.count(17) <2: return True
    return False

def single_step_0(mol, tpls):
    if is_material(mol): return []
    _mol = deepcopy(mol)
    new_mol_ink = 1
    for _a in _mol.GetAtoms():
        if _a.HasProp("ROUTE_INK"):
            _a.SetAtomMapNum(int(_a.GetProp("ROUTE_INK")))
        _a.SetProp("MOL_INK", str(new_mol_ink))
        new_mol_ink += 1
    # _smi_wm = Chem.MolToSmiles(_mol)
    prod_tokens = tokenize(Chem.MolToSmiles(_mol))
    res = []
    for i, tpl in enumerate(tpls):
        reacts_list = RunReaction(tpl, (_mol, ))
        for reacts in reacts_list:
            broken_bonds = extract_broken_bonds(_mol, reacts, )
            if len(broken_bonds)!=1: continue
            broken_bond = broken_bonds[0]
            react0, react1 = reacts
            react0 = deepcopy(react0)
            react1 = deepcopy(react1)
            for a in react0.GetAtoms():
                if a.HasProp("ROUTE_INK"):
                    a.SetAtomMapNum(int(a.GetProp("ROUTE_INK")))
            for a in react1.GetAtoms():
                if a.HasProp("ROUTE_INK"):
                    a.SetAtomMapNum(int(a.GetProp("ROUTE_INK")))
            # _smi_react0 = Chem.MolToSmiles(react0)
            # _smi_react1 = Chem.MolToSmiles(react1)
            # _retro_tpl = extract_from_reaction({
            #     "_id": 0, "reactants": _smi_react0+"."+_smi_react1, "products": _smi_wm
            # })['reaction_smarts']
            # _reversed_retro_tpl = extract_from_reaction({
            #     "_id": 0, "products": _smi_react0+"."+_smi_react1, "reactants": _smi_wm
            # })['reaction_smarts']
            res.append(
                {
                    "pure tpl": tpl, 
                    # "retro tpl": _retro_tpl, 
                    # "reversed retro tpl": _reversed_retro_tpl, 
                    "broken bond": broken_bond, 
                    "reactants": reacts,
                    "prod_tokens": prod_tokens,
                    "reacts_tokens": tokenize(".".join([Chem.MolToSmiles(react) for react in reacts])),
                    "ring info": tuple([get_mol_ring_num(react) for react in reacts]),
                })
            # except:
            #     continue
    return res

def single_step_1(fmt, fmt_inp_batch):
    for d in fmt_inp_batch:
        d['fmt score'] = 0.0

def batch_single_step(single_step_batch, tpls, num_cores, fmt):
    # tpl_info_batch = []
    # for mol, parent_id, center_route_inks in tqdm(single_step_batch):
    #     tpl_info_batch.append(single_step_0(mol, tpls))
    # print([len(l) for l in tpl_info_batch])

    tpl_info_batch = Parallel(n_jobs=num_cores, backend='threading')(delayed(single_step_0)(deepcopy(mol), tpls) for mol, _, _ in tqdm(single_step_batch, desc="Run TPLs"))

    def _flatten(tpl_info_batch):
        batch, _index = [], {}
        for i, l in enumerate(tpl_info_batch):
            for j, x in enumerate(l):
                _index[len(batch)] = (i, j)
                batch.append(x)
        return batch, _index
    
    fmt_inp_batch, _ = _flatten(tpl_info_batch)

    single_step_1(fmt, fmt_inp_batch)

    def _min_item(_d):
        return (_d['center distance'], abs(_d['ring info'][0] - _d['ring info'][1]), )

    ret = []
    for (mol, _parent_id, center_route_inks), tpl_infos in zip(single_step_batch, tpl_info_batch):
        # if mol.GetNumAtoms()<=
        distance_m = Chem.rdmolops.GetDistanceMatrix(mol)
        center_idxs = [a.GetIdx() for a in mol.GetAtoms() if a.HasProp("ROUTE_INK") and int(a.GetProp("ROUTE_INK")) in center_route_inks]
        for tpl_info in tpl_infos:
            (a0, a1) = tpl_info['broken bond']
            tpl_info['center distance'] = sum(distance_m[a0][a_index]+distance_m[a1][a_index] for a_index in center_idxs)
        if len(tpl_infos)==0: 
            ret.append({})
        else:
            _d = min(tpl_infos, key=_min_item)
            _d['parent id'] = _parent_id
            ret.append(_d)
    return ret

def batch_retrosynthesis(mols, centers, tpls, num_cores, fmt):

    flow_buffer = []

    for index, (mol, center) in enumerate(zip(mols, centers)):
        root_mol = deepcopy(mol)
        ink = 1
        center_route_inks = [idx+1 for idx in center]
        for atom in root_mol.GetAtoms():
            atom.SetProp('MOL_INK', str(atom.GetIdx()+1))
            atom.SetProp('ROUTE_INK', str(atom.GetIdx()+1))
            ink+=1
        
        route_root_node = MolNode.init_from(Chem.MolToSmiles(root_mol), root_mol, 0)
        route_nodes = [route_root_node]
        atom_info = {}
        p2c = {route_root_node.get_id(): []}
        c2p = {route_root_node.get_id(): None}

        q = [(root_mol, route_root_node.get_id())]

        flow_buffer.append(
            {
                "index": index,
                "center_route_inks": center_route_inks,            
                "route_nodes": route_nodes,
                "p2c": p2c,
                "c2p": c2p,
                "q_0": q,
                "q_1": []
            }
        )

    def _flatten():
        single_step_batch, single_step_batch_inds = [], {}
        for _d in flow_buffer:
            q = _d['q_0']
            for _mol, _parent_id in q:
                single_step_batch_inds[len(single_step_batch)] = _d['index']
                single_step_batch.append((_mol, _parent_id, _d['center_route_inks']))
        return single_step_batch, single_step_batch_inds

    def _recovery(_single_step_outputs, _single_step_batch_inds):
        for i, _single_step_output in enumerate(_single_step_outputs):
            if _single_step_output:
                flow_buffer[_single_step_batch_inds[i]]['q_1'].append(_single_step_output)

    _depth = 0

    while any(_d['q_0'] for _d in flow_buffer):
        single_step_batch, single_step_batch_inds = _flatten()
        if _depth<=5:
            single_step_outputs = batch_single_step(single_step_batch, tpls, num_cores, fmt)
        else:
            single_step_outputs = [{} for _ in single_step_batch]
        _recovery(single_step_outputs, single_step_batch_inds)
        for _d in flow_buffer:
            new_q_0 = []
            route_nodes = _d['route_nodes']
            p2c = _d['p2c']
            c2p = _d['c2p']
            for _x in _d['q_1']:
                parent_id = _x['parent id']
                pure_tpl = _x['pure tpl']
                m0, m1 = _x['reactants']
                broken_bond = _x['broken bond']

                rxn_n = RxnNode.init_from(pure_tpl, len(route_nodes))
                mol0_n = MolNode.init_from(Chem.MolToSmiles(m0), m0, len(route_nodes)+1)
                mol1_n = MolNode.init_from(Chem.MolToSmiles(m1), m1, len(route_nodes)+2)
                route_nodes.extend([rxn_n, mol0_n, mol1_n])
                new_q_0.extend([(m0, mol0_n.get_id()), (m1, mol1_n.get_id())])
                p2c[parent_id].append(rxn_n.get_id())
                p2c[rxn_n.get_id()] = [mol0_n.get_id(), mol1_n.get_id()]
                p2c[mol0_n.get_id()] = []
                p2c[mol1_n.get_id()] = []
                c2p[rxn_n.get_id()] = parent_id
                c2p[mol0_n.get_id()] = rxn_n.get_id()
                c2p[mol1_n.get_id()] = rxn_n.get_id()
            _d['q_0'] = new_q_0
            _d['q_1'] = []
        _depth += 1

    ret = []

    for _d in flow_buffer:
        atom_map_info = {}
        route_nodes = _d['route_nodes']
        p2c = _d['p2c']
        c2p = _d['c2p']


        for n in route_nodes:
            if n.is_mol:
                mol_ink = 1
                for a in n.GetAtoms():
                    SetAtomProp(a, "MOL_INK", str(mol_ink))
                    mol_ink+=1
                    if a.HasProp("ROUTE_INK"):
                        route_ink = int(a.GetProp("ROUTE_INK"))
                        if route_ink not in atom_map_info:
                            atom_map_info[route_ink] = []
                        atom_map_info[route_ink].append((n.get_id(), int(a.GetProp("MOL_INK"))))

        for n in route_nodes:
            if n.is_mol:
                for a in n.GetAtoms():
                    if not a.HasProp("ROUTE_INK"):
                        route_ink = len(atom_map_info)+1
                        assert route_ink not in atom_map_info
                        atom_map_info[route_ink] = [(n.get_id(), int(a.GetProp("MOL_INK")))]
                        SetAtomProp(a, "ROUTE_INK", str(route_ink))

        route = SynthesisRoute()
        route.nodes = route_nodes
        route.root_index = 0
        route.p2c = p2c
        route.c2p = c2p
        route.atom_map_info = atom_map_info
        route.depth = route.backpropagation_depth(route.get_root_id())
        route.backpropagation_node(route.get_root_id())

        ret.append(route)

    return ret

def batch_pseudo_retrosynthesis(mols, centers, num_cores):
    return Parallel(n_jobs=num_cores, backend="threading")(delayed(pseudo_retrosynthesis)(mol, center) for mol, center in tqdm(zip(mols, centers), total=len(mols), desc="retrosynthesis"))

if __name__=="__main__":

    # tpls = open("/home/luotian/HelixSyn_v2/retro/pure_templates", "r").read().splitlines()


    # routes = batch_retrosynthesis(
    #     [
    #         Chem.MolFromSmiles("CSc1nc(-c2ccccc2)nc2cn[nH]c(=O)c12"),
    #         Chem.MolFromSmiles("Cc1ccc(OCCCNC(=O)NCc2ccc3c(c2)OCO3)cc1"),
    #         Chem.MolFromSmiles("CC(=O)C(C)n1cnc2scc(-c3ccc(F)cc3)c2c1=O")
    #     ],
    #     [
    #         [],
    #         [],
    #         [1,2]
    #     ],
    #     tpls,
    #     5
    # )
    # print(routes)

    routes = batch_pseudo_retrosynthesis(
        [
            Chem.MolFromSmiles("CSc1nc(-c2ccccc2)nc2cn[nH]c(=O)c12"),
            Chem.MolFromSmiles("Cc1ccc(OCCCNC(=O)NCc2ccc3c(c2)OCO3)cc1"),
            Chem.MolFromSmiles("CC(=O)C(C)n1cnc2scc(-c3ccc(F)cc3)c2c1=O")
        ],
        [
            [],
            [],
            [1,2]
        ],
        5
    )
    print(routes)