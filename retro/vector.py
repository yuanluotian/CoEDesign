import json
import random
import itertools
from rdkit import Chem
from copy import deepcopy

from rdkit.Chem import AllChem, rdChemReactions

def SetAtomProp(atom, prop_name, value):
    if atom.HasProp(prop_name):
        atom.ClearProp(prop_name)
    atom.SetProp(prop_name, str(value))

def GetAtomIntProp(atom, prop_name):
    if atom.HasProp(prop_name):
        return int(atom.GetProp(prop_name))
    else:
        return None
    
def f_tpl_n_reactants(f_tpl):
    return f_tpl.split(">>")[0].count(".")+1

def GetAtomIntProp(atom, prop_name):
    if atom.HasProp(prop_name):
        return int(atom.GetProp(prop_name))
    else:
        return None

def ClearAtomProp(atom, prop_name):
    if atom.HasProp(prop_name):
        atom.ClearProp(prop_name)

def StrictRunReaction_for_extension(tpl, reactants, _route_ink_sites_for_extension):
    ret = []
    for _route_ink in _route_ink_sites_for_extension:
        ret.extend(RunReaction(tpl, reactants, form_bond_between=(_route_ink, ), _strict_item=1))
    return ret
    
def RunReaction(tpl, reactants, form_bond_between=(None, None), _strict_item=None):
    if form_bond_between[0] is not None:
        # reactants[form_bond_between[0][0]].GetAtomWithIdx(form_bond_between[0][1]).SetProp("FORM_BOND", "")
        # reactants[form_bond_between[1][0]].GetAtomWithIdx(form_bond_between[1][1]).SetProp("FORM_BOND", "")
        __form_bond_flag = True
        _old_bonds = [tuple(sorted([b.GetBeginAtom().GetProp("ROUTE_INK"), b.GetEndAtom().GetProp("ROUTE_INK")])) for m in reactants for b in m.GetBonds()]
    else:
        __form_bond_flag = False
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

    new_ps = {
        0: [],
        1: [],
        2: []
    }

    for _reactants, p in ps: 
        new_p = []
        if __form_bond_flag: 
            assert len(p)==1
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
                    # if "FORM_BOND" in atom_props:
                    #     atom_records[atom.GetIdx()]["FORM_BOND"] = atom_props["FORM_BOND"]
                elif "old_mapno" in atom_props:
                    old_mol = _reactants[reaction_atom_map[atom_props["old_mapno"]]]
                    old_atom_props = old_mol.GetAtomWithIdx(atom_props["react_atom_idx"]).GetPropsAsDict(False, False)
                    atom_records[atom.GetIdx()]["MOL_INK"] = old_atom_props["MOL_INK"]
                    atom_records[atom.GetIdx()]["ROUTE_INK"] = old_atom_props["ROUTE_INK"]
                    if "TMP_ROUTE_INDEX" in old_atom_props:
                        atom_records[atom.GetIdx()]["TMP_ROUTE_INDEX"] = old_atom_props["TMP_ROUTE_INDEX"]
                    # if "FORM_BOND" in old_atom_props:
                    #     atom_records[atom.GetIdx()]["FORM_BOND"] = old_atom_props["FORM_BOND"]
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
                # if "FORM_BOND" in _d:
                #     atom.SetProp("FORM_BOND", str(_d["FORM_BOND"]))
            _bond_rank = 0
            if __form_bond_flag:
                for b in m.GetBonds():
                    if tuple(sorted([b.GetBeginAtom().GetProp("ROUTE_INK"), b.GetEndAtom().GetProp("ROUTE_INK")])) in _old_bonds:
                        continue
                    else:
                        __bond_rank = int(int(b.GetBeginAtom().GetProp("ROUTE_INK")) in form_bond_between) + int(int(b.GetEndAtom().GetProp("ROUTE_INK")) in form_bond_between)
                        _bond_rank = max(_bond_rank, __bond_rank)
            
            new_p.append(m)
        new_ps[_bond_rank].append(tuple(new_p))
    if len(new_ps[0])>3:
        new_ps[0] = random.sample(new_ps[0], 3)
    if len(new_ps[1])>3:
        new_ps[1] = random.sample(new_ps[1], 3)
    if len(new_ps[2])>3:
        new_ps[2] = random.sample(new_ps[2], 3)
    if _strict_item is not None:
        return new_ps[_strict_item]
    if new_ps[2]:
        return new_ps[2]
    if new_ps[1]:
        return new_ps[1]
    if new_ps[0]:
        return new_ps[0]
    return []

class MolNode:
    def __init__(self):
        self.smi = None
        self.mol = None
        self.is_mol = True
        self.is_rxn = False
        self.index = None
        self.is_leaf = False
        self.is_root = False

    def save_as_dict(self, ):
        save_info = {"smi": self.smi, "is_mol": self.is_mol, "is_rxn": self.is_rxn, "index": self.index, "is_leaf":self.is_leaf, "is_root": self.is_root}
        tmp_mol = deepcopy(self.mol)
        mol_info = {}
        for a in tmp_mol.GetAtoms():
            a.SetAtomMapNum(a.GetIdx()+1)
            mol_info[a.GetIdx()+1] = a.GetPropsAsDict(False, False)
            mol_info['smi'] = Chem.MolToSmiles(tmp_mol)
        save_info["mol_info"] = mol_info
        return save_info

    @classmethod
    def load_from_dict(cls, _d):
        n = cls()
        n.smi = _d["smi"]
        n.is_mol = _d["is_mol"]
        n.is_rxn = _d["is_rxn"]
        n.index = _d["index"]
        n.is_leaf = _d["is_leaf"]
        n.is_root = _d["is_root"]
        mol_info = _d["mol_info"]
        tmp_mol = Chem.MolFromSmiles(mol_info['smi'])
        for a in tmp_mol.GetAtoms():
            atom_info = mol_info[str(a.GetAtomMapNum())]
            for k, v in atom_info.items():
                a.SetProp(k, str(v))
            a.SetAtomMapNum(0)
        n.mol = tmp_mol
        return n

    @classmethod
    def init_from(cls, smi, mol, index):
        n = cls()
        n.smi = smi
        n.mol = mol
        n.index = index
        return n

    def copy(self, index):
        return MolNode.init_from(deepcopy(self.smi), deepcopy(self.mol), index)
        
    def __str__(self, ):
        return "MolNode({})".format(self.smi)

    def __repr__(self, ):
        return self.__str__()

    def get_id(self, ):
        return "MOL_{}".format(self.index)

    def GetAtoms(self, ):
        return self.mol.GetAtoms()


class RxnNode:
    def __init__(self):
        self.tpl = None
        self.is_mol = False
        self.is_rxn = True
        self.index = None
        self.broken_bond = None

    @classmethod
    def init_from(cls, tpl, index, broken_bond):
        n = cls()
        n.index = index
        n.tpl = tpl
        n.broken_bond = broken_bond
        return n

    def save_as_dict(self, ):
        return {"tpl": self.tpl, "is_mol": self.is_mol, "is_rxn": self.is_rxn, "index": self.index}

    @classmethod
    def load_from_dict(cls, _d):
        n = cls()
        n.tpl = _d["tpl"]
        n.is_mol = _d["is_mol"]
        n.is_rxn = _d["is_rxn"]
        n.index = _d["index"]
        return n

    def copy(self, index):
        return RxnNode.init_from(deepcopy(self.tpl), index, deepcopy(self.broken_bond))

    def __str__(self, ):
        return "RxnNode({})".format(self.tpl)

    def __repr__(self, ):
        return self.__str__()

    def get_id(self, ):
        return "RXN_{}".format(self.index)
    
class SynthesisRoute:
    def __init__(self):
        self.nodes = []
        self.root_index = None
        self.p2c = {}
        self.c2p = {}
        self.depth = None
        self.atom_map_info = {}
        self.processed_smiles = None

    def save(self, path):
        save_info = {
            "nodes": [n.save_as_dict() for n in self.nodes],
            "root_index": self.root_index,
            "p2c": self.p2c,
            "c2p": self.c2p,
            "depth": self.depth,
            "atom_map_info": self.atom_map_info,
        }
        with open(path, 'w') as f:
            json.dump(save_info, f, indent=2)

    @classmethod
    def load_node(cls, _d):
        if _d["is_mol"]:
            return MolNode.load_from_dict(_d)
        else:
            return RxnNode.load_from_dict(_d)

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            save_info = json.load(f)
        route = cls()
        route.root_index = save_info["root_index"]
        route.p2c = save_info["p2c"]
        route.c2p = save_info["c2p"]
        route.depth = save_info["depth"]
        route.atom_map_info = save_info["atom_map_info"]
        route.atom_map_info = {int(route_ink): [tuple(x) for x in l] for route_ink, l in route.atom_map_info.items()}
        route.nodes = [cls.load_node(_d) for _d in save_info["nodes"]]
        return route

    def get_root_node(self, ):
        return self.nodes[self.root_index]

    def get_root_id(self, ):
        return self.get_root_node().get_id()

    def get_root_mol(self, ):
        return self.get_root_node().mol

    def get_root_smi(self, ):
        return self.get_root_node().smi

    def get_node_by_id(self, _id):
        return self.nodes[int(_id.split("_")[1])]

    def get_node_sibling_id(self, _id):
        if not self.c2p[_id]: return None
        if len(self.p2c[self.c2p[_id]])==1: return None
        return [x for x in self.p2c[self.c2p[_id]] if x!=_id][0]

    def __str__(self, ):
        return "Route(root={}, n_nodes={}, depth={})".format(self.get_root_smi(), len(self.nodes), self.depth)
        
    def __repr__(self, ):
        return self.__str__()

    def backpropagation_depth(self, node_id):
        if not self.p2c[node_id]: return 0
        return max(self.backpropagation_depth(c_id) for c_id in self.p2c[node_id]) + 1
    
    def node_depth(self, node_id):
        if not self.c2p[node_id]: return 0
        return self.node_depth(self.c2p[node_id])+1

    def backpropagation_node(self, node_id):
        if self.c2p[node_id]==None:
            self.get_node_by_id(node_id).is_root = True
        else:
            self.get_node_by_id(node_id).is_root = False
        if not self.p2c[node_id]:
            self.get_node_by_id(node_id).is_leaf = True
        else:
            self.get_node_by_id(node_id).is_leaf = False
        for c_id in self.p2c[node_id]:
            self.backpropagation_node(c_id)

    def A_is_ancestor_of_B(self, A_id, B_id):
        if B_id==A_id: return True
        if self.p2c[A_id]==[]: return False
        return any(self.A_is_ancestor_of_B(c_id, B_id) for c_id in self.p2c[A_id])
    
    def locate_reference_leaf_nodes_in_route(self, specified_RC_atom_indexs_in_root):
        leaf_node_mol_ids = []
        for a_index in specified_RC_atom_indexs_in_root:
            a_route_ink = int(self.get_root_mol().GetAtomWithIdx(a_index).GetProp("ROUTE_INK"))
            for mol_id, mol_ink in self.atom_map_info[a_route_ink]:
                if self.get_node_by_id(mol_id).is_leaf:
                    leaf_node_mol_ids.append(mol_id)
        return leaf_node_mol_ids
    
    def locate_nodes_in_route_for_removal(self, specified_RC_atom_indexs_in_root):
        leaf_node_ids = self.locate_reference_leaf_nodes_in_route(specified_RC_atom_indexs_in_root)
        p_node_ids = []
        for _id in leaf_node_ids:
            if _id == self.get_root_id():
                continue
            flow_id = _id
            while flow_id!=self.get_root_id():
                p_node_ids.append(flow_id)
                flow_id = self.c2p[flow_id]
        p_node_ids = [x for x in p_node_ids if self.get_node_by_id(x).is_mol]
        p_node_ids = sorted(p_node_ids, key=lambda x: - self.node_depth(x))
        return p_node_ids
    
    def locate_nodes_in_route_for_replacement(self, specified_RC_atom_indexs_in_root):
        leaf_node_ids = self.locate_reference_leaf_nodes_in_route(specified_RC_atom_indexs_in_root)
        return leaf_node_ids
    
    @classmethod
    def ExtractSynthesisRouteSubTree_Keep_ROUTE_INK(cls, route, new_root_id):
        # new_root_mol_node = MolNode.init_from(new_route_smi, new_route_mol, 0)
        # new_rxn_node = RxnNode.init_from(f_tpl, 1)
        old_root_node = route.get_node_by_id(new_root_id)
        new_route_root_node = old_root_node.copy(0)
        new_atom_info = {}
        # new_route_ink = new_mol_ink = 1
        # old_route_ink2new_route_ink = {}
        new_c2p = {new_route_root_node.get_id(): None}
        new_p2c = {new_route_root_node.get_id(): []}
        new_route_nodes = [new_route_root_node]
        for a in new_route_root_node.GetAtoms():
            old_mol_ink = GetAtomIntProp(a, "MOL_INK")
            old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
            # SetAtomProp(a, "ROUTE_INK", new_route_ink)
            # SetAtomProp(a, "MOL_INK", new_mol_ink)
            new_atom_info[old_route_ink] = [(new_route_root_node.get_id(), old_mol_ink)]
            # if old_mol_ink!=None:
            #     old_route_ink2new_route_ink[old_route_ink] = new_route_ink
            # new_route_ink+=1
            # new_mol_ink+=1
        q = [(new_route_root_node.get_id(), old_child_child_id) for old_child_child_id in route.p2c[new_root_id]] # parent_new_id, child_old_id
        while q:
            parent_new_id, child_old_id = q[0]
            q = q[1:]
            child_old_node = route.get_node_by_id(child_old_id)
            child_new_node = child_old_node.copy(len(new_route_nodes))
            child_new_id = child_new_node.get_id()
            for old_child_child_id in route.p2c[child_old_id]:
                q.append((child_new_id, old_child_child_id))
            new_c2p[child_new_id] = parent_new_id
            new_p2c[parent_new_id].append(child_new_id)
            new_p2c[child_new_id] = []
            if child_new_node.is_mol:
                for a in child_new_node.GetAtoms():
                    old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                    if old_route_ink not in new_atom_info: new_atom_info[old_route_ink] = []
                    new_atom_info[old_route_ink].append((child_new_id, GetAtomIntProp(a, "MOL_INK")))
                    SetAtomProp(a, "ROUTE_INK", old_route_ink)
                    # if old_route_ink in old_route_ink2new_route_ink:
                    #     SetAtomProp(a, "ROUTE_INK", old_route_ink2new_route_ink[old_route_ink])
                    #     new_atom_info[old_route_ink2new_route_ink[old_route_ink]].append((child_new_id, GetAtomIntProp(a, "MOL_INK")))
                    # else:
                    #     SetAtomProp(a, "ROUTE_INK", new_route_ink)
                    #     new_atom_info[new_route_ink] = [(child_new_id, GetAtomIntProp(a, "MOL_INK"))]
                    #     old_route_ink2new_route_ink[old_route_ink] = new_route_ink
                    #     new_route_ink+=1
            new_route_nodes.append(child_new_node)
        new_route = cls()
        new_route.nodes = new_route_nodes
        new_route.root_index = 0
        new_route.p2c = new_p2c
        new_route.c2p = new_c2p
        new_route.atom_map_info = new_atom_info
        new_route.depth = new_route.backpropagation_depth(new_route.get_root_id())
        return [new_route]

    @classmethod
    def ExtractSynthesisRouteSubTree(cls, route, new_root_id):
        # new_root_mol_node = MolNode.init_from(new_route_smi, new_route_mol, 0)
        # new_rxn_node = RxnNode.init_from(f_tpl, 1)
        old_root_node = route.get_node_by_id(new_root_id)
        new_route_root_node = old_root_node.copy(0)
        new_atom_info = {}
        new_route_ink = new_mol_ink = 1
        old_route_ink2new_route_ink = {}
        new_c2p = {new_route_root_node.get_id(): None}
        new_p2c = {new_route_root_node.get_id(): []}
        new_route_nodes = [new_route_root_node]
        for a in new_route_root_node.GetAtoms():
            old_mol_ink = GetAtomIntProp(a, "MOL_INK")
            old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
            SetAtomProp(a, "ROUTE_INK", new_route_ink)
            SetAtomProp(a, "MOL_INK", new_mol_ink)
            new_atom_info[new_route_ink] = [(new_route_root_node.get_id(), new_mol_ink)]
            if old_mol_ink!=None:
                old_route_ink2new_route_ink[old_route_ink] = new_route_ink
            new_route_ink+=1
            new_mol_ink+=1
        q = [(new_route_root_node.get_id(), old_child_child_id) for old_child_child_id in route.p2c[new_root_id]] # parent_new_id, child_old_id
        while q:
            parent_new_id, child_old_id = q[0]
            q = q[1:]
            child_old_node = route.get_node_by_id(child_old_id)
            child_new_node = child_old_node.copy(len(new_route_nodes))
            child_new_id = child_new_node.get_id()
            for old_child_child_id in route.p2c[child_old_id]:
                q.append((child_new_id, old_child_child_id))
            new_c2p[child_new_id] = parent_new_id
            new_p2c[parent_new_id].append(child_new_id)
            new_p2c[child_new_id] = []
            if child_new_node.is_mol:
                for a in child_new_node.GetAtoms():
                    old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                    if old_route_ink in old_route_ink2new_route_ink:
                        SetAtomProp(a, "ROUTE_INK", old_route_ink2new_route_ink[old_route_ink])
                        new_atom_info[old_route_ink2new_route_ink[old_route_ink]].append((child_new_id, GetAtomIntProp(a, "MOL_INK")))
                    else:
                        SetAtomProp(a, "ROUTE_INK", new_route_ink)
                        new_atom_info[new_route_ink] = [(child_new_id, GetAtomIntProp(a, "MOL_INK"))]
                        old_route_ink2new_route_ink[old_route_ink] = new_route_ink
                        new_route_ink+=1
            new_route_nodes.append(child_new_node)
        new_route = cls()
        new_route.nodes = new_route_nodes
        new_route.root_index = 0
        new_route.p2c = new_p2c
        new_route.c2p = new_c2p
        new_route.atom_map_info = new_atom_info
        new_route.depth = new_route.backpropagation_depth(new_route.get_root_id())
        return [new_route]
    
    @classmethod
    def RPSynthesisRouteWithAnotherRoute(cls, route0, route1, mol_id_to_replace):
        q = [(0, None, route0.get_root_id())] # old_route_index[0 route0, 1 route1], parent_new_id, child_old_id
        new_route_nodes = []
        new_c2p = {}
        new_p2c = {}
        replaced_routes = []
        replaced_route_ink_map_info0 = []
        replaced_route_ink_map_info1 = []
        while q:
            old_route_index, parent_new_id, child_old_id = q[0]
            q = q[1:]
            if old_route_index==0:
                if child_old_id==mol_id_to_replace:
                    child_old_node = route1.get_root_node()
                    child_old_id = child_old_node.get_id()
                    old_route = route1
                    switch_flag = True
                    _old_route_index = 1
                else:
                    old_route = route0
                    child_old_node = route0.get_node_by_id(child_old_id)
                    switch_flag = False
                    _old_route_index = 0
            else:
                old_route = route1
                child_old_node = route1.get_node_by_id(child_old_id)
                switch_flag = False
                _old_route_index = 1
            child_new_node = child_old_node.copy(len(new_route_nodes))
            child_new_id = child_new_node.get_id()
            if switch_flag:
                switch_node_new_id = child_new_node.get_id()
            for old_child_child_id in old_route.p2c[child_old_id]:
                q.append((_old_route_index, child_new_id, old_child_child_id))
            new_c2p[child_new_id] = parent_new_id
            if parent_new_id!=None:
                new_p2c[parent_new_id].append(child_new_id)
            new_p2c[child_new_id] = []
            if child_new_node.is_mol:
                for atom in child_new_node.GetAtoms():
                    SetAtomProp(atom, "TMP_ROUTE_INDEX", str(_old_route_index))
            new_route_nodes.append(child_new_node)

        def A_is_ancestor_of_B(A_id, B_id):
            if B_id==A_id: return True
            if new_p2c[A_id]==[]: return False
            return any(A_is_ancestor_of_B(c_id, B_id) for c_id in new_p2c[A_id])
        
        new_route_node_mols = [deepcopy(n.mol) if n.is_mol else None for n in new_route_nodes]
        require_update_flags = [A_is_ancestor_of_B(n.get_id(), switch_node_new_id) and n.get_id()!=switch_node_new_id for n in new_route_nodes] # ancestor True bb False
        q = [(new_route_node_mols, require_update_flags)]

        def get_children_indexs(n):
            return [int(c_id.split("_")[1]) for c_id in new_p2c[n.get_id()]]

        def get_child_rxn_node(n):
            assert n.is_mol
            return new_route_nodes[get_children_indexs(n)[0]]

        def get_parent_index(n):
            if new_c2p[n.get_id()]==None: return None
            return new_c2p[n.get_id()].split("_")[1]
        
        updated_route_node_mols_list = []
        smi_set = set()
        while q:
            _mols, _flags = q[0]
            q = q[1:]
            if not any(_flags):
                if Chem.MolToSmiles(_mols[0]) in smi_set: continue
                smi_set.add(Chem.MolToSmiles(_mols[0]))
                updated_route_node_mols_list.append(_mols)
                continue
            next_to_update_index = None
            for i in range(len(_mols)):
                _mol = _mols[i]
                _flag = _flags[i]
                _node = new_route_nodes[i]
                if not _flag: continue
                c_indexs = get_children_indexs(_node)
                if not any(_flags[c_index] for c_index in c_indexs): # c_indexs is not empty because ancestor
                    next_to_update_index = i
                    break
            if next_to_update_index==None: continue
            _mol = _mols[next_to_update_index]
            _flag = _flags[next_to_update_index]
            _node = new_route_nodes[next_to_update_index]
            if _node.is_rxn:
                _flags[next_to_update_index] = False
                q.append((_mols, _flags))
                continue
            else:
                _child_rxn_node = get_child_rxn_node(_node)
                _child_child_mol_indexs = get_children_indexs(_child_rxn_node)
                _child_child_mols = tuple([deepcopy(_mols[i]) for i in _child_child_mol_indexs])
                __a0, __a1 = _child_rxn_node.broken_bond[0]
                ps = RunReaction(_child_rxn_node.tpl, _child_child_mols, form_bond_between=(__a0, __a1))
                for p in ps:
                    new_route_mol = p[0]
                    _new_mols = [deepcopy(_mols[i]) if i!=next_to_update_index else new_route_mol for i in range(len(_mols))]
                    _new_flags = [deepcopy(_flags[i]) if i!=next_to_update_index else False for i in range(len(_flags))]
                    q.append((_new_mols, _new_flags))
        for updated_route_node_mols in updated_route_node_mols_list:
            _new_route = cls()
            _new_route_nodes = []
            _new_route_atom_map_info = {}
            _old_route_ink2_new_route_ink = {}
            for i, (n, updated_m) in enumerate(zip(new_route_nodes, updated_route_node_mols)):
                if updated_m!=None:
                    _new_mol_ink = 1
                    for _a in updated_m.GetAtoms():
                        _old_route_ink, _old_route_index = GetAtomIntProp(_a, "ROUTE_INK"), GetAtomIntProp(_a, "TMP_ROUTE_INDEX")
                        if (_old_route_ink, _old_route_index) in _old_route_ink2_new_route_ink:
                            _new_route_ink = _old_route_ink2_new_route_ink[(_old_route_ink, _old_route_index)]
                        else:
                            if _old_route_ink!=None:
                                _old_route_ink2_new_route_ink[(_old_route_ink, _old_route_index)] = len(_new_route_atom_map_info)+1
                            _new_route_ink = len(_new_route_atom_map_info)+1
                            _new_route_atom_map_info[_new_route_ink] = []
                        SetAtomProp(_a, "ROUTE_INK", _new_route_ink)
                        SetAtomProp(_a, "MOL_INK", _new_mol_ink)                        
                        _new_mol_ink+=1
                if n.is_mol:
                    _n = MolNode.init_from(Chem.MolToSmiles(updated_m), updated_m, len(_new_route_nodes))
                    for _a in _n.GetAtoms():
                        _new_route_atom_map_info[GetAtomIntProp(_a, "ROUTE_INK")].append((_n.get_id(), GetAtomIntProp(_a, "MOL_INK")))
                else:
                    _n = RxnNode.init_from(deepcopy(n.tpl), len(_new_route_nodes), n.broken_bond)
                _new_route_nodes.append(_n)

            

            replaced_route_ink_map_info0.append({k[0]: v for k, v in _old_route_ink2_new_route_ink.items() if k[1]==0})
            replaced_route_ink_map_info1.append({k[0]: v for k, v in _old_route_ink2_new_route_ink.items() if k[1]==1})

            _new_route.root_index = 0
            _new_route.nodes = _new_route_nodes
            _new_route.p2c = deepcopy(new_p2c)
            _new_route.c2p = deepcopy(new_c2p)
            _new_route.atom_map_info = _new_route_atom_map_info
            _new_route.depth = _new_route.backpropagation_depth(_new_route.get_root_id())
            _new_route.backpropagation_node(_new_route.get_root_id())
            replaced_routes.append(_new_route)
        return replaced_routes, replaced_route_ink_map_info0, replaced_route_ink_map_info1

    def convert_broken_bond_to_route_inks(self, ):
        _d = {}
        for route_ink, l in self.atom_map_info.items():
            for x in l:
                _d[x] = route_ink
        for n in self.nodes:
            if n.is_rxn:
                self.c2p[n.get_id()]
                (a0, a1), (a2, a3) = n.broken_bond
                _a0 = _d[(self.c2p[n.get_id()], int(self.get_node_by_id(self.c2p[n.get_id()]).mol.GetAtomWithIdx(a0).GetProp("MOL_INK")))]
                _a1 = _d[(self.c2p[n.get_id()], int(self.get_node_by_id(self.c2p[n.get_id()]).mol.GetAtomWithIdx(a1).GetProp("MOL_INK")))]
                _a2 = _d[(self.p2c[n.get_id()][0], int(self.get_node_by_id(self.p2c[n.get_id()][0]).mol.GetAtomWithIdx(a2).GetProp("MOL_INK")))]
                _a3 = _d[(self.p2c[n.get_id()][1], int(self.get_node_by_id(self.p2c[n.get_id()][1]).mol.GetAtomWithIdx(a3).GetProp("MOL_INK")))]
                n.broken_bond = ((_a0, _a1), (_a2, _a3))

    @classmethod
    def InitializeSynthesisRouteFromSmi(cls, smi):
        root_mol_node = MolNode.init_from(smi, Chem.MolFromSmiles(smi), 0)
        route = cls()
        route.nodes = [root_mol_node]
        route.root_index = 0
        route.p2c = {root_mol_node.get_id(): []}
        route.c2p = {root_mol_node.get_id(): None}
        route.depth = 0
        route_ink = 1
        route.atom_map_info = {}
        for atom in route.get_root_mol().GetAtoms():
            SetAtomProp(atom, "ROUTE_INK", route_ink)
            SetAtomProp(atom, "MOL_INK", route_ink)
            route.atom_map_info[route_ink] = [(route.get_root_id(), GetAtomIntProp(atom, "MOL_INK"))]
            route_ink+=1
        return route
    
    @classmethod
    def InitializeSynthesisRouteFromSmi_with_negative_ROUTE_INK(cls, smi):
        root_mol_node = MolNode.init_from(smi, Chem.MolFromSmiles(smi), 0)
        route = cls()
        route.nodes = [root_mol_node]
        route.root_index = 0
        route.p2c = {root_mol_node.get_id(): []}
        route.c2p = {root_mol_node.get_id(): None}
        route.depth = 0
        route_ink = 1
        route.atom_map_info = {}
        for atom in route.get_root_mol().GetAtoms():
            SetAtomProp(atom, "ROUTE_INK", -route_ink)
            SetAtomProp(atom, "MOL_INK", route_ink)
            route.atom_map_info[route_ink] = [(route.get_root_id(), GetAtomIntProp(atom, "MOL_INK"))]
            route_ink+=1
        return route

    @classmethod
    def RPLeafNodeWithAnotherBuildingBlock(cls, route, bb_smi, mol_id_to_replace):
        _route = cls.InitializeSynthesisRouteFromSmi_with_negative_ROUTE_INK(bb_smi)
        return cls.RPSynthesisRouteWithAnotherRoute(route, _route, mol_id_to_replace)

    def locate_nodes_in_route_for_extension(self, specified_RC_atom_indexs_in_root):
        _route_inks = [int(self.get_root_mol().GetAtomWithIdx(i).GetProp("ROUTE_INK")) for i in specified_RC_atom_indexs_in_root]
        return self.get_root_id(), _route_inks
    
    @classmethod
    def ADDBuildingBlockToSynthesisRoute(cls, route, bb_smi, f_tpls, _route_inks):
        route1 = cls.InitializeSynthesisRouteFromSmi_with_negative_ROUTE_INK(bb_smi)
        return cls.CATSynthesisRoutes_for_extension([route, route1], f_tpls, _route_inks)
    

    @classmethod
    def CATSynthesisRoutes(cls, routes, f_tpls):
        cat_routes = []
        for f_tpl in f_tpls: 
            # f_rxn = AllChem.ReactionFromSmarts(f_tpl)
            # rdChemReactions.ChemicalReaction.Initialize(f_rxn)
            n_reactants = f_tpl_n_reactants(f_tpl)
            assert n_reactants<=2
            if len(routes)<n_reactants: return []
            for _routes in itertools.permutations(routes, n_reactants):
                _root_mols = tuple(deepcopy(_route.get_root_mol()) for _route in _routes)
                for i, _root_mol in enumerate(_root_mols):
                    for a in _root_mol.GetAtoms():
                        SetAtomProp(a, "TMP_ROUTE_INDEX", i)
                # ps = list(f_rxn.RunReactants(_root_mols))
                ps = list(RunReaction(f_tpl, _root_mols))
                if not ps: continue
                smi_set = set()
                for p in ps:
                    new_route_mol = p[0]
                    new_route_smi = Chem.MolToSmiles(new_route_mol)
                    if new_route_smi in smi_set: continue
                    smi_set.add(new_route_smi)
                    new_root_mol_node = MolNode.init_from(new_route_smi, new_route_mol, 0)
                    new_rxn_node = RxnNode.init_from(f_tpl, 1, None)
                    new_atom_info = {}
                    new_route_ink = new_mol_ink = 1
                    old_route_ink2new_route_ink = {}
                    new_c2p = {new_root_mol_node.get_id(): None, new_rxn_node.get_id(): new_root_mol_node.get_id()}
                    new_p2c = {new_root_mol_node.get_id(): [new_rxn_node.get_id()], new_rxn_node.get_id(): []}
                    new_route_nodes = [new_root_mol_node, new_rxn_node]
                    for a in new_root_mol_node.GetAtoms():
                        old_mol_ink = GetAtomIntProp(a, "MOL_INK")
                        old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                        old_route_index = GetAtomIntProp(a, "TMP_ROUTE_INDEX")
                        ClearAtomProp(a, "TMP_ROUTE_INDEX")
                        SetAtomProp(a, "ROUTE_INK", new_route_ink)
                        SetAtomProp(a, "MOL_INK", new_mol_ink)
                        new_atom_info[new_route_ink] = [(new_root_mol_node.get_id(), new_mol_ink)]
                        if old_mol_ink!=None:
                            old_route_ink2new_route_ink[(old_route_index, old_route_ink)] = new_route_ink
                        new_route_ink+=1
                        new_mol_ink+=1
                    q = [(new_rxn_node.get_id(), i, _route.get_root_id()) for i, _route in enumerate(_routes)] # parent_new_id, old_route_index, child_old_id
                    while q:
                        parent_new_id, old_route_index, child_old_id = q[0]
                        q = q[1:]
                        old_route = _routes[old_route_index]
                        child_old_node = old_route.get_node_by_id(child_old_id)
                        child_new_node = child_old_node.copy(len(new_route_nodes))
                        child_new_id = child_new_node.get_id()
                        for old_child_child_id in old_route.p2c[child_old_id]:
                            q.append((child_new_id, old_route_index, old_child_child_id))
                        new_c2p[child_new_id] = parent_new_id
                        new_p2c[parent_new_id].append(child_new_id)
                        new_p2c[child_new_id] = []
                        if child_new_node.is_mol:
                            for a in child_new_node.GetAtoms():
                                old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                                if (old_route_index, old_route_ink) in old_route_ink2new_route_ink:
                                    SetAtomProp(a, "ROUTE_INK", old_route_ink2new_route_ink[(old_route_index, old_route_ink)])
                                    new_atom_info[old_route_ink2new_route_ink[(old_route_index, old_route_ink)]].append((child_new_id, GetAtomIntProp(a, "MOL_INK")))
                                else:
                                    SetAtomProp(a, "ROUTE_INK", new_route_ink)
                                    new_atom_info[new_route_ink] = [(child_new_id, GetAtomIntProp(a, "MOL_INK"))]
                                    old_route_ink2new_route_ink[(old_route_index, old_route_ink)] = new_route_ink
                                    new_route_ink+=1
                        new_route_nodes.append(child_new_node)
                    new_route = cls()
                    new_route.nodes = new_route_nodes
                    new_route.root_index = 0
                    new_route.p2c = new_p2c
                    new_route.c2p = new_c2p
                    new_route.atom_map_info = new_atom_info
                    new_route.depth = new_route.backpropagation_depth(new_route.get_root_id())
                    new_route.backpropagation_node(new_route.get_root_id())
                    cat_routes.append(new_route)
        return cat_routes

    @classmethod
    def CATSynthesisRoutes_for_extension(cls, routes, f_tpls, _route_ink_sites_for_extension):
        cat_routes, map_infos = [], []
        for f_tpl in f_tpls: 
            # f_rxn = AllChem.ReactionFromSmarts(f_tpl)
            # rdChemReactions.ChemicalReaction.Initialize(f_rxn)
            n_reactants = f_tpl_n_reactants(f_tpl)
            assert n_reactants<=2
            if len(routes)<n_reactants: return []
            for _routes in itertools.permutations(routes, n_reactants):
                _root_mols = tuple(deepcopy(_route.get_root_mol()) for _route in _routes)
                for i, _root_mol in enumerate(_root_mols):
                    for a in _root_mol.GetAtoms():
                        SetAtomProp(a, "TMP_ROUTE_INDEX", i)
                # ps = list(f_rxn.RunReactants(_root_mols))
                if _route_ink_sites_for_extension:
                    ps = list(StrictRunReaction_for_extension(f_tpl, _root_mols, _route_ink_sites_for_extension))
                else:
                    ps = RunReaction(f_tpl, _root_mols)
                if not ps: continue
                smi_set = set()
                for p in ps:
                    new_route_mol = p[0]
                    new_route_smi = Chem.MolToSmiles(new_route_mol)
                    if new_route_smi in smi_set: continue
                    smi_set.add(new_route_smi)
                    new_root_mol_node = MolNode.init_from(new_route_smi, new_route_mol, 0)
                    new_rxn_node = RxnNode.init_from(f_tpl, 1, None)
                    new_atom_info = {}
                    new_route_ink = new_mol_ink = 1
                    old_route_ink2new_route_ink = {}
                    new_c2p = {new_root_mol_node.get_id(): None, new_rxn_node.get_id(): new_root_mol_node.get_id()}
                    new_p2c = {new_root_mol_node.get_id(): [new_rxn_node.get_id()], new_rxn_node.get_id(): []}
                    new_route_nodes = [new_root_mol_node, new_rxn_node]
                    for a in new_root_mol_node.GetAtoms():
                        old_mol_ink = GetAtomIntProp(a, "MOL_INK")
                        old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                        old_route_index = GetAtomIntProp(a, "TMP_ROUTE_INDEX")
                        ClearAtomProp(a, "TMP_ROUTE_INDEX")
                        SetAtomProp(a, "ROUTE_INK", new_route_ink)
                        SetAtomProp(a, "MOL_INK", new_mol_ink)
                        new_atom_info[new_route_ink] = [(new_root_mol_node.get_id(), new_mol_ink)]
                        if old_mol_ink!=None:
                            old_route_ink2new_route_ink[(old_route_index, old_route_ink)] = new_route_ink
                        new_route_ink+=1
                        new_mol_ink+=1
                    q = [(new_rxn_node.get_id(), i, _route.get_root_id()) for i, _route in enumerate(_routes)] # parent_new_id, old_route_index, child_old_id
                    while q:
                        parent_new_id, old_route_index, child_old_id = q[0]
                        q = q[1:]
                        old_route = _routes[old_route_index]
                        child_old_node = old_route.get_node_by_id(child_old_id)
                        child_new_node = child_old_node.copy(len(new_route_nodes))
                        child_new_id = child_new_node.get_id()
                        for old_child_child_id in old_route.p2c[child_old_id]:
                            q.append((child_new_id, old_route_index, old_child_child_id))
                        new_c2p[child_new_id] = parent_new_id
                        new_p2c[parent_new_id].append(child_new_id)
                        new_p2c[child_new_id] = []
                        if child_new_node.is_mol:
                            for a in child_new_node.GetAtoms():
                                old_route_ink = GetAtomIntProp(a, "ROUTE_INK")
                                if (old_route_index, old_route_ink) in old_route_ink2new_route_ink:
                                    SetAtomProp(a, "ROUTE_INK", old_route_ink2new_route_ink[(old_route_index, old_route_ink)])
                                    new_atom_info[old_route_ink2new_route_ink[(old_route_index, old_route_ink)]].append((child_new_id, GetAtomIntProp(a, "MOL_INK")))
                                else:
                                    SetAtomProp(a, "ROUTE_INK", new_route_ink)
                                    new_atom_info[new_route_ink] = [(child_new_id, GetAtomIntProp(a, "MOL_INK"))]
                                    old_route_ink2new_route_ink[(old_route_index, old_route_ink)] = new_route_ink
                                    new_route_ink+=1
                        new_route_nodes.append(child_new_node)
                    new_route = cls()
                    new_route.nodes = new_route_nodes
                    new_route.root_index = 0
                    new_route.p2c = new_p2c
                    new_route.c2p = new_c2p
                    new_route.atom_map_info = new_atom_info
                    new_route.depth = new_route.backpropagation_depth(new_route.get_root_id())
                    new_route.backpropagation_node(new_route.get_root_id())
                    cat_routes.append(new_route)
                    map_infos.append(old_route_ink2new_route_ink)
        return cat_routes, map_infos
