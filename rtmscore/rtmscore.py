import os
import re
import dgl
import shutil
import tempfile
import subprocess
import prody as pr
import numpy as np
import torch as th
import pandas as pd
from rdkit import Chem
import MDAnalysis as mda
from itertools import permutations
from torch.utils.data import Dataset
from joblib import Parallel, delayed
import openbabel as ob
from torch.distributions import Normal
from torch.utils.data import DataLoader
from scipy.spatial import distance_matrix
from MDAnalysis.analysis import distances
from rdkit.Chem.rdmolops import SanitizeFlags

def broadcast(src: th.Tensor, other: th.Tensor, dim: int):
    if dim < 0:
        dim = other.dim() + dim
    if src.dim() == 1:
        for _ in range(0, dim):
            src = src.unsqueeze(0)
    for _ in range(src.dim(), other.dim()):
        src = src.unsqueeze(-1)
    src = src.expand(other.size())
    return src

def scatter_sum(src: th.Tensor,
                index: th.Tensor,
                dim: int = -1,
                out = None,
                dim_size = None) -> th.Tensor:
    index = broadcast(index, src, dim)
    if out is None:
        size = list(src.size())
        if dim_size is not None:
            size[dim] = dim_size
        elif index.numel() == 0:
            size[dim] = 0
        else:
            size[dim] = int(index.max()) + 1
        out = th.zeros(size, dtype=src.dtype, device=src.device)
        return out.scatter_add_(dim, index, src)
    else:
        return out.scatter_add_(dim, index, src)


def scatter_add(src: th.Tensor,
                index: th.Tensor,
                dim: int = -1,
                out = None,
                dim_size = None) -> th.Tensor:
    return scatter_sum(src, index, dim, out, dim_size)



RES_MAX_NATOMS=24

def subp_run(cmd, logger=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if logger is None:
        if not r.stderr.startswith("1 molecule converted"):     # for obabel
            r.stdout.strip() != "" and print(r.stdout.strip())
            r.stderr.strip() != "" and print(r.stderr.strip())
    else:
        if not r.stderr.startswith("1 molecule converted"):     # for obabel
            r.stdout.strip() != "" and logger.debug(r.stdout.strip())
            r.stderr.strip() != "" and logger.error(r.stderr.strip())
    return r.returncode

def load_protein(path, sanitize=True):
	"""tbd"""
	mol = None
	if path.endswith('.pdb'):
		try:
			mol = Chem.MolFromPDBFile(path, sanitize=sanitize)
			mol = Chem.RemoveHs(mol, sanitize=False)
		except Exception as e:
			print(f'Failed to load protein {path}: {e}')
	else:
		raise ValueError(f'invalid suffix: {path}')
	return mol

def load_ligand(path):
	"""tbd"""
	mol = None
	if path.endswith(".mol2"):
		try:
			mol = Chem.MolFromMol2File(path, sanitize=False)
			mol = Chem.RemoveHs(mol, sanitize=False)
			try:
				Chem.SanitizeMol(mol, \
						SanitizeFlags.SANITIZE_SETCONJUGATION | \
						SanitizeFlags.SANITIZE_SETHYBRIDIZATION | \
						SanitizeFlags.SANITIZE_FINDRADICALS)
				Chem.AssignStereochemistryFrom3D(mol)
			except:
				pass
		except Exception as e:
			print(f'Failed to load ligand {path}: {e}')
	elif path.endswith(".pdbqt"):
		try:
			ob_path = path[:-6] + "_obabel.mol2"
			subp_run("/usr/bin/obabel -ipdbqt {} -omol2 -O{} -p 7.4".format(path, ob_path), logger=None)
			mol = Chem.MolFromMol2File(ob_path, sanitize=False)
			mol = Chem.RemoveHs(mol, sanitize=False)
			try:
				Chem.SanitizeMol(mol, \
						SanitizeFlags.SANITIZE_SETCONJUGATION | \
						SanitizeFlags.SANITIZE_SETHYBRIDIZATION | \
						SanitizeFlags.SANITIZE_FINDRADICALS)
				Chem.AssignStereochemistryFrom3D(mol)
			except:
				pass
		except Exception as e:
			print(f'Failed to load ligand {path}: {e}')
	else:
		raise ValueError(f'invalid suffix: {path}')
	return mol

def one_of_k_encoding(x, allowable_set):
	if x not in allowable_set:
		raise Exception("input {0} not in allowable set{1}:".format(
			x, allowable_set))
	return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
	"""Maps inputs not in the allowable set to the last element."""
	if x not in allowable_set:
		x = allowable_set[-1]
	return [x == s for s in allowable_set]

def calc_atom_features(atom, explicit_H=False):
	"""
	atom: rdkit.Chem.rdchem.Atom
	explicit_H: whether to use explicit H
	use_chirality: whether to use chirality
	"""
	results = one_of_k_encoding_unk(
	  atom.GetSymbol(),
	  [
	   'C', 'N', 'O', 'S', 'F', 'P', 'Cl', 
		'Br', 'I', 'B', 'Si', 'Fe', 'Zn', 
		'Cu', 'Mn', 'Mo', 'other'
	  ]) + one_of_k_encoding(atom.GetDegree(),
							 [0, 1, 2, 3, 4, 5, 6]) + \
			  [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()] + \
			  one_of_k_encoding_unk(atom.GetHybridization(), [
				Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
				Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
				Chem.rdchem.HybridizationType.SP3D2,'other']) + [atom.GetIsAromatic()]
				# [atom.GetIsAromatic()] # set all aromaticity feature blank.
	# In case of explicit hydrogen(QM8, QM9), avoid calling `GetTotalNumHs`
	if not explicit_H:
		results = results + one_of_k_encoding_unk(atom.GetTotalNumHs(),
												  [0, 1, 2, 3, 4])	
	return np.array(results)

def calc_bond_features(bond, use_chirality=True):
	"""
	bond: rdkit.Chem.rdchem.Bond
	use_chirality: whether to use chirality
	"""
	bt = bond.GetBondType()
	bond_feats = [
		bt == Chem.rdchem.BondType.SINGLE, bt == Chem.rdchem.BondType.DOUBLE,
		bt == Chem.rdchem.BondType.TRIPLE, bt == Chem.rdchem.BondType.AROMATIC,
		bond.GetIsConjugated(),
		bond.IsInRing()
	]
	if use_chirality:
		bond_feats = bond_feats + one_of_k_encoding_unk(
			str(bond.GetStereo()),
			["STEREONONE", "STEREOANY", "STEREOZ", "STEREOE"])
	return np.array(bond_feats).astype(int)


def mol_to_graph(mol, explicit_H=False, use_chirality=True):
	"""
	mol: rdkit.Chem.rdchem.Mol
	explicit_H: whether to use explicit H
	use_chirality: whether to use chirality
	"""   	
				
	g = dgl.DGLGraph()
	# Add nodes
	num_atoms = mol.GetNumAtoms()
	g.add_nodes(num_atoms)
	
	atom_feats = np.array([calc_atom_features(a, explicit_H=explicit_H) for a in mol.GetAtoms()])
	if use_chirality:
		chiralcenters = Chem.FindMolChiralCenters(mol,force=True,includeUnassigned=True, useLegacyImplementation=False)
		chiral_arr = np.zeros([num_atoms,3]) 
		for (i, rs) in chiralcenters:
			if rs == 'R':
				chiral_arr[i, 0] =1 
			elif rs == 'S':
				chiral_arr[i, 1] =1 
			else:
				chiral_arr[i, 2] =1 
		atom_feats = np.concatenate([atom_feats,chiral_arr],axis=1)
			
	g.ndata["atom"] = th.tensor(atom_feats)
	
	# obtain the positions of the atoms
	atomCoords = mol.GetConformer().GetPositions()
	g.ndata["pos"] = th.tensor(atomCoords)
	
	# Add edges
	src_list = []
	dst_list = []
	bond_feats_all = []
	num_bonds = mol.GetNumBonds()
	for i in range(num_bonds):
		bond = mol.GetBondWithIdx(i)
		u = bond.GetBeginAtomIdx()
		v = bond.GetEndAtomIdx()
		bond_feats = calc_bond_features(bond, use_chirality=use_chirality)
		src_list.extend([u, v])
		dst_list.extend([v, u])		
		bond_feats_all.append(bond_feats)
		bond_feats_all.append(bond_feats)
	
	g.add_edges(src_list, dst_list)
	#normal_all = []
	#for i in etype_feature_all:
	#	normal = etype_feature_all.count(i)/len(etype_feature_all)
	#	normal = round(normal, 1)
	#	normal_all.append(normal)
	
	g.edata["bond"] = th.tensor(np.array(bond_feats_all))
	#g.edata["normal"] = th.tensor(normal_all)
	
	#dis_matx = distance_matrix(g.ndata["pos"], g.ndata["pos"])
	#g.edata["dist"] = th.tensor([dis_matx[i,j] for i,j in zip(*g.edges())]) * 0.1	
	return g

METAL = ["LI","NA","K","RB","CS","MG","TL","CU","AG","BE","NI","PT","ZN","CO","PD","AG","CR","FE","V","MN","HG",'GA', 
		"CD","YB","CA","SN","PB","EU","SR","SM","BA","RA","AL","IN","TL","Y","LA","CE","PR","ND","GD","TB","DY","ER",
		"TM","LU","HF","ZR","CE","U","PU","TH"] 

def obtain_resname(res):
	if res.resname[:2] == "CA":
		resname = "CA"
	elif res.resname[:2] == "FE":
		resname = "FE"
	elif res.resname[:2] == "CU":
		resname = "CU"
	else:
		resname = res.resname.strip()
	
	if resname in METAL:
		return "M"
	else:
		return resname

def obtain_self_dist(res):
	try:
		#xx = res.atoms.select_atoms("not name H*")
		xx = res.atoms
		dists = distances.self_distance_array(xx.positions)
		ca = xx.select_atoms("name CA")
		c = xx.select_atoms("name C")
		n = xx.select_atoms("name N")
		o = xx.select_atoms("name O")
		return [dists.max()*0.1, dists.min()*0.1, distances.dist(ca,o)[-1][0]*0.1, distances.dist(o,n)[-1][0]*0.1, distances.dist(n,c)[-1][0]*0.1]
	except:
		return [0, 0, 0, 0, 0]
	
def obtain_dihediral_angles(res):
	try:
		if res.phi_selection() is not None:
			phi = res.phi_selection().dihedral.value()
		else:
			phi = 0
		if res.psi_selection() is not None:
			psi = res.psi_selection().dihedral.value()
		else:
			psi = 0
		if res.omega_selection() is not None:
			omega = res.omega_selection().dihedral.value()
		else:
			omega = 0
		if res.chi1_selection() is not None:
			chi1 = res.chi1_selection().dihedral.value()
		else:
			chi1 = 0
		return [phi*0.01, psi*0.01, omega*0.01, chi1*0.01]
	except:
		return [0, 0, 0, 0]

def calc_res_features(res):
	return np.array(one_of_k_encoding_unk(obtain_resname(res), 
										['GLY', 'ALA', 'VAL', 'LEU', 'ILE', 'PRO', 'PHE', 'TYR', 
										'TRP', 'SER', 'THR', 'CYS', 'MET', 'ASN', 'GLN', 'ASP', 
										'GLU', 'LYS', 'ARG', 'HIS', 'MSE', 'CSO', 'PTR', 'TPO',
										'KCX', 'CSD', 'SEP', 'MLY', 'PCA', 'LLP', 'M', 'X']) +          #32  residue type	
			obtain_self_dist(res) +  #5
			obtain_dihediral_angles(res) #4		
			)

def calc_dist(res1, res2):
	#xx1 = res1.atoms.select_atoms('not name H*')
	#xx2 = res2.atoms.select_atoms('not name H*')
	#dist_array = distances.distance_array(xx1.positions,xx2.positions)
	dist_array = distances.distance_array(res1.atoms.positions,res2.atoms.positions)
	return dist_array
	#return dist_array.max()*0.1, dist_array.min()*0.1

def obatin_edge(u, cutoff=10.0):
	edgeids = []
	dismin = []
	dismax = []
	for res1, res2 in permutations(u.residues, 2):
		dist = calc_dist(res1, res2)
		if dist.min() <= cutoff:
			edgeids.append([res1.ix, res2.ix])
			dismin.append(dist.min()*0.1)
			dismax.append(dist.max()*0.1)

	# NOTE: `u.select_atoms("protein")` will be make `residues.ix` not continuous. for example: ada17. fix it
	map_2_ix = {}
	for i, res in enumerate(u.residues):
		map_2_ix[res.ix] = i
	edgeids = [[map_2_ix[x], map_2_ix[y]] for x, y in edgeids]

	return edgeids, np.array([dismin, dismax]).T

def obtain_ca_pos(res):
	if obtain_resname(res) == "M":
		return res.atoms.positions[0]
	else:
		try:
			pos = res.atoms.select_atoms("name CA").positions[0]
			return pos
		except:  ##some residues loss the CA atoms
			return res.atoms.positions.mean(axis=0)

def check_connect(u, i, j):
	if abs(i-j) != 1:
		return 0
	else:
		if i > j:
			i = j
		nb1 = len(u.residues[i].get_connections("bonds"))
		nb2 = len(u.residues[i+1].get_connections("bonds"))
		nb3 = len(u.residues[i:i+2].get_connections("bonds"))
		if nb1 + nb2 == nb3 + 1:
			return 1
		else:
			return 0

def prot_to_graph(prot, cutoff):
	"""obtain the residue graphs"""
	u = mda.Universe(prot)
	# NOTE: `u.select_atoms("protein")` is used to remove some protein which has ligand but residues name/atom name are not `LIG`. for example: dude-adlr
	u = u.select_atoms("protein")  # NOTE: be carefully about the protein selection, the `residues.ix` will not continuous. for example: ada17.

	g = dgl.DGLGraph()
	# Add nodes
	num_residues = len(u.residues)
	g.add_nodes(num_residues)

	res_feats = np.array([calc_res_features(res) for res in u.residues])
	g.ndata["feats"] = th.tensor(res_feats)
	edgeids, distm = obatin_edge(u, cutoff)	
	src_list, dst_list = zip(*edgeids)
	g.add_edges(src_list, dst_list)
	
	g.ndata["ca_pos"] = th.tensor(np.array([obtain_ca_pos(res) for res in u.residues]))	
	g.ndata["center_pos"] = th.tensor(u.atoms.center_of_mass(compound='residues'))
	dis_matx_ca = distance_matrix(g.ndata["ca_pos"], g.ndata["ca_pos"])
	cadist = th.tensor([dis_matx_ca[i,j] for i,j in edgeids]) * 0.1
	dis_matx_center = distance_matrix(g.ndata["center_pos"], g.ndata["center_pos"])
	cedist = th.tensor([dis_matx_center[i,j] for i,j in edgeids]) * 0.1
	edge_connect =  th.tensor(np.array([check_connect(u, x, y) for x,y in zip(src_list, dst_list)]))
	g.edata["feats"] = th.cat([edge_connect.view(-1,1), cadist.view(-1,1), cedist.view(-1,1), th.tensor(distm)], dim=1)
	g.ndata.pop("ca_pos")
	g.ndata.pop("center_pos")
	#res_max_natoms = max([len(res.atoms) for res in u.residues])
	g.ndata["pos"] = th.tensor(np.array([np.concatenate([res.atoms.positions, np.full((RES_MAX_NATOMS-len(res.atoms), 3), np.nan)],axis=0) for res in u.residues]))
	#g.ndata["posmask"] = th.tensor([[1]* len(res.atoms)+[0]*(RES_MAX_NATOMS-len(res.atoms)) for res in u.residues]).bool()
	#g.ndata["atnum"] = th.tensor([len(res.atoms) for res in u.residues])
	return g

def write_file(output_file, outline):
	buffer = open(output_file, 'w')
	buffer.write(outline)
	buffer.close()

def lig_rename(infile, outfile):
	##some peptides may impede the generation of pocket, so rename the ligname first.
	lines = open(infile, 'r').readlines()
	newlines = []
	for line in lines:		
		if re.search(r'^HETATM|^ATOM', line):
			newlines.append(line[:17] + "LIG" + line[20:])
		else:
			newlines.append(line)		
	write_file(outfile, ''.join(newlines))	

def check_mol(infile, outfile):
	# Some metals may have the same ID as ligand, thus making ligand included in the pocket.
	os.system("cat %s | sed '/LIG/d' > %s"%(infile, outfile))

def extract_pocket(protpath, 
					ligpath, 
					cutoff=10.0, 
					protname=None,
					ligname=None,
					workdir='.'):
	"""
		protpath: the path of protein file (.pdb).
		ligpath: the path of ligand file (.sdf|.mol2|.pdb).
		cutoff: the distance range within the ligand to determine the pocket.
		protname: the name of the protein.
		ligname: the name of the ligand.
		workdir: working directory.
	"""
	if protname is None:
		protname = os.path.basename(protpath).split('.')[0]
	if ligname is None:
		ligname = os.path.basename(ligpath).split('.')[0]
	obConversion = ob.openbabel.OBConversion()
	obConversion.SetInAndOutFormats(ligpath.split('.')[-1], "pdb")
	
	if not re.search(r'.pdb$', ligpath):
		# convert ligand to pdb
		ligand = ob.openbabel.OBMol()
		obConversion.ReadFile(ligand, ligpath)
		obConversion.WriteFile(ligand, "%s/%s.pdb"%(workdir, ligname))
	
	xprot = pr.parsePDB(protpath)
	lig_rename("%s/%s.pdb"%(workdir, ligname), "%s/%s2.pdb"%(workdir, ligname))
	os.remove("%s/%s.pdb"%(workdir, ligname))
	os.rename("%s/%s2.pdb"%(workdir, ligname), "%s/%s.pdb"%(workdir, ligname)) 
	xlig = pr.parsePDB("%s/%s.pdb"%(workdir, ligname))
	lresname = xlig.getResnames()[0]
	xcom = xlig + xprot
	
	# select ONLY atoms that belong to the protein
	ret = xcom.select(f'same residue as exwithin %s of resname %s'%(cutoff, lresname))
	
	pr.writePDB("%s/%s_pocket_%s_temp.pdb"%(workdir, protname, cutoff), ret)
	#ret = pr.parsePDB("%s/%s_pocket_%s.pdb"%(workdir, protname, cutoff))
	
	check_mol("%s/%s_pocket_%s_temp.pdb"%(workdir, protname, cutoff), "%s/%s_pocket_%s.pdb"%(workdir, protname, cutoff))
	os.remove("%s/%s_pocket_%s_temp.pdb"%(workdir, protname, cutoff))


class VSDatasetDynamic(Dataset):
	"""tdb"""
	def __init__(self, ligs=None, prot=None, 
					cutoff=10.0, boxSize=None, reflig=None, 
					explicit_H=False, use_chirality=True, 
					parallel=False, num_workers=4, 
					read_lig_name=False, prot_sanitize=True, workdir='.'):

		'''
			ligs_dir: dir path for ligand files or [list of ligand files]
			prot: path for protein pdb file or [list of protein pdb files]
		'''
		self.workdir = workdir
		self.ligs_dir = ligs
		self.pro_path = prot

		self.cutoff = cutoff
		self.boxSize = boxSize
		self.reflig = reflig
		self.explicit_H = explicit_H
		self.use_chirality = use_chirality
		self.parallel = parallel
		self.num_workers = num_workers
		self.read_lig_name = read_lig_name
		self.prot_sanitize = prot_sanitize
		# print('[workdir] {}'.format(self.workdir))
		# print('[ref lig] {}'.format(self.reflig))
		# print('[read_lig_name] {}'.format(self.read_lig_name))
		# print('[prot_sanitize] {}'.format(self.prot_sanitize))

		self._get_ligs_data()

	def _generate_pocket_graph(self, prot, reflig, ref=None):
		# 如果提供了ref, 则使用ref切口袋
		if ref is not None:
			reflig = ref
		
		graphp = None
		try:
			pocketdir = tempfile.mkdtemp(dir=self.workdir)
			extract_pocket(prot, reflig, self.cutoff, 
						protname="temp",
						workdir=pocketdir)
			pocket = load_protein("%s/temp_pocket_%s.pdb" % (pocketdir, self.cutoff), sanitize=self.prot_sanitize)

			graphp = prot_to_graph(pocket, self.cutoff)
		except Exception as e:
			raise RuntimeError('[Pocket Error] The graph of pocket cannot be generated. {}'.format(e))
		finally:
			if pocketdir is not None and os.path.exists(pocketdir):
				shutil.rmtree(pocketdir)

		return graphp

	def _mol_to_graph0(self, tuple):
		lig_path, name, pro_path, ref_path = tuple
		ref_path = None
		try:
			# NOTE: now support for lig_path is ended with .mol2
			lig = load_ligand(lig_path)
			gp = self._generate_pocket_graph(pro_path, lig_path, ref_path)
			gl = mol_to_graph(lig, explicit_H=self.explicit_H, use_chirality=self.use_chirality)
		except Exception as e:
			print("failed to scoring for {}; {}".format(lig_path, e))
			return None, None, None
		return lig_path, gl, gp

	def _generate_pair_graph(self, lig_paths, lig_names, protein_paths):
		if self.parallel:
			# NOTE: 'threading' mode will make data loading error, some ligand will disapear. need to check; n_jobs=1, no parallel computing code is used at all
			# NOTE：'multiprocessing' 会出现进程卡死的现象.
			if not self.reflig:
				names_gl_gps = Parallel(n_jobs=self.num_workers)(
					delayed(self._mol_to_graph0)((ligp, lign, prop, None)) for ligp, lign, prop in zip(lig_paths, lig_names, protein_paths))
			else:
				names_gl_gps = Parallel(n_jobs=self.num_workers)(
					delayed(self._mol_to_graph0)((ligp, lign, prop, ref)) for ligp, lign, prop, ref in zip(lig_paths, lig_names, protein_paths, self.reflig))
		else:
			names_gl_gps = []
			for ligp, lign, prop in zip(lig_paths, lig_names, protein_paths):
				name, gl, gp = self._mol_to_graph0((ligp, lign, prop, None))
				names_gl_gps.append((name, gl, gp))
		
		return names_gl_gps

	def get_name(self, mol_path):
		"""
			get ligand name from mol2 files
			Example:
				@<TRIPOS>MOLECULE
				CHEMBL423542
				44   48    1
				SMALL
				USER_CHARGES
		"""
		try:
			with open(mol_path, 'r') as f:
				lines = f.readlines()
				if len(lines) >= 2:
					second_line = lines[1].strip()
			return second_line
		except:
			return "None"

	def _get_ligs_data(self):
		if isinstance(self.ligs_dir, str):
			lig_paths = [os.path.join(self.ligs_dir, lname) 
				for lname in os.listdir(self.ligs_dir) if lname.endswith(".mol2")]
			names = [lname.split('.')[0] for lname in os.listdir(self.ligs_dir) if lname.endswith(".mol2")]
			if self.read_lig_name:
				names = [lname.split('.')[0] + '**' + self.get_name(os.path.join(self.ligs_dir, lname)) 
							for lname in os.listdir(self.ligs_dir) if lname.endswith(".mol2")]
		elif isinstance(self.ligs_dir, list):
			lig_paths = self.ligs_dir
			names = [os.path.basename(lname).split('.')[0] for lname in self.ligs_dir]
			if len(set(names)) == 1:
				names = [os.path.basename(os.path.dirname(lname)) + '**' + os.path.basename(lname).split('.')[0] for lname in self.ligs_dir]
			if self.read_lig_name:
				names = [os.path.basename(lname).split('.')[0] + '**' + self.get_name(lname) for lname in self.ligs_dir]
		else:
			raise ValueError(f'[VSDatasetDynamic] The type [{type(self.ligs_dir)}] of ligs_dir is not supported. Please check.')

		if isinstance(self.pro_path, str):
			protein_paths = [self.pro_path] * len(names)
		elif isinstance(self.pro_path, list):
			protein_paths = self.pro_path
		else:
			raise ValueError(f'[VSDatasetDynamic] The type [{type(self.pro_path)}] of protein_path is not supported. Please check.')

		# NOTE: protein_paths is all the same.
		names_gl_gps = self._generate_pair_graph(lig_paths, names, protein_paths)
		# print(names_gl_gps)
		idxs, graph_ligs, graph_prots = zip(*filter(lambda x: x[-1] is not None, names_gl_gps))
		idxs = list(idxs)
		graph_ligs = list(graph_ligs)
		graph_prots = list(graph_prots)
		assert len(idxs) == len(graph_ligs) == len(graph_prots) and len(idxs) > 0

		self.names = idxs
		self.graph_ligs = graph_ligs
		self.graph_prots = graph_prots

	def __getitem__(self, idx): 
		""" Get ligand/protein path and name by index
			Parameters
			----------
			idx : int
				Item index
		
			Returns
			----------
			(str, DGL.graph, DGL.graph)
        """
		return self.names[idx], self.graph_ligs[idx], self.graph_prots[idx]
	
	def __len__(self):
		"""Number of dataPoints in the dataset"""
		return len(self.names)	

def collate(data):
	pdbids, graphsl, graphsp = map(list, zip(*data))
	bgl = dgl.batch(graphsl)
	bgp = dgl.batch(graphsp)
	for nty in bgl.ntypes:
		bgl.set_n_initializer(dgl.init.zero_initializer, ntype=nty)
	for ety in bgl.canonical_etypes:
		bgl.set_e_initializer(dgl.init.zero_initializer, etype=ety)
	for nty in bgp.ntypes:
		bgp.set_n_initializer(dgl.init.zero_initializer, ntype=nty)
	for ety in bgp.canonical_etypes:
		bgp.set_e_initializer(dgl.init.zero_initializer, etype=ety)	
	return pdbids, bgl, bgp

def calculate_probablity(pi, sigma, mu, y):
	normal = Normal(mu, sigma)
	logprob = normal.log_prob(y.expand_as(normal.loc))
	logprob += th.log(pi)
	prob = logprob.exp().sum(1)
	
	return prob


def run_an_eval_epoch(model, data_loader, pred=False, atom_contribution=False, res_contribution=False, dist_threhold=None, pair_count=False, aux_weight=0.001, 
		      device='cpu', neg_loss=False, neg_type='neg_loglik', neg_loss_weight=0.1):
	model.eval()
	total_loss = 0
	if not neg_loss:
		mdn_loss = 0
	else:
		pos_nums = 0
		neg_nums = 0
		mdn_pos_loss = 0
		mdn_neg_loss = 0
	atom_loss = 0
	bond_loss = 0
	probs = []
	names = []
	at_contrs = []
	res_contrs = []
	with th.no_grad():
		for batch_id, batch_data in enumerate(data_loader):
			pdbids, bgl, bgp = batch_data
			if pdbids is None or bgl is None or bgp is None:
				continue

			bgl = bgl.to(device)
			bgp = bgp.to(device)
			atom_labels = th.argmax(bgl.ndata["atom"][:,:17], dim=1, keepdim=False)
			bond_labels = th.argmax(bgl.edata["bond"][:,:4], dim=1, keepdim=False)
			
			pi, sigma, mu, dist, atom_types, bond_types, batch = model(bgp, bgl)
			if not pair_count:
				prob = calculate_probablity(pi, sigma, mu, dist)
				if dist_threhold is not None:
					prob[th.where(dist > dist_threhold)[0]] = 0.
			else:
				prob = th.ones_like(dist).flatten()
				prob[th.where(dist > dist_threhold)[0]] = 0.
			
			batch = batch.to(device)
			if pred:
				probx = scatter_add(prob, batch, dim=0, dim_size=bgl.batch_size)
				probs.append(probx)
				names.extend(pdbids)
			if atom_contribution or res_contribution:				
				contribs = [prob[batch==i].reshape((bgl.batch_num_nodes()[i], bgp.batch_num_nodes()[i])) for i in range(bgl.batch_size)]
				if atom_contribution:
					at_contrs.extend([contribs[i].sum(1).cpu().detach().numpy() for i in range(bgl.batch_size)])
				if res_contribution:
					res_contrs.extend([contribs[i].sum(0).cpu().detach().numpy() for i in range(bgl.batch_size)])
	
	if atom_contribution or res_contribution:
		if pred:
			preds = th.cat(probs)
			return [preds.cpu().detach().numpy(),at_contrs,res_contrs]
		else:
			return [None, at_contrs,res_contrs]
	else:
		if pred:
			preds = th.cat(probs)
			return preds.cpu().detach().numpy(), names
		else:
			if not neg_loss:
				return total_loss / len(data_loader.dataset), mdn_loss / len(data_loader.dataset), atom_loss / len(data_loader.dataset), bond_loss / len(data_loader.dataset)
			else:
				return total_loss / len(data_loader.dataset), mdn_pos_loss / pos_nums, mdn_neg_loss / neg_nums, atom_loss / len(data_loader.dataset), bond_loss / len(data_loader.dataset)

def eval_rtmscore(
        model,
        lig_path_list,
        protein_path,
        device,
        batch_size=128,
        num_workers=10
    ):
        data = VSDatasetDynamic(
            ligs=lig_path_list, 
            prot=protein_path, 
            cutoff=10.0, boxSize=None, reflig=None,
            explicit_H=False, use_chirality=True,
            parallel=True, num_workers=num_workers)
        
        test_loader = DataLoader(dataset=data, 
							batch_size=batch_size,
							shuffle=False, 
							num_workers=num_workers,
							collate_fn=collate)
        
        results = run_an_eval_epoch(model, test_loader, pred=True, dist_threhold=5, device=device)
        return results

# if __name__=="__main__":

# 	model = bulid_model("/home/luotian/RTMScore/Allpdb65k_pdbbind2020_hd128_ng20_dt7.0.pth", 0)

# 	print(model)

# 	data = VSDatasetDynamic(
# 		ligs=[
# 			"/home/luotian/HelixSyn_v2/tmp/tmp.mol2", 
# 			"/home/luotian/HelixSyn_v2/tmp/tmp.mol2", 
# 			"/home/luotian/HelixSyn_v2/tmp/tmp.mol2", 
# 			"/home/luotian/data/dude_raw/aa2ar/actives_final.mol2",
# 			"/home/luotian/data/dude_raw/aa2ar/decoys_final.mol2"
# 		], 
# 		prot="/home/luotian/HelixSyn/targets/4zyi/protein.pdb", 
# 		cutoff=10.0, boxSize=None, reflig=None,
# 		explicit_H=False, use_chirality=True,
# 		parallel=True, num_workers=3)

# 	test_loader = DataLoader(dataset=data, 
# 							batch_size=128,
# 							shuffle=False, 
# 							num_workers=3,
# 							collate_fn=collate)

# 	results = run_an_eval_epoch(model, test_loader, pred=True, dist_threhold=5, device=0)	
# 	print(results)

if __name__=="__main__":
	import sys
	import argparse
	import pickle as pkl
	parser = argparse.ArgumentParser()
	parser.add_argument("-i", "--input")
	parser.add_argument("-o", "--output")
	parser.add_argument("--rtmscore-dir", type=str)
	opt = parser.parse_args()
	sys.path.append(opt.rtmscore_dir)

	from model import RTMScore as RTMScoreModel, DGLGraphTransformer

	def bulid_model(model_path, device):
		ligmodel = DGLGraphTransformer(in_channels=41, 
										edge_features=10, 
										num_hidden_channels=128,
										activ_fn=th.nn.SiLU(),
										transformer_residual=True,
										num_attention_heads=4,
										norm_to_apply='batch',
										dropout_rate=0.15,
										num_layers=6
										)
		
		protmodel = DGLGraphTransformer(in_channels=41, 
										edge_features=5, 
										num_hidden_channels=128,
										activ_fn=th.nn.SiLU(),
										transformer_residual=True,
										num_attention_heads=4,
										norm_to_apply='batch',
										dropout_rate=0.15,
										num_layers=6
										)
		
		model = RTMScoreModel(ligmodel, protmodel, 
						in_channels=128, 
						hidden_dim=128, 
						n_gaussians=20, 
						dropout_rate=0.10, 
						dist_threhold=5.0).to(0)
		
		checkpoint = th.load(model_path, map_location=th.device(device))
		model.load_state_dict(checkpoint['model_state_dict']) 
		
		return model

	def setup_rtmscore_model(model_pt, device):
		return bulid_model(model_pt, device)
	
	def batch_rtmscore_func(model_pt, lig_list, protein_pdb_path, device, batch_size, num_cores):
		model = setup_rtmscore_model(model_pt, device)
		ret = eval_rtmscore(
			model, lig_list, protein_pdb_path, device, batch_size=batch_size, num_workers=num_cores
		)

		map_d = dict(zip(*reversed(ret)))

		return [map_d[_lig] if _lig in map_d else -1 for _lig in lig_list]

	def save_pickle(data, path):
		with open(path, "wb") as f:
			pkl.dump(data, f)
			
	def load_pickle(path):
		with open(path, "rb") as f:
			data = pkl.load(f)
			return data
		
	inp = load_pickle(opt.input)
	
	save_pickle(batch_rtmscore_func(**inp), opt.output)

    # print(VINA_docking_func(['CCCC', 'COC'], "/home/luotian/HelixSyn/targets/4zyi/protein.pdb", [11.54,7.62,14.36,23.0,23.0,23.0], 32, "/home/luotian/HelixSyn/tmp"))
