from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from scipy.spatial.distance import cdist


@dataclass
class MolecularGraph:
    nodes: torch.Tensor
    edges: torch.Tensor
    source: torch.Tensor
    target: torch.Tensor
    positions: torch.Tensor

    def to(self, device):
        return MolecularGraph(
            self.nodes.to(device),
            self.edges.to(device),
            self.source.to(device),
            self.target.to(device),
            self.positions.to(device),
        )


ATOM_SYMBOLS = ('C', 'N', 'O', 'S', 'F', 'P', 'Cl', 'Br', 'I', 'B', 'Si', 'Fe', 'Zn', 'Cu', 'Mn', 'Mo', 'other')
HYBRIDIZATIONS = (
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
    'other',
)
BOND_STEREO = ('STEREONONE', 'STEREOANY', 'STEREOZ', 'STEREOE')
RESIDUE_NAMES = (
    'GLY', 'ALA', 'VAL', 'LEU', 'ILE', 'PRO', 'PHE', 'TYR',
    'TRP', 'SER', 'THR', 'CYS', 'MET', 'ASN', 'GLN', 'ASP',
    'GLU', 'LYS', 'ARG', 'HIS', 'MSE', 'CSO', 'PTR', 'TPO',
    'KCX', 'CSD', 'SEP', 'MLY', 'PCA', 'LLP', 'M', 'X',
)
PROTEIN_NAMES = set(RESIDUE_NAMES) - {'M', 'X'}
ELEMENT_MASS = Chem.GetPeriodicTable()


def _one_hot(value, options, unknown=True):
    if unknown and value not in options:
        value = options[-1]
    if not unknown and value not in options:
        raise ValueError(f'Feature value {value} is not in {options}')
    return [float(value == item) for item in options]


def ligand_graph(molecule):
    if molecule is None or molecule.GetNumConformers() == 0:
        raise ValueError('A ligand with a 3D conformer is required')
    mol = Chem.RemoveHs(Chem.Mol(molecule), sanitize=False)
    if mol.GetNumConformers() == 0:
        raise ValueError('Ligand has no conformer after hydrogen removal')
    Chem.AssignStereochemistryFrom3D(mol)
    nodes = []
    for atom in mol.GetAtoms():
        feature = (
            _one_hot(atom.GetSymbol(), ATOM_SYMBOLS)
            + _one_hot(atom.GetDegree(), tuple(range(7)), unknown=False)
            + [float(atom.GetFormalCharge()), float(atom.GetNumRadicalElectrons())]
            + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
            + [float(atom.GetIsAromatic())]
            + _one_hot(atom.GetTotalNumHs(), tuple(range(5)))
        )
        nodes.append(feature)
    chiral = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    for index, label in Chem.FindMolChiralCenters(mol, force=True, includeUnassigned=True, useLegacyImplementation=False):
        chiral[index, {'R': 0, 'S': 1}.get(label, 2)] = 1.0
    nodes = np.concatenate((np.asarray(nodes, dtype=np.float32), chiral), axis=1)
    sources = []
    targets = []
    edges = []
    for bond in mol.GetBonds():
        bond_type = bond.GetBondType()
        feature = [
            float(bond_type == Chem.rdchem.BondType.SINGLE),
            float(bond_type == Chem.rdchem.BondType.DOUBLE),
            float(bond_type == Chem.rdchem.BondType.TRIPLE),
            float(bond_type == Chem.rdchem.BondType.AROMATIC),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
        ] + _one_hot(str(bond.GetStereo()), BOND_STEREO)
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        sources.extend((a, b))
        targets.extend((b, a))
        edges.extend((feature, feature))
    coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    if not np.isfinite(coords).all():
        raise ValueError('Ligand coordinates must be finite')
    return MolecularGraph(
        torch.as_tensor(nodes, dtype=torch.float32),
        torch.as_tensor(np.asarray(edges, dtype=np.float32).reshape(-1, 10)),
        torch.tensor(sources, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        torch.as_tensor(coords, dtype=torch.float32),
    )


def _read_residues(protein_path):
    path = Path(protein_path)
    if not path.is_file():
        raise FileNotFoundError(f'Protein PDB not found: {path}')
    residues = OrderedDict()
    with path.open() as stream:
        for line in stream:
            if line.startswith('ENDMDL'):
                break
            if not (line.startswith('ATOM  ') or line.startswith('HETATM')):
                continue
            residue_name = line[17:20].strip().upper()
            if residue_name not in PROTEIN_NAMES:
                continue
            alternate = line[16:17]
            if alternate not in (' ', 'A', '1'):
                continue
            atom_name = line[12:16].strip()
            element = line[76:78].strip().title()
            if not element:
                element = ''.join(char for char in atom_name if char.isalpha()).title()
                element = element[:1]
            try:
                mass = ELEMENT_MASS.GetAtomicWeight(element)
                xyz = np.asarray([float(line[i:i + 8]) for i in (30, 38, 46)], dtype=np.float64)
            except (ValueError, RuntimeError):
                continue
            if not np.isfinite(xyz).all():
                continue
            key = (line[21], line[22:26], line[26], residue_name)
            if key not in residues:
                residues[key] = {'name': residue_name, 'chain': line[21], 'names': [], 'xyz': [], 'mass': []}
            residue = residues[key]
            if atom_name in residue['names']:
                continue
            residue['names'].append(atom_name)
            residue['xyz'].append(xyz)
            residue['mass'].append(mass)
    result = list(residues.values())
    for res in result:
        res['xyz'] = np.asarray(res['xyz'], dtype=np.float64)
        res['mass'] = np.asarray(res['mass'], dtype=np.float64)
        res['atoms'] = dict(zip(res['names'], res['xyz']))
    return result


def _angle(p0, p1, p2, p3):
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    norm = np.linalg.norm(b1)
    if norm < 1e-8:
        return 0.0
    b1 /= norm
    v = b0 - b0.dot(b1) * b1
    w = b2 - b2.dot(b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v).dot(w), v.dot(w))) * 0.01)


def _dihedrals(residues, i):
    res = residues[i]
    atom = res['atoms']
    previous = residues[i - 1] if i > 0 and residues[i - 1]['chain'] == res['chain'] else None
    following = residues[i + 1] if i + 1 < len(residues) and residues[i + 1]['chain'] == res['chain'] else None
    if previous is not None and 'C' in previous['atoms'] and 'N' in atom:
        if np.linalg.norm(previous['atoms']['C'] - atom['N']) > 2.0:
            previous = None
    if following is not None and 'C' in atom and 'N' in following['atoms']:
        if np.linalg.norm(atom['C'] - following['atoms']['N']) > 2.0:
            following = None
    def get(records):
        if any(name not in current['atoms'] for current, name in records):
            return 0.0
        return _angle(*(current['atoms'][name] for current, name in records))
    phi = get([(previous, 'C'), (res, 'N'), (res, 'CA'), (res, 'C')]) if previous else 0.0
    psi = get([(res, 'N'), (res, 'CA'), (res, 'C'), (following, 'N')]) if following else 0.0
    omega = get([(previous, 'CA'), (previous, 'C'), (res, 'N'), (res, 'CA')]) if previous else 0.0
    sidechain = next((name for name in ('CG', 'CG1', 'OG', 'OG1', 'SG') if name in atom), None)
    chi1 = get([(res, 'N'), (res, 'CA'), (res, 'CB'), (res, sidechain)]) if sidechain else 0.0
    return [phi, psi, omega, chi1]


def _residue_features(residues, i):
    res = residues[i]
    atoms = res['atoms']
    xyz = res['xyz']
    if len(xyz) > 1 and all(name in atoms for name in ('CA', 'C', 'N', 'O')):
        dist = cdist(xyz, xyz)
        pairs = dist[np.triu_indices(len(xyz), 1)]
        d = lambda a, b: float(np.linalg.norm(atoms[a] - atoms[b]) * 0.1)
        distances = [float(pairs.max() * 0.1), float(pairs.min() * 0.1), d('CA', 'O'), d('O', 'N'), d('N', 'C')]
    else:
        distances = [0.0] * 5
    return _one_hot(res['name'], RESIDUE_NAMES) + distances + _dihedrals(residues, i)


def protein_graph(protein_path, reference_xyz, pocket_cutoff=10.0, edge_cutoff=10.0):
    reference_xyz = np.asarray(reference_xyz, dtype=np.float64)
    if reference_xyz.ndim != 2 or reference_xyz.shape[1] != 3 or not np.isfinite(reference_xyz).all():
        raise ValueError('Reference ligand coordinates must have shape [N,3]')
    residues = _read_residues(protein_path)
    selected = [res for res in residues if float(cdist(res['xyz'], reference_xyz).min()) <= pocket_cutoff]
    if not selected:
        raise ValueError('No protein residues found in the ligand pocket')
    for res in selected:
        if len(res['xyz']) > 24:
            raise ValueError('RTMScore supports at most 24 atoms per protein residue')
    nodes = np.asarray([_residue_features(selected, i) for i in range(len(selected))], dtype=np.float32)
    padded = np.full((len(selected), 24, 3), np.nan, dtype=np.float32)
    center = []
    ca = []
    for i, res in enumerate(selected):
        padded[i, :len(res['xyz'])] = res['xyz']
        center.append(np.average(res['xyz'], axis=0, weights=res['mass']))
        ca.append(res['atoms'].get('CA', res['xyz'].mean(axis=0)))
    center = np.asarray(center)
    ca = np.asarray(ca)
    source, target, edges = [], [], []
    for i, res_i in enumerate(selected):
        for j, res_j in enumerate(selected):
            if i == j:
                continue
            distances = cdist(res_i['xyz'], res_j['xyz'])
            if distances.min() > edge_cutoff:
                continue
            connected = 0.0
            if abs(i-j) == 1 and res_i['chain'] == res_j['chain']:
                a, b = (res_i, res_j) if i < j else (res_j, res_i)
                if 'C' in a['atoms'] and 'N' in b['atoms']:
                    connected = float(np.linalg.norm(a['atoms']['C'] - b['atoms']['N']) < 1.9)
            source.append(i)
            target.append(j)
            edges.append([
                connected,
                float(np.linalg.norm(ca[i] - ca[j]) * 0.1),
                float(np.linalg.norm(center[i] - center[j]) * 0.1),
                float(distances.min() * 0.1),
                float(distances.max() * 0.1),
            ])
    return MolecularGraph(
        torch.as_tensor(nodes, dtype=torch.float32),
        torch.as_tensor(np.asarray(edges, dtype=np.float32).reshape(-1, 5)),
        torch.tensor(source, dtype=torch.long),
        torch.tensor(target, dtype=torch.long),
        torch.as_tensor(padded, dtype=torch.float32),
    )
