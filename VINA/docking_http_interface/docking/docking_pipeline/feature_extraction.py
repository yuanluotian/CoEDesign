#test_feature
import os
import sys
import h5py
import numpy as np

from sklearn.metrics import r2_score

from tqdm import *
# from oddt import datasets
from moleculekit.molecule import Molecule
from moleculekit.tools.voxeldescriptors import getVoxelDescriptors
from moleculekit.tools.atomtyper import prepareProteinForAtomtyping
from moleculekit.smallmol.smallmol import SmallMol

from rdkit.Chem import Descriptors
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import ChemicalFeatures
from rdkit import RDConfig
from io import StringIO
# from utils import pdbqt_to_pdb
# os.environ["NUMEXPR_MAX_THREADS"]="40"

def apply_pdbfixer(mol,
                   add_missing=True,
                   hydrogenate=True,
                   pH=7.4,
                   remove_heterogens=True,
                   is_protein=True):
  """
  Apply PDBFixer to a molecule to try to clean it up.

  Parameters
  ----------
  mol: Rdkit Mol
    Molecule to clean up.
  add_missing: bool, optional
    If true, add in missing residues and atoms
  hydrogenate: bool, optional
    If true, add hydrogens at specified pH
  pH: float, optional
    The pH at which hydrogens will be added if `hydrogenate==True`. Set to 7.4 by default.
  remove_heterogens: bool, optional
    Often times, PDB files come with extra waters and salts attached.
    If this field is set, remove these heterogens.
  is_protein: bool, optional
    If false, then don't remove heterogens (since this molecule is
    itself a heterogen).

  Returns
  -------
  Rdkit Mol

  Note
  ----
  This function requires RDKit and PDBFixer to be installed.
  """
  molecule_file = None
  try:
    from rdkit import Chem
    pdbblock = Chem.MolToPDBBlock(mol)
    pdb_stringio = StringIO()
    pdb_stringio.write(pdbblock)
    pdb_stringio.seek(0)
    import pdbfixer
    fixer = pdbfixer.PDBFixer(pdbfile=pdb_stringio)
    
    if add_missing:
      fixer.findMissingResidues()
    if is_protein and remove_heterogens:
      # False here specifies that water is to be removed
      fixer.removeHeterogens(False)
    if add_missing:
      fixer.findMissingAtoms()
      # fixer.addMissingAtoms()
    # if hydrogenate:
    #   fixer.addMissingHydrogens(pH)
    hydrogenated_io = StringIO()
    import simtk
    simtk.openmm.app.PDBFile.writeFile(fixer.topology, fixer.positions,
                                       hydrogenated_io)
    hydrogenated_io.seek(0)
    return Chem.MolFromPDBBlock(
        hydrogenated_io.read(), sanitize=False, removeHs=False)
  except ValueError as e:
    logger.warning("Unable to add hydrogens %s", e)
    # raise MoleculeLoadException(e)
  finally:
    try:
      os.remove(molecule_file)
    except (OSError, TypeError):
      pass

def get_center(ligand_file):
    """get the center of a ligand
    """
    if ligand_file.endswith('sdf'):
        ligand = Chem.SDMolSupplier(ligand_file, sanitize = False)
        ligand = ligand[0]
    elif ligand_file.endswith('mol2'):
        ligand = Chem.MolFromMol2File(ligand_file, sanitize = False)
    elif ligand_file.endswith('pdb'):
        ligand = Chem.MolFromPDBFile(ligand_file, sanitize = False)
    elif ligand_file.endswith('pdbqt'):
        pdb_block = pdbqt_to_pdb(ligand_file)
        ligand = Chem.MolFromPDBBlock(str(pdb_block), sanitize = False)
    else:
        raise ValueError("Unrecognized file type for {}".format(str(ligand_file)))

    pos = ligand.GetConformers()
    pos = pos[0].GetPositions()
    return pos.mean(axis=0)


def get_rdFeatures_ligand(ligand_file):
    """Get rdkit feature of a ligand

    Returns
    -------
    rdMol : rdkit molecule
    features_mol : np.ndarray
        A 2D array of size (n_atoms, 8) containing the effect of each channel
    """
    if ligand_file.endswith('sdf'):
        ligand = Chem.SDMolSupplier(ligand_file, sanitize = False)
        ligand = ligand[0]
    elif ligand_file.endswith('mol2'):
        ligand = Chem.MolFromMol2File(ligand_file, sanitize = False)
    elif ligand_file.endswith('pdb'):
        ligand = Chem.MolFromPDBFile(ligand_file, sanitize = False)
    elif ligand_file.endswith('pdbqt'):
        pdb_block = pdbqt_to_pdb(ligand_file)
        ligand = Chem.MolFromPDBBlock(str(pdb_block), sanitize = False)
    else:
        raise ValueError("Unrecognized file type for {}".format(str(ligand_file)))

    ligand.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(ligand,Chem.SanitizeFlags.SANITIZE_FINDRADICALS | \
        Chem.SanitizeFlags.SANITIZE_KEKULIZE | \
        Chem.SanitizeFlags.SANITIZE_SETAROMATICITY | \
        Chem.SanitizeFlags.SANITIZE_SETCONJUGATION | \
        Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION | \
        Chem.SanitizeFlags.SANITIZE_SYMMRINGS, catchErrors=True)

    ligand = Chem.AddHs(ligand, addCoords=True) # addCoords = True
    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
    
    rdMol = ligand
    feats = factory.GetFeaturesForMol(rdMol)
    rdMol.ComputeGasteigerCharges()

    n_atoms = rdMol.GetNumAtoms()
    n_channels = 8
    features_mol = np.zeros((n_atoms,n_channels))

    feature_map = {"Hydrophobe": 0,
                "LumpedHydrophobe": 0,
                "Aromatic": 1,
                "Acceptor": 2,
                "Donor": 3,
                "PosIonizable": 4,
                "NegIonizable": 5}

    # compute the mol features
    for i in range(len(feats)):
        feature_name = feats[i].GetFamily()
        if feature_name not in feature_map:
            continue
        else: 
            features_mol[feats[i].GetAtomIds(), feature_map[feature_name]] = 1

    for i in range(n_atoms):
        s = rdMol.GetAtomWithIdx(i).GetSymbol()
        if s in ['Mg','Zn','Mn','Ca','Fe']:
            features_mol[i,6] = 1
        if s is not 'H':
            features_mol[i,7] = 1
    return rdMol, features_mol


def get_rdFeatures_protein(protein_file):
    """rdkit featurization of a protein

    Get the binary molecule features
    # channel 0: Hydrophobic
    # channel 1: Aromatic
    # channel 2: Hydrogen bond acceptor
    # channel 3: Hydrogen bond donor
    # channel 4: Positive ionizable: atom with positive charge
    # channel 5: Negative ionizable: atom with negative charge
    # channel 6: Metal: atom symbol Mg or Zn or Mn or Ca or Fe
    # channel 7: Excluded volume, all atom types (not H)

    Returns
    -------
    rdMol : rdkit molecule
    features_mol : np.ndarray
        A 2D array of size (n_atoms, 8) containing the effect of each channel
    """

    if protein_file.endswith('mol2'):
        protein = Chem.MolFromMol2File(protein_file, sanitize = False)
    elif protein_file.endswith('pdb'):
        protein = Chem.MolFromPDBFile(protein_file, sanitize = False)
    else:
        raise ValueError("Unrecognized file type for {}".format(str(protein_file)))

    
    #protein = apply_pdbfixer(protein)  # common fix pdb
    protein = Chem.RemoveHs(protein, sanitize=False) # addCoords = True
    protein.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(protein, Chem.SanitizeFlags.SANITIZE_FINDRADICALS | \
        Chem.SanitizeFlags.SANITIZE_KEKULIZE | \
        Chem.SanitizeFlags.SANITIZE_SETAROMATICITY | \
        Chem.SanitizeFlags.SANITIZE_SETCONJUGATION | \
        Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION | \
        Chem.SanitizeFlags.SANITIZE_SYMMRINGS, catchErrors=True)
    protein = Chem.AddHs(protein, addCoords=True, addResidueInfo=True) # addCoords = True

    #Chem.SanitizeMol(protein)
    #protein = Chem.AddHs(protein, addCoords=True, addResidueInfo=True) # addCoords = True

    fdefName = os.path.join(RDConfig.RDDataDir, 'BaseFeatures.fdef')
    factory = ChemicalFeatures.BuildFeatureFactory(fdefName)

    rdMol = protein
    feats = factory.GetFeaturesForMol(rdMol)
    rdMol.ComputeGasteigerCharges()

    n_atoms = rdMol.GetNumAtoms()
    n_channels = 8
    features_mol = np.zeros((n_atoms, n_channels))

    feature_map = {"Hydrophobe": 0,
                "LumpedHydrophobe": 0,
                "Aromatic": 1,
                "Acceptor": 2,
                "Donor": 3,
                "PosIonizable": 4,
                "NegIonizable": 5}

    # compute the mol features
    for i in range(len(feats)):
        feature_name = feats[i].GetFamily()
        if feature_name not in feature_map:
            continue
        else: 
            features_mol[feats[i].GetAtomIds(), feature_map[feature_name]] = 1

    for i in range(n_atoms):
        s = rdMol.GetAtomWithIdx(i).GetSymbol()
        if s in ['Mg','Zn','Mn','Ca','Fe']:
            features_mol[i,6] = 1
        if s is not 'H':
            features_mol[i,7] = 1
    return rdMol, features_mol


def get_3DFeatures(rdMol, features_mol, grid_center = None, grid_size = [24,24,24], grid_step = 1.0):
    """3D featurization of a rdkit mol

    Returns
    -------
    features_3D : np.ndarray
        A 2D array of size (prod(grid_size), 8) containing the effect of each channel
    """
    n_atoms = rdMol.GetNumAtoms()
    pt = Chem.GetPeriodicTable()
    pos = rdMol.GetConformers()
    pos = pos[0].GetPositions()

    if grid_center is None:
        # compute the protein centre as the center
        grid_size = np.mean(pos, axis=0)

    grid = np.mgrid[0:grid_size[0],0:grid_size[1],0:grid_size[2]]
    grid = grid.astype(float)
    grid = grid * grid_step
    grid[0,:] = grid[0,:] + grid_center[0] - grid_size[0]*grid_step/2
    grid[1,:] = grid[1,:] + grid_center[1] - grid_size[1]*grid_step/2
    grid[2,:] = grid[2,:] + grid_center[2] - grid_size[2]*grid_step/2
    grid = grid.reshape((3,-1))
    grid = np.moveaxis(grid, 0, -1)

    n_features = np.prod(grid_size)
    n_channels = features_mol.shape[1]
    features_3D = np.zeros((n_features, n_channels))

    for i in range(n_atoms):
        a_xyz = pos[i,:]
        r_vdw = pt.GetRvdw(rdMol.GetAtoms()[i].GetAtomicNum())
        r = np.linalg.norm(grid - a_xyz, axis=1)
        f_tmp = 1.0 - np.exp(-pow(r_vdw/r,12))
        for k in np.where(features_mol[0,:])[0]:
            features_3D[:,k] = np.maximum(features_3D[:,k],f_tmp)

    return np.reshape(features_3D,(*grid_size,-1))


def get_features_rdkit(protein_file, ligand_file):
    """get features using rdkit
    """
    ligand_mol, channels_ligand = get_rdFeatures_ligand(ligand_file)
    protein_mol, channels_protein = get_rdFeatures_protein(protein_file)
    grid_center = get_center(ligand_file)
    features_protein = get_3DFeatures(protein_mol, channels_protein, grid_center = grid_center)
    features_ligand = get_3DFeatures(ligand_mol, channels_ligand, grid_center = grid_center)
    return np.concatenate((features_protein, features_ligand), axis=3)

def get_features(protein_file, ligand_file, validitychecks=False):
   
    prot = Molecule(protein_file)
    slig = SmallMol(ligand_file, force_reading=True)
    l_center = slig.getCenter()

    prot = prepareProteinForAtomtyping(prot, verbose=False)
    cube_size = [24, 24, 24]

    prot_vox, prot_centers, prot_N = getVoxelDescriptors(prot, buffer=1, version=1,
                                                         center=l_center, boxsize=cube_size,
                                                         validitychecks=validitychecks)
    prot_vox1 = prot_vox.reshape(*cube_size,-1)

    # prot_vox, prot_centers, prot_N = getVoxelDescriptors(prot, buffer=1, version=2,
    #                                                      center=l_center, boxsize=cube_size,
    #                                                      validitychecks=validitychecks)
    prot_vox2 = prot_vox.reshape(*cube_size,-1)

    lig_vox, lig_centers, lig_N = getVoxelDescriptors(slig, buffer=1, center=l_center, boxsize=cube_size)
    lig_vox = lig_vox.reshape(*cube_size,-1)
    return np.concatenate((prot_vox1, lig_vox), axis=3), np.concatenate((prot_vox2, lig_vox), axis=3)


def get_features_simple(protein_file, ligand_file, validitychecks=False):
    """Get features with htmd
    version 1
    """
    prot = Molecule(protein_file)
    slig = Molecule(ligand_file)
    l_center = np.mean(slig.coords.reshape(-1, 3), axis=0)
    # prot = prepareProteinForAtomtyping(prot, verbose=False, validitychecks=validitychecks)
    cube_size = [24, 24, 24]

    prot_vox, prot_centers, prot_N = getVoxelDescriptors(prot, buffer=1, version=1,
                                                         center=l_center, boxsize=cube_size,
                                                         validitychecks=validitychecks)
    prot_vox1 = prot_vox.reshape(*cube_size,-1)

    lig_vox, lig_centers, lig_N = getVoxelDescriptors(slig, buffer=1, center=l_center, boxsize=cube_size, validitychecks=validitychecks, version=1)
    lig_vox = lig_vox.reshape(*cube_size,-1)
    return np.concatenate((prot_vox1, lig_vox), axis=3)


def predict_affinity(input_feature, weights_filepath):
    """
    predict one input
    """
    # model_input = Input(shape=(24, 24, 24, 16))
    # model = Model(inputs=model_input, outputs=Squeeze_model(model_input))
    # model.compile(optimizer=optimizers.adam(lr=1e-4, beta_1=0.99, beta_2=0.999),
    #             loss='mean_squared_error')
    
    # model.load_weights(weights_filepath)
    # y_pred=model.predict(input_feature.reshape( 1 ,*input_feature.shape))

    # for test kdeep
    from . import cnn_model
    y_pred = cnn_model.predict(input_feature=input_feature,weights_filepath=weights_filepath)
    return y_pred.flatten()

def predict_affinities(input_features, weights_filepath):
    """
    predict multiple binding affinities
    """
    model_input = Input(shape=(24, 24, 24, 16))
    model = Model(inputs=model_input, outputs=Squeeze_model(model_input))
    model.compile(optimizer=optimizers.adam(lr=1e-4, beta_1=0.99, beta_2=0.999),
                loss='mean_squared_error')
                
    model.load_weights(weights_filepath)
    y_pred=model.predict(input_features)
    return y_pred.flatten()


def concordance_index(y, f):
    """Compute the concordance index (CI).
    Args:
        y (ndarray): 1-dim ndarray representing the Kd from the ground truth.
        f (ndarray): 1-dim ndarray representing the predicted Kd from the model.
    Returns:
        ci (float): the concordance index.
    """
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y)-1
    j = i-1
    z = 0.0
    S = 0.0
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z = z+1
                u = f[i] - f[j]
                if u > 0:
                    S = S + 1
                elif u == 0:
                    S = S + 0.5
            j = j - 1
        i = i - 1
        j = i-1
    ci = S/z
    return ci