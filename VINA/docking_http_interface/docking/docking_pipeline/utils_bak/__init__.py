"""
Miscellaneous utility functions.
"""
# flake8: noqa
from utils.conformers import ConformerGenerator
# from utils.evaluate import relative_difference
# from utils.evaluate import Evaluator
# from utils.evaluate import GeneratorEvaluator

from utils.coordinate_box_utils import CoordinateBox
from utils.coordinate_box_utils import intersect_interval
from utils.coordinate_box_utils import intersection
from utils.coordinate_box_utils import union
from utils.coordinate_box_utils import merge_overlapping_boxes
from utils.coordinate_box_utils import get_face_boxes

from utils.data_utils import pad_array
from utils.data_utils import get_data_dir
from utils.data_utils import download_url
from utils.data_utils import untargz_file
from utils.data_utils import unzip_file
from utils.data_utils import UniversalNamedTemporaryFile
from utils.data_utils import load_image_files
from utils.data_utils import load_sdf_files
from utils.data_utils import load_csv_files
from utils.data_utils import load_json_files
from utils.data_utils import load_pickle_files
from utils.data_utils import load_data
from utils.data_utils import save_to_disk
from utils.data_utils import load_from_disk
from utils.data_utils import save_dataset_to_disk
from utils.data_utils import load_dataset_from_disk

from utils.debug_utils import get_print_threshold
from utils.debug_utils import set_print_threshold
from utils.debug_utils import get_max_print_size
from utils.debug_utils import set_max_print_size

from utils.fragment_utils import AtomShim
from utils.fragment_utils import MolecularFragment
from utils.fragment_utils import get_partial_charge
from utils.fragment_utils import merge_molecular_fragments
from utils.fragment_utils import get_mol_subset
from utils.fragment_utils import strip_hydrogens
from utils.fragment_utils import get_contact_atom_indices
from utils.fragment_utils import reduce_molecular_complex_to_contacts

from utils.genomics_utils import seq_one_hot_encode
from utils.genomics_utils import encode_bio_sequence

from utils.geometry_utils import unit_vector
from utils.geometry_utils import angle_between
from utils.geometry_utils import generate_random_unit_vector
from utils.geometry_utils import generate_random_rotation_matrix
from utils.geometry_utils import is_angle_within_cutoff
from utils.geometry_utils import compute_centroid
from utils.geometry_utils import subtract_centroid
from utils.geometry_utils import compute_protein_range
from utils.geometry_utils import compute_pairwise_distances

from utils.hash_utils import hash_ecfp
from utils.hash_utils import hash_ecfp_pair
from utils.hash_utils import vectorize

from utils.molecule_feature_utils import one_hot_encode
from utils.molecule_feature_utils import get_atom_type_one_hot
from utils.molecule_feature_utils import construct_hydrogen_bonding_info
from utils.molecule_feature_utils import get_atom_hydrogen_bonding_one_hot
from utils.molecule_feature_utils import get_atom_is_in_aromatic_one_hot
from utils.molecule_feature_utils import get_atom_hybridization_one_hot
from utils.molecule_feature_utils import get_atom_total_num_Hs_one_hot
from utils.molecule_feature_utils import get_atom_chirality_one_hot
from utils.molecule_feature_utils import get_atom_formal_charge
from utils.molecule_feature_utils import get_atom_partial_charge
from utils.molecule_feature_utils import get_atom_total_degree_one_hot
from utils.molecule_feature_utils import get_bond_type_one_hot
from utils.molecule_feature_utils import get_bond_is_in_same_ring_one_hot
from utils.molecule_feature_utils import get_bond_is_conjugated_one_hot
from utils.molecule_feature_utils import get_bond_stereo_one_hot
from utils.molecule_feature_utils import get_bond_graph_distance_one_hot

from utils.rdkit_utils import write_molecule
from utils.rdkit_utils import load_molecule
from utils.rdkit_utils import load_molecule
from utils.rdkit_utils import apply_pdbfixer

from utils.pdbqt_utils import pdbqt_to_pdb
from utils.pdbqt_utils import convert_protein_to_pdbqt
from utils.pdbqt_utils import convert_mol_to_pdbqt

from utils.docking_utils import write_vina_conf
from utils.docking_utils import write_gnina_conf
from utils.docking_utils import read_gnina_log
from utils.docking_utils import load_docked_ligands
from utils.docking_utils import prepare_inputs

from utils.voxel_utils import convert_atom_to_voxel
from utils.voxel_utils import convert_atom_pair_to_voxel
from utils.voxel_utils import voxelize
