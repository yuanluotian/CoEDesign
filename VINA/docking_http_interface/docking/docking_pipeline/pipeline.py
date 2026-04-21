import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from .find_pocket import PocketFinder
from .docking import Docking
from .feature_extraction import get_features_simple

class DockingDTA(object):
    """
    The DTA
    """
    def __init__(self, params):
        self.python_path = params['python_path']
        self.babel_path = params['babel_path']
        self.protein_path = params['protein_path']
        self.reduce_path = params['reduce_path']
        self.docker_path = params['docker_path']
        self.ligand_path = params['ligand_path']
        self.fpocket_path = params['fpocket_path']

        self.pfinder = PocketFinder(self.fpocket_path)
        self.docker = Docking(self.docker_path, params)

        self.pfinder_params = None
        self.docker_params = None

        self.protein_file = None
        self.ligand_input = None
        self.protein_pdbqt = None
        self.ligand_name = None
        self.ligand_pdbqt = None
        self.docked_ligand = None

        self.pocket = None
        self.docked_output = None
        self.pocket_pqr = None
        self.log = None

        self.user_pocket_id = None

    def process_protein(self, protein_file):
        """
        process protein
        """
        self.protein_file = protein_file
        self.pfinder.process_protein(protein_file)
        self.protein_pdbqt = self.docker.prepare_protein(protein_file)

    def _set_pocket(self, p_id):
        """
        choose a pocket
        """
        self.pocket_pqr = self.pfinder.get_pocket_pqr(p_id)
        self.pocket = self.pfinder.pocket_info[p_id-1]

    def process_ligand(self, ligand_input, p_id):
        """
        read ligand
        """
        self._set_pocket(p_id)

        self.ligand_input = ligand_input
        self.ligand_name, self.ligand_pdbqt = self.docker.prepare_ligand(ligand_input)
        self.docked_output = self.docker.run_docking(self.pocket)

        self.log = os.path.dirname(self.ligand_pdbqt) + "/log_pocket{}.txt".format(p_id)
        f = open(self.log, 'w')
        f.write('run boundingbox.py\n')
        f.write('load ')
        f.write(self.protein_file)
        f.write('\n')
        f.write('load ')
        f.write(self.ligand_pdbqt)
        f.write('\n')
        f.write('drawPocket(\"{}\")\n'.format(self.pocket_pqr))
        f.write('\n')
        f.write('load ')
        f.write(self.docked_output)
        f.write('\n')
        f.close()

        return self.docker.get_mode(m_id=1)

    def bind_affinity(self, model_path, model_func, m_id = 1):
        """
        predict binding affinity
        """

        self.docked_ligand = self.docker.get_mode(m_id=m_id)
        features = get_features_simple(self.protein_pdbqt, self.docked_ligand)
        y_pred = model_func(features, model_path)

        f = open(self.log, 'a')
        f.write('# The predicted binding affinity of mode {} is: {}'.format(m_id, y_pred))
        f.write('\n\n')
        f.close()

        return y_pred

    @staticmethod
    def compute_bind_affinity(docked_ligand, protein_pdbqt, model_path, model_func):
        """
        compute binding affinity given protein and ligand files
        """
        features = get_features_simple(protein_pdbqt, docked_ligand)
        # weightsFolder = "/Users/liuzijing01/Documents/liuzijing01/"
        # model_path = os.path.join(weightsFolder, "weights.h5")
        y_pred = model_func(features, model_path)

        return y_pred



    def _set_user_pocket(self, pocket_new):
        info_ = {}

        c_x = pocket_new[0]
        c_y = pocket_new[1]
        c_z = pocket_new[2]
        s_x = pocket_new[3]
        s_y = pocket_new[4]
        s_z = pocket_new[5]
        print('User pocket-setting:')
        print(f'pocket center: {c_x}, {c_y}, {c_z}')
        print(f'pocket size: {s_x}, {s_y}, {s_z}')

        self.user_pocket_id = len(self.pfinder.pocket_info) + 1
        info_.update({'id':'_user_defined','vina': [s_x, s_y, s_z, c_x, c_y, c_z]})

        self.pfinder.pocket_info.append(info_)
        