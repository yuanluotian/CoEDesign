# find pocket
import os
import subprocess

import numpy as np

from rdkit import Chem
class PocketFinder(object):
    """
    find the pocket
    """
    def __init__(self, finder_path):
        finder_name = finder_path.split('/')[-1]
        if finder_name == 'fpocket':
            self.finder_path = finder_path
        else:
            raise NotImplementedError('Only support fpocket now.')

        self.parameters = None
        self.pdb_file = None
        self.protein_name = None
        self.out_path = None
        self.out_pdb = None
        self.out_pqr = None
        self.out_info = None
        self.pocket_info = None

        self.protein_scopes = None

    def process_protein(self, file_path, parameters=None):
        """
        find the pocket of a protein
        """
        # check if the input is *.pdb
        if os.path.isfile(file_path):
            self.out_path = os.path.splitext(file_path)[0] + '_out'
            self.protein_name = os.path.splitext(file_path)[0].split('/')[-1]
            f_type = os.path.splitext(file_path)[-1]

            if f_type == '.pdb':
                self.pdb_file = file_path
            elif f_type == '.mol2':
                prefix = file_path.split('.')[0]
                self.pdb_file = '{}.pdb'.format(prefix)
                mol = Chem.MolFromMol2File(file_path, removeHs=False)
                Chem.MolToPDBFile(mol, self.pdb_file)
            else:
                raise IOError('File type: {} not supported.'.format(f_type))
        else:
            raise ValueError('Please input a file name')

        if parameters is None:
            self.parameters = ""
        else:
            self.parameters = ""
            pass
            # TODO: process parameters for fpocket

        print('Start finding pocket.')
        finder_cmd = '{} -f {} {}'.format(self.finder_path, self.pdb_file, self.parameters)

        subprocess.run(finder_cmd, shell=True, check=True)
        self.out_pdb = '{}/{}_out.pdb'.format(self.out_path, self.protein_name)
        self.out_info = '{}/{}_info.txt'.format(self.out_path, self.protein_name)
        self.out_pqr = '{}/{}_pockets.pqr'.format(self.out_path, self.protein_name)

        self.pocket_info = self._process_result()


    def get_pocket_pqr(self, p_id):
        """
        Get pocket pqr file given the pocket id
        """
        if p_id > len(self.pocket_info):
            raise ValueError('Pocket id is larger than the number of pockets')  
        return '{}/pockets/pocket{}_vert.pqr'.format(self.out_path, p_id)


    def _process_result(self):
        """
        process the result of fpocket
        """

        pocket_info = []
        # read the _info.txt
        with open(self.out_info) as f:
            for line in f:
                if len(line.split('\t')) == 1:
                    if len(line.split(' ')) == 3:
                        pocket = {}
                        pocket['id'] = line.split(' ')[1]
                    else:
                        pocket_info.append(pocket)
                else:
                    pocket[line.split(':')[0].strip()] = float(line.split(':')[1].strip())

        # read the .pqr file; pocket_info[idx]['geometry'] contians [x,y,z,van der Waals radius]
        idx = 1
        geo = []
        with open(self.out_pqr) as f:
            for line in f:
                if line.split()[0] == 'ATOM':
                    tmp = line.split()
                    if idx == int(tmp[4]):
                        geo.append(np.array([float(tmp[5]), float(tmp[6]), float(tmp[7]), float(tmp[9])]))
                    elif idx == int(tmp[4])-1:
                        pocket_info[idx-1]['geometry'] = np.array(geo)
                        geo = []
                        idx = int(tmp[4])
                elif 'END' in line:
                    pocket_info[idx-1]['geometry'] = np.array(geo)

        # Autodock vina needs the center and size of the search box
        for pocket in pocket_info:
            min_x = np.min(pocket['geometry'][:,0] - pocket['geometry'][:,3])
            min_y = np.min(pocket['geometry'][:,1] - pocket['geometry'][:,3])
            min_z = np.min(pocket['geometry'][:,2] - pocket['geometry'][:,3])

            max_x = np.max(pocket['geometry'][:,0] + pocket['geometry'][:,3])
            max_y = np.max(pocket['geometry'][:,1] + pocket['geometry'][:,3])
            max_z = np.max(pocket['geometry'][:,2] + pocket['geometry'][:,3])

            size_x = max_x - min_x
            size_y = max_y - min_y
            size_z = max_z - min_z

            center_x = min_x + size_x/2
            center_y = min_y + size_y/2
            center_z = min_z + size_z/2

            pocket['vina'] = [size_x, size_y, size_z, center_x, center_y, center_z]

        return pocket_info
