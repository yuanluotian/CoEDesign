# Docking
import os
import subprocess
import time

class Docking(object):
    """
    docking with vina
    """

    def __init__(self, docker_path, params, num_modes=9):
        docker_name = docker_path.split('/')[-1]
        if docker_name == 'vina':
            self.docker_path = docker_path
        else:
            raise NotImplementedError('Only support vina now.')

        # vina parameters
        self.exhaustiveness = 8
        self.num_modes = num_modes
        self.ncpus = 8

        self.exist_protein = False
        self.out_path = None
        self.out_mode_pdbqt = None
        self.out_pdbqt = None
        self.vina_conf = None

        self.python_path = params['python_path']
        self.babel_path = params['babel_path']
        self.protein_path = params['protein_path']
        self.reduce_path = params['reduce_path']
        self.ligand_path = params['ligand_path']
        self.pocket = None

        self.protein_name = None
        self.protein_pdb = None
        self.protein_pdbqt = None

        self.ligand_name = None
        self.ligand_pdb = None
        self.ligand_pdbqt = None

    def prepare_protein(self, protein_file, parameters=None):
        """
        read the protein file
        """
        # process the file
        if os.path.isfile(protein_file):
            self.protein_name = os.path.splitext(protein_file)[0].split('/')[-1]
            f_type = os.path.splitext(protein_file)[-1]

            if f_type == '.pdb':
                self.protein_pdb = protein_file
                babel_cmd = "{} {} > {}".format(self.reduce_path, protein_file, self.protein_pdb)
            elif f_type in ['.mol2', 'sdf']:
                self.protein_pdb = os.path.splitext(protein_file)[0] + '.pdb'
                babel_cmd = "{} {} -opdb -h -O {}".format(self.babel_path, protein_file, self.protein_pdb)
                subprocess.run(babel_cmd, shell=True, check=True)
            else:
                raise IOError('Protein file type: {} not supported.'.format(f_type))
        else:
            raise ValueError('Please input a file name')

        self.protein_pdbqt = self.protein_pdb + 'qt'
        protein_cmd = "{} {} -r {} -o {} -U nphs_lps_waters".format(self.python_path, self.protein_path, self.protein_pdb, self.protein_pdbqt)
        print('protein_cmd:', protein_cmd)
        subprocess.run(protein_cmd, shell=True)
        self.exist_protein = True
        return self.protein_pdbqt

    def prepare_ligand(self, ligand_file, parameters=None, ids=None):
        """
        process the ligand file
        """

        # TODO energy minimization: obminimize -sd -c 1e-5 *.pdb > out.pdb
        # or obminimize -ff Ghemical *.pdb > out.pdb
        if not self.exist_protein:
            raise RuntimeError("No protein found. Input protein first...")

        if os.path.isfile(ligand_file):
            self.ligand_name = os.path.splitext(ligand_file)[0].split('/')[-1]
            self.out_path = os.path.splitext(self.protein_pdb)[0] + '_' + self.ligand_name
            subprocess.run('mkdir -p {}'.format(self.out_path), shell=True, check=True)
            f_type = os.path.splitext(ligand_file)[-1]
            if f_type == '.pdb':
                self.ligand_pdb = ligand_file
                babel_cmd = "{} {} -opdb -h -O {}".format(self.babel_path, ligand_file, self.ligand_pdb)
            elif f_type in ['.mol2', '.sdf']:
                self.ligand_pdb = os.path.splitext(ligand_file)[0] + '.pdb'
                babel_cmd = "{} {} -opdb -h -O {}".format(self.babel_path, ligand_file, self.ligand_pdb)
                subprocess.run(babel_cmd, shell=True, check=True)
                print(babel_cmd)
            else:
                raise IOError('File type: {} not supported.'.format(f_type))
        elif isinstance(ligand_file, str): # SMILES string
            if ids is not None:
                self.ligand_name = str(int(time.time())) + '_' + str(ids)
            else:
                self.ligand_name = str(int(time.time()))

            self.out_path = os.path.splitext(self.protein_pdb)[0] + '_' + self.ligand_name
            subprocess.run('mkdir -p {}'.format(self.out_path), shell=True, check=True)
            self.ligand_pdb = self.out_path + '/ligand.pdb'
            babel_cmd = "{} -:\"{}\" -opdb -h --gen3d -O {}".format(self.babel_path, ligand_file, self.ligand_pdb)
            subprocess.run(babel_cmd, shell=True, check=True)
        else:
            raise ValueError('Please input a file name')

        self.ligand_pdbqt =  self.out_path + '/ligand.pdbqt'

        # ligand_cmd = "{} {} -l {} -o {} -A hydrogens -U nphs_lps_waters".format(self.python_path, self.ligand_path, self.ligand_pdb, self.ligand_pdbqt)
        ligand_cmd = "{} {} -l {} -o {}  -U nphs_lps_waters".format(self.python_path, self.ligand_path, self.ligand_pdb, self.ligand_pdbqt)

        # bug in prepare_ligand4.py?
        print(ligand_cmd)
        tmp = os.getcwd()
        os.chdir(os.path.dirname(self.ligand_pdb))
        subprocess.run(ligand_cmd, shell=True, check=False)
        os.chdir(tmp)
        return self.ligand_name, self.ligand_pdbqt

    def run_docking(self, pocket):
        """
        run docking of the given pocket
        """
        self.pocket = pocket
        self.out_pdbqt = self.out_path + '/pocket{}_docked.pdbqt'.format(pocket['id'])

        # build config file
        self.vina_conf = self.out_path + '/conf_pocket{}.txt'.format(pocket['id'])


        with open(self.vina_conf, 'w') as f:
            f.write("receptor = {}\n".format(self.protein_pdbqt))
            f.write("ligand = {}\n".format(self.ligand_pdbqt))
            f.write("out = {}\n".format(self.out_pdbqt))
            f.write("center_x = {}\n".format(pocket['vina'][3]))
            f.write("center_y = {}\n".format(pocket['vina'][4]))
            f.write("center_z = {}\n".format(pocket['vina'][5]))
            f.write("size_x = {}\n".format(pocket['vina'][0]))
            f.write("size_y = {}\n".format(pocket['vina'][1]))
            f.write("size_z = {}\n".format(pocket['vina'][2]))
            f.write("exhaustiveness = {}\n".format(self.exhaustiveness))
            f.write("cpu = {}\n".format(self.ncpus)) #use 16 cpus
            f.write("num_modes = {}\n".format(self.num_modes))
            f.write("log = {}/log_vina.txt".format(self.out_path))

        vina_cmd = "{} --config {}".format(self.docker_path, self.vina_conf)
        subprocess.run(vina_cmd, shell=True, check=True)

        return self.out_pdbqt

    def get_mode(self, m_id = 1):
        """
        # seperate docking modes
        """
        id_mode = m_id # use the best pose
        with open(self.out_pdbqt, 'r') as f:
            writing = False
            for line in f:
                # MODEL 1
                # REMARK VINA RESULT:      -5.1      0.000      0.000
                # ...
                # ...
                # ENDMDL
                if line.strip() == "MODEL {}".format(id_mode):
                    self.out_mode_pdbqt = self.out_path + '/pocket{}_docking{}.pdbqt'.format(self.pocket['id'],id_mode)
                    writer = open(self.out_mode_pdbqt, 'w')
                    writing = True
                elif line.strip() == "ENDMDL" and writing:
                    writer.close()
                    break
                elif writing:
                    if line.split(':')[0] == "REMARK VINA RESULT":
                        print(line)
                    writer.write(line)

        return self.out_mode_pdbqt


   

