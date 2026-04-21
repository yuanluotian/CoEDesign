import json
from params import params
import os
import subprocess
import sys
# sys.path.append(os.path.dirname(os.path.abspath(__file__)) )
from docking.kalasanty_refined.get_pdb_for_id import PdbClean

class ProteinPrepare():
    def __init__(self, params):
        self.protein_path = params['protein_path']
        self.reduce_path = params['reduce_path']
        self.python_path = params['python_path']
        self.babel_path = params['babel_path']
        self.save_dir = params['save_dir']
        self.protein_file = None
        self.protein_pdb = None
        self.protein_pdbqt = None


    def get_pdb_from_pdbid(self, pdbid):
        protein_file = os.path.join(self.save_dir,f'{pdbid}')
        self.protein_file = os.path.join(protein_file,f'{pdbid}_clean.pdb')
        p = PdbClean()
        p.get_clean_protein(out_dir=protein_file, pdbid=pdbid)

        self._prepare_protein()

        return self.protein_pdb


    def get_pdb_from_file(self, file):
        self.protein_file = file

        self._prepare_protein()

        return self.protein_pdb


    def _prepare_protein(self, parameters=None):
        """
        read the protein file
        pdb -> pdbqt ( .pdbqt is used for vina)
        """
        # process the file
        if os.path.isfile(self.protein_file):
            self.protein_name = os.path.splitext(self.protein_file)[0].split('/')[-1]
            f_type = os.path.splitext(self.protein_file)[-1]

            if f_type == '.pdb':
                babel_cmd = "/opt/conda/envs/py36/bin/obabel -ipdb %s -h -opdb -O %s" % (self.protein_file, self.protein_file)
                subprocess.run(babel_cmd, shell=True, check=True)
                self.protein_pdb = self.protein_file
            elif f_type in ['.mol2', 'sdf']:
                self.protein_pdb = os.path.splitext(self.protein_file)[0] + '.pdb'
                babel_cmd = "{} {} -opdb -h -O {}".format(self.babel_path, self.protein_file, self.protein_pdb)
                subprocess.run(babel_cmd, shell=True, check=True)
            else:
                raise IOError('Protein file type: {} not supported.'.format(f_type))
        else:
            raise ValueError('Please input a file name')

        self.protein_pdbqt = self.protein_pdb + 'qt'
        protein_cmd = "{} {} -r {} -o {}  -U nphs_lps_waters".format(self.python_path, self.protein_path, self.protein_pdb, self.protein_pdbqt)
        print(protein_cmd)
        subprocess.run(protein_cmd, shell=True)



def get_protein(input_protein) -> dict :
    tools = ProteinPrepare(params)

    if input_protein.endswith('.pdb') or input_protein.endswith('.mol2') or input_protein.endswith('.sdf'):
        pdb_file = tools.get_pdb_from_file(input_protein)
    else:
        pdb_file = tools.get_pdb_from_pdbid(input_protein)

    assert os.path.exists(tools.protein_pdbqt)

    return {'protein_file': pdb_file}


if __name__ == '__main__':
    # print(get_protein('2RP3'))

    # print(get_protein('/Users/yexianbin/Desktop/docking_http_interface/data/pdb_files/1/protein.pdb'))

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--protein_file',required=True)  # 存放绝对路径
    args = parser.parse_args()

    result = get_protein(args.protein_file)
    print(result)


    # json_path = os.path.dirname(result['protein_file']) 
    # print(json_path)
    # if not os.path.exists(json_path):
    #     os.mkdir(json_path)

    # with open(os.path.join(json_path,'step1.json'),'w') as f:
    #     json.dump(result,f) 

    # result = get_protein('/workspace/Molecular_generation/mol_opt_torch/mol_evolution/tmp_dir/4ztf.pdb')
    # result = get_protein('/workspace/Molecular_generation/mol_opt_torch/mol_evolution/tmp_dir/4jt9.pdb')
    # result = get_protein('/workspace/Molecular_generation/mol_opt_torch/mol_evolution/AIXB/7rc9_pure.pdb')
    # result = get_protein('/workspace/Molecular_generation/mol_opt_torch/mol_evolution/process/xiandao/proteins/4zyi/4zyi_pure.pdb')
    # result = get_protein('/workspace/Molecular_generation/mol_opt_torch/mol_evolution/process/xiandao/proteins/4zyi/4zyi_remove_water.pdb')
    # print(result)

    # import pickle
    # src_dir = '/workspace/Molecular_generation/mol_opt_torch/mol_evolution/p2m_rec_fix'
    # for file in os.listdir(src_dir):
    #     if file.endswith('.pkl'):
 
    #         path = os.path.join(src_dir, file)
    #         with open(path, 'rb') as f:
    #             pocket_info = pickle.load(f)
    #             for key, value in pocket_info.items():
    #                 protein_path = os.path.join(src_dir, os.path.split(pocket_info[key]['protein_file'])[-1])
    #                 protein_files = os.path.abspath(protein_path)
    #                 result = get_protein(protein_files)
    #                 print(result)


    #                 json_path = os.path.dirname(result['protein_file']) 
    #                 print(json_path)
    #                 if not os.path.exists(json_path):
    #                     os.mkdir(json_path)

    #                 with open(os.path.join(json_path,'step1.json'),'w') as f:
    #                     json.dump(result,f) 