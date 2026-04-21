import json
import numpy as np
from params import params
import os
from docking.docking_pipeline.find_pocket import PocketFinder

class FindPocket():
    def __init__(self, fpocket):
        self.fpocket = fpocket
        self.protein_file = None

    def process_pdb(self, protein_file, auto_search=True):
        self.protein_file = protein_file

        if auto_search:
            self.fpocket.process_protein(protein_file)
            pocket_info = self._get_pocket_info()
            return pocket_info

        else:
            scope = self._get_protein_scope()
            return scope


    def _get_protein_scope(self):
        '''
        get the protein scopes
        Returns
        -------
            list: [min_x, min_y, min_z, max_x, max_y, max_z]
        '''
        geos = []
        with open(self.protein_file) as f:
            for line in f:
                if line.split()[0] == 'ATOM':
                    tmp = line.split()
                    geos.append([float(tmp[6]), float(tmp[7]), float(tmp[8])])

                if line.split()[0] == 'HETATM':
                    break

        geos = np.array(geos)
        min_x, min_y, min_z = np.min(geos, axis=0)
        max_x, max_y, max_z = np.max(geos, axis=0)
        list_xyz = [min_x, min_y, min_z, max_x, max_y, max_z]

        return dict(zip(['min_x', 'min_y', 'min_z', 'max_x', 'max_y', 'max_z'],list_xyz))

    def _get_pocket_info(self):
        '''
        get the pocket_info of proetin_pdb
        score, scope and file_path

        return:
            dict(dict): id: {score, [size_x, size_y, size_z, center_x, center_y, center_z], files_path}
        '''

        pocket_dict = self.fpocket.pocket_info
        pocket_path = self.fpocket.out_path + '/pockets'

        result = {}
        for p_dict in pocket_dict:
            id = p_dict['id']

            tmp = {}
            tmp['score'] = p_dict['Score']
            tmp['pocket_xyz'] = dict(zip(['size_x', 'size_y', 'size_z', 'center_x', 'center_y', 'center_z'],p_dict['vina']))
            tmp['pocket_path'] = os.path.join(pocket_path,f'pocket{id}_atm.pdb')

            result[id] = tmp


        with open(os.path.join(self.fpocket.out_path,'dict_pocket_info.json'),'w') as f:
            json.dump(result,f)

        return result


def find_pocket(protein_file, auto_search):
    fpocket = PocketFinder(finder_path=params['fpocket_path'])
    tools = FindPocket(fpocket)

    result = tools.process_pdb(protein_file, auto_search)

    return result


if __name__ == '__main__':

    # # protein_file =  '/Users/yexianbin/Desktop/docking_http_interface/data/pdbid/2RP3/2RP3_clean.pdb'
    # protein_file = '/Users/yexianbin/Desktop/docking_http_interface/data/pdb_files/1/protein.pdb'
    # auto_search = True
    #
    # r = find_pocket(protein_file,auto_search)
    #
    # print(r)

    # import argparse
    # parser = argparse.ArgumentParser()
    # parser.add_argument('--protein_file',required=True)  # 存放绝对路径
    # parser.add_argument('--auto_search',required=True,choices=[0, 1],type=int)
    # args = parser.parse_args()

    # print('=========参数=========')
    # print(args.protein_file, args.auto_search)
    # print('=========参数=========')

    # result = find_pocket(args.protein_file, args.auto_search)
    # print(result)


    # json_path = os.path.dirname(args.protein_file) + '/json_result'
    # with open(os.path.join(json_path,'step2.json'),'w') as f:
    #     json.dump(result,f) 

    import pickle
    src_dir = '/workspace/Molecular_generation/mol_opt_torch/mol_evolution/docking'
    for file in os.listdir(src_dir):
        if file.endswith('.pkl'):
 
            path = os.path.join(src_dir, file)
            with open(path, 'rb') as f:
                pocket_info = pickle.load(f)
                for key, value in pocket_info.items():
                    protein_path = os.path.join(src_dir, os.path.split(pocket_info[key]['protein_file'])[-1])
                    protein_files = os.path.abspath(protein_path)
                    print(protein_files)
                    result = find_pocket(protein_files, 1)

                    json_path = os.path.dirname(args.protein_file) + '/json_result'
                    with open(os.path.join(json_path,'step2.json'),'w') as f:
                        json.dump(result,f) 


