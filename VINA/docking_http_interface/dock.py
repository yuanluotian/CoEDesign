import json
from .docking.docking_pipeline.docking import Docking
from .params import params
import os
from .docking.docking_pipeline.feature_extraction import predict_affinity, get_features_simple


class DockingDTA(object):
    def __init__(self, params):
        self.docker_path = params['docker_path']
        self.ligand_path = params['ligand_path']

        self.docker = Docking(self.docker_path, params)

        self.ligand_input = None
        self.protein_pdbqt = None
        self.ligand_name = None
        self.ligand_pdbqt = None
        self.docked_ligand = None
        self.protein_file = None

        self.pocket = None
        self.docked_output = None
        self.pocket_pqr = None
        self.log = None
        self.pocket_out_path = None

    def _init_dock_class(self, protein_file, p_id=None, user_setting=None):

        self.protein_file = protein_file
        self.protein_pdbqt = protein_file + 'qt'
        self.docker.protein_pdbqt = self.protein_pdbqt
        self.docker.protein_pdb = self.protein_pdbqt
        self.docker.exist_protein = True
        assert os.path.exists(self.protein_pdbqt)

        if p_id is not None and user_setting is None:
            self.pocket_out_path = protein_file.replace('.pdb','_out')
            assert os.path.exists(self.pocket_out_path)


    def _set_pocket(self, p_id=None, user_setting=None):
        """
        Get pocket pqr file given the pocket id
        or use the user_setting pocket_xyz [size_x, size_y, size_z, center_x,center_y,center_z]
        """
        assert p_id is not None or user_setting is not None

        def get_pocket_pqr(p_id):
            return '{}/pockets/pocket{}_vert.pqr'.format(self.pocket_out_path, p_id)

        self.pocket = {}
        if p_id is not None:
            with open(os.path.join(self.pocket_out_path, 'dict_pocket_info.json'), 'r') as f:
                pocket_info = json.load(f)
            self.pocket_pqr = get_pocket_pqr(p_id)
            tmp = pocket_info[str(p_id)]['pocket_xyz']
            self.pocket['id'] = p_id
            self.pocket['vina'] = list(tmp.values())
        else:
            self.pocket['id']  = '_user_defined'
            self.pocket['vina'] = user_setting



    def process_ligand(self, ligand_input, p_id=None, user_setting=None):
        """
        read ligand
        """
        self._set_pocket(p_id, user_setting)

        self.ligand_input = ligand_input
        self.ligand_name, self.ligand_pdbqt = self.docker.prepare_ligand(ligand_input)
        self.docked_output = self.docker.run_docking(self.pocket)

        if p_id is None and user_setting is not None:
            p_id = '_user_defined'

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



    def bind_affinity(self, model_path, model_func, m_id=1):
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





class FinalDocking():
    def __init__(self, dta):
        self.model_path = params['kdeep_path']
        self.dta = dta
        # self.pocket_id = None

    def predict(self, protein_file ,ligand_files, p_id=None, user_setting=None, mode_id=1):

        assert p_id is not None or user_setting is not None
        self.dta._init_dock_class(protein_file, p_id, user_setting)

        res = []
        for ligand in ligand_files:
            # process_ligand to pdbqt and docking
            try:
                self.dta.process_ligand(ligand, p_id=p_id, user_setting=user_setting)
                # aff = self.dta.bind_affinity(self.model_path, predict_affinity, m_id=mode_id)
                # print('The affinity is: ', aff)

                tmp_dict = {}
                tmp_dict['modes'] = self._get_result_mode_files(self.dta.docker.out_path)
                # tmp_dict['kdeep_score'] = str(aff.item())
                tmp_dict['all_modes'] = self.dta.docked_output
            except Exception as e:
                print('smiles invalid: %s' % e)
                tmp_dict = 'smiles invalid.'

            res.append(tmp_dict)

        return res


    def _get_result_mode_files(self, out_path) -> dict:
        '''
        return the result_mode_file of each modes
        '''

        res = []
        file_path = os.path.join(out_path, 'log_vina.txt')

        with open(file_path, 'r') as f:
            flag = False
            for line in f:
                if 'mode' in line:
                    count = 0
                    flag = True
                elif flag and 'done' not in line:
                    count+=1
                    if count >= 3:
                        tmp = [ll for ll in line.strip('\n').split(' ') if ll != '']
                        res.append(tmp[:2])

        res_of_dict = {}
        for list_id, mode in enumerate(res):
            mode_id = list_id + 1
            each_mode_file = self.dta.docker.get_mode(m_id=mode_id)

            tmp = {}
            tmp['docking_score'] = res[list_id][1]
            tmp['docked_file'] = each_mode_file

            res_of_dict[f'{mode_id}'] = tmp

        return res_of_dict




def final_dock(protein_file, ligand_files, pockect_number=None, user_defined=None) -> list:
    dta = DockingDTA(params)
    tools = FinalDocking(dta)
    result = tools.predict(protein_file, ligand_files, p_id=pockect_number, user_setting=user_defined)

    return result

if __name__ == '__main__':
    # # protein_file = '/Users/yexianbin/Desktop/docking_http_interface/data/pdbid/2RP3/2RP3_clean.pdb'
    # protein_file = '/Users/yexianbin/Desktop/docking_http_interface/data/pdb_files/1/protein.pdb'
    # ligand_files = ['./data/pdb_files/1/ligand.pdb','CCCCCC']
    # pocket_number = 1
    # user_defined = None # [40,40,40,50,50,50]
    #
    # result = final_dock(protein_file,ligand_files,pocket_number,user_defined)
    #
    # print(result)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--protein_file',required=True)  # 存放绝对路径
    parser.add_argument('--ligand_files',required=True,nargs='+', help='<Required> Set flag',)
    parser.add_argument('--pocket_number',type=int, default=None)
    parser.add_argument('--user_defined',default=None, nargs='+', help='<Required> Set flag',)
    # user_defined: pocket_xyz[size_x, size_y, size_z, center_x, center_y, center_z]

    args = parser.parse_args()
    print('=========参数=========')
    print(args.protein_file, args.ligand_files, args.pocket_number, args.user_defined)
    print('=========参数=========')

    if args.user_defined:
        tmp = []
        for i in args.user_defined:
            tmp.append(float(i))

        print(tmp)
        args.user_defined = tmp


    result = final_dock(args.protein_file, args.ligand_files, args.pocket_number, args.user_defined)
    print(result)


    json_path = os.path.dirname(args.protein_file) + '/json_result'
    with open(os.path.join(json_path,'step3.json'),'w') as f:
        json.dump(result,f) 