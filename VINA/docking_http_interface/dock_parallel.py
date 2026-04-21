import multiprocessing as mp
from joblib import Parallel, delayed
from joblib import parallel_backend
import time
import json
from .docking.docking_pipeline.docking import Docking
from .params import params
import os
import subprocess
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
            self.pocket_out_path = protein_file.replace('.pdb', '_out')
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
            self.pocket['id'] = '_user_defined'
            self.pocket['vina'] = user_setting

    def process_ligand(self, ids, ligand_input, p_id=None, user_setting=None):
        """
        read ligand
        """
        self._set_pocket(p_id, user_setting)

        self.ligand_input = ligand_input
        self.ligand_name, self.ligand_pdbqt = self.docker.prepare_ligand(ligand_input, ids=ids)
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

    def predict(self, protein_file, ligand_file, p_id=None, user_setting=None, id=None, mode_id=1, rule=False, compute_aff=True):

        assert p_id is not None or user_setting is not None
        self.dta._init_dock_class(protein_file, p_id, user_setting)

        try:
        
            self.dta.process_ligand(ids=id, ligand_input=ligand_file, p_id=p_id, user_setting=user_setting)
            # aff = self.dta.bind_affinity(self.model_path, predict_affinity, m_id=mode_id)
            if compute_aff:
                aff1 = self.dta.bind_affinity('/workspace/Molecular_generation/mol_opt_torch/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/round2/CV1/best_model', predict_affinity, m_id=mode_id)
                aff2 = self.dta.bind_affinity('/workspace/Molecular_generation/mol_opt_torch/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/round2/CV2/best_model', predict_affinity, m_id=mode_id)
                aff3 = self.dta.bind_affinity('/workspace/Molecular_generation/mol_opt_torch/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/round2/CV3/best_model', predict_affinity, m_id=mode_id)
                aff4 = self.dta.bind_affinity('/workspace/Molecular_generation/mol_opt_torch/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/round2/CV4/best_model', predict_affinity, m_id=mode_id)
                aff5 = self.dta.bind_affinity('/workspace/Molecular_generation/mol_opt_torch/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/round2/CV5/best_model', predict_affinity, m_id=mode_id)
                
                aff = (aff1 + aff2 + aff3 + aff4 + aff5) / 5
                tmp_dict['kdeep_score'] = str(aff.item())

                print('The affinity is: ', aff)

            tmp_dict = {}
            tmp_dict['modes'] = self._get_result_mode_files(self.dta.docker.out_path, rule)
            if rule:
                if 'docked_post_file' in tmp_dict['modes']['1']:
                    with open(tmp_dict['modes']['1']['docked_post_file'], 'r') as f:
                        pose_score = f.read().strip()
                tmp_dict['pose_score'] = float(pose_score)
                # tmp_dict['kdeep_score'] = str(aff.item() + float(pose_score))
                # print('pose score %s, aff %s, kdeep %s'  % (pose_score, aff.item(), tmp_dict['kdeep_score']))
 
            tmp_dict['all_modes'] = self.dta.docked_output
            # import pdb
            # pdb.set_trace()
        except Exception as e:
            print('err:',e)
            tmp_dict = 'smiles invalid.'

        return tmp_dict

    def _get_result_mode_files(self, out_path, rule) -> dict:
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
                    count += 1
                    if count >= 3:
                        tmp = [ll for ll in line.strip('\n').split(' ') if ll != '']
                        res.append(tmp[:2])

        res_of_dict = {}
        # import pdb
        # pdb.set_trace()
        # for list_id, mode in enumerate(res):
        #     mode_id = list_id + 1
        #     each_mode_file = self.dta.docker.get_mode(m_id=mode_id)

        #     tmp = {}
        #     tmp['docking_score'] = res[list_id][1]
        #     tmp['docked_file'] = each_mode_file

        #     res_of_dict[f'{mode_id}'] = tmp
        for list_id, mode in enumerate(res):
            mode_id = list_id + 1
            each_mode_file = self.dta.docker.get_mode(m_id=mode_id)
            tmp = {}
            tmp['docking_score'] = res[list_id][1]
            tmp['docked_file'] = each_mode_file
            if rule:
                if mode_id == 1:
                    cmd = '%s %s --docked_dir %s' % (params['python_path'], os.path.join(os.path.dirname(__file__), 'bindingpose_score.py'), os.path.dirname(each_mode_file))
                    print('cmd:', cmd)
                    subprocess.run(cmd, shell=True)
                    out_path = os.path.join(os.path.dirname(each_mode_file), 'pose_score.txt')
                    if os.path.exists(out_path):
                        tmp['docked_post_file'] = out_path
                    else:
                        tmp['docked_post_file'] = ''
            res_of_dict[f'{mode_id}'] = tmp
        return res_of_dict


def final_dock(id, protein_file, ligand_file, pockect_number=None, user_defined=None, rule=False, compute_aff=True) -> tuple:
    dta = DockingDTA(params)
    tools = FinalDocking(dta)
    result = tools.predict(protein_file, ligand_file, p_id=pockect_number, user_setting=user_defined,
                           id=id, rule=rule, compute_aff=compute_aff)

    return id, result


def parallel_dock(protein_file, ligand_files: list, pocket_number=None, user_defined=None, cpu_cores=4, rule=False, compute_aff=True):
    s = time.time()
    # id = 0
    # result = final_dock(id, protein_file, ligand_files[id], pocket_number, user_defined, rule, compute_aff)

    pool = mp.Pool(cpu_cores)
    result = [pool.apply_async(final_dock, args=(id, protein_file, smi, pocket_number, user_defined, rule, compute_aff))  for id, smi in enumerate(ligand_files)]

    pool.close()
    pool.join()

    parallel_time = time.time() - s


    result = [r.get() for r in result]
    result.sort(key=lambda x: x[0])
    result = [r for id, r in result]



    print(f'Total time of docking: {parallel_time}')

    return result


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--protein_file', required=True)  # 存放绝对路径
    parser.add_argument('--ligand_files', required=True, nargs='+', help='<Required> Set flag', )
    parser.add_argument('--pocket_number', type=int, default=None)
    parser.add_argument('--user_defined', default=None, nargs='+', help='<Required> Set flag', )
    # user_defined: pocket_xyz[size_x, size_y, size_z, center_x, center_y, center_z]
    args = parser.parse_args()

    # ## for test
    # args.ligand_files = ['O1CC[C@@H](NC(=O)[C@@H](Cc2cc3cc(ccc3nc2N)-c2ccccc2C)C)CC1(C)C',
    #                      'CC(O)C',
    #                      'C=CCc1ccc(OCC(=O)N(CC)CC)c(OC)c1',
    #                      'CC(=O)O[C@H](c1ccc(Cl)c(Cl)c1)C(Cl)(Cl)Cl',
    #                      'CCCCCC',
    #                      'O=C(C[S@@](=O)C(c1ccccc1)c1ccccc1)NO']

    print('===========================')
    print(args.protein_file, args.ligand_files, args.pocket_number, args.user_defined)
    print('===========================')

    if args.user_defined:
        tmp = []
        for i in args.user_defined:
            tmp.append(float(i))

        print(tmp)
        args.user_defined = tmp

    result = parallel_dock(args.protein_file, args.ligand_files, args.pocket_number, args.user_defined)

    json_path = os.path.dirname(args.protein_file) + '/json_result'
    with open(os.path.join(json_path, 'step3.json'), 'w') as f:
        json.dump(result, f)


    # s = time.time()
    #
    # # multi-processing
    # pool = mp.Pool(4)
    # result = [pool.apply_async(final_dock, args=(id, args.protein_file, smi, args.pocket_number, args.user_defined))
    #           for id, smi in enumerate(args.ligand_files)]
    #
    # pool.close()
    # pool.join()
    # multi-processing

    # # multi-threading
    # result = []
    # def collect(id, protein_file, smi, pocket_number, user_defined):
    #     x = final_dock(id, protein_file, smi, pocket_number, user_defined)
    #     result.append(x)
    # with parallel_backend('threading',n_jobs=4):
    #     Parallel(require='sharedmem')(delayed(collect)(id, args.protein_file, smi, args.pocket_number, args.user_defined)
    #                                             for id, smi in enumerate(args.ligand_files))
    # # multi-threading

    # parallel_time = time.time() - s
    #
    # result = [r.get() for r in result]
    # result.sort(key=lambda x: x[0])
    # result = [ r for id, r in result]
    #
    # json_path = os.path.dirname(args.protein_file) + '/json_result'
    # with open(os.path.join(json_path,'step3.json'),'w') as f:
    #     json.dump(result,f)
    #
    # print(f'total_time: {parallel_time}')

    # ## single thread
    # s = time.time()
    # result = [ final_dock(id, args.protein_file, smi, args.pocket_number, args.user_defined)[1] for id, smi in enumerate(args.ligand_files) ]
    # single_time = time.time() - s
    #
    # json_path = os.path.dirname(args.protein_file) + '/json_result'
    # with open(os.path.join(json_path, 'step3_single.json'), 'w') as f:
    #     json.dump(result, f)

    # print(f'single_time: {single_time}')
