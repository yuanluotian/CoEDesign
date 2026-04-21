import subprocess
import os


# root = os.getcwd()
root = os.path.join(os.path.dirname(os.path.abspath(__file__)))
params = {}

# params['python_path'] = '/opt/conda/envs/py27/bin/python2'  # path to python2
# params['babel_path'] = '/opt/conda/envs/py36/bin/obabel'

params['python_path'] = '/home/anaconda3/envs/helixsyn_py27/bin/python2'  # py27
params['babel_path'] = '/usr/bin/obabel'    # py36

params['protein_path'] = '/home/luotian/HelixSyn_v2/utils/docking_pipeline/prepare_receptor4.py'
params['ligand_path'] = '/home/luotian/HelixSyn_v2/utils/docking_pipeline/prepare_ligand4.py'
params['reduce_path'] = '/home/luotian/HelixSyn_v2/utils/docking_pipeline/tools/reduce'

params['docker_path'] = '/home/luotian/HelixSyn_v2/utils/docking_pipeline/tools/autodock_vina_1_1_2_linux_x86/bin/vina'
params['fpocket_path'] = '/opt/conda/envs/py27/bin/fpocket'

params['kdeep_path'] = f"{root}/docking/docking_pipeline/cnn_model/pdparams/kdeep_res_164.pdparams"
params['save_dir'] = f'{root}/data/pdbid'


# subprocess.run('chmod 777 {}'.format(params['docker_path']), shell=True, check=True)

