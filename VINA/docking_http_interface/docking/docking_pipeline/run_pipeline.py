import os,sys
sys.path.append('../')
os.environ['KERAS_BACKEND'] = 'tensorflow'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
from .feature_extraction import predict_affinity
from .pipeline import DockingDTA
from ..kalasanty_refined.get_pdb_for_id import PdbClean


params = {}
# params['python_path'] = '/home/bio/miniconda3/envs/mgl/bin/python2'  # path to python2
# params['babel_path'] = '/home/bio/miniconda3/envs/docking/bin/obabel'
#
# params['protein_path'] = '/home/bio/miniconda3/envs/mgl/bin/prepare_receptor4.py'
# params['ligand_path'] = '/home/bio/miniconda3/envs/mgl/bin/prepare_ligand4.py'
# params['reduce_path'] = '/home/bio/yexianbin/web-app/docking_http_interface/docking/docking_pipeline/tools/reduce'
#
# params['docker_path'] = '/home/bio/yexianbin/web-app/docking_http_interface/docking/docking_pipeline/tools/autodock_vina_1_1_2_linux_x86/bin/vina'
# params['fpocket_path'] = '/opt/compiler/gcc-8.2/lib/ld-linux-x86-64.so.2 /home/bio/miniconda3/envs/mgl/bin/fpocket'
#
#
# model_path= "/home/bio/yexianbin/web-app/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/kdeep_res_164.pdparams"


### mac setting
params['python_path'] = '/opt/miniconda3/envs/py2/bin/python2'  # path to python2
params['babel_path'] = '/opt/miniconda3/envs/py3/bin/obabel'

params['protein_path'] = '/opt/miniconda3/envs/py2/bin/prepare_receptor4.py'
params['ligand_path'] = '/opt/miniconda3/envs/py2/bin/prepare_ligand4.py'
params['reduce_path'] = '/Users/yexianbin/Desktop/web-app-714/docking_http_interface/docking/docking_pipeline/tools/reduce'

params['docker_path'] = '/Users/yexianbin/Desktop/web-app-714/docking_http_interface/docking/docking_pipeline/tools/autodock_vina_1_1_2_mac_catalina_64bit/bin/vina'
params['fpocket_path'] = '/opt/miniconda3/envs/py3/bin/fpocket'

model_path="/Users/yexianbin/Desktop/web-app-714/docking_http_interface/docking/docking_pipeline/cnn_model/pdparams/kdeep_res_164.pdparams"
save_dir = '/Users/yexianbin/Desktop/web-app-714/docking_http_interface/data/example/pdbid'

def get_all_mode(out_path):
    file_path = os.path.join(out_path,'log_vina.txt')
    writer = open(os.path.join(out_path,'all_mode.txt'),'w')
    
    with open(file_path,'r') as f:
        flag = False
        for line in f:
            if 'mode' in line:
                flag = True
                writer.write(line)
            elif flag and 'done' not in line:
                writer.write(line)
    writer.close()
    
    f = open(os.path.join(out_path,'all_mode.txt'),'r')
    res = []
    for i,line in enumerate(f):
        if i >=3:
            tmp = [ll for ll in line.strip('\n').split(' ') if ll !='']
            res.append(tmp[:2])

    # return res 
    return res[0][1]  # return the mode 1 



def run_docking(protein_file,ligand_file, pocket_info):

    mode_id = 1
    dta = DockingDTA(params)
    dta.process_protein(protein_file)  # process_protein to pdbqt and get pocket

    # setting the pocket
    if pocket_info[0]:
        pocket_id = pocket_info[1]
    else:
        assert len(pocket_info[1]) == 6
        dta._set_user_pocket(pocket_info[1])
        pocket_id = dta.user_pocket_id

    preds = []
    modes = []
    for ligand in ligand_file:
        print(ligand)
        # process_ligand to pdbqt and docking
        dta.process_ligand(ligand, pocket_id)
        aff = dta.bind_affinity(model_path, predict_affinity, mode_id)
        print('The affinity is: ', aff)
        preds.append(str(aff.item()))

        modes.append(get_all_mode(dta.docker.out_path))

    return {'vina:': modes, 'Kdeep:':preds}




def run_pdbId(pdbid, ligand_file, pocket_info):

    protein_file = save_dir + f'/{pdbid}'
    clean_protein_file = protein_file + f'/{pdbid}_clean.pdb'
    p = PdbClean()
    p.get_clean_protein(out_dir=protein_file,pdbid=pdbid)

    return run_docking(clean_protein_file, ligand_file, pocket_info)

