import os
from os.path import join, basename
import requests
import json
import pickle
import hashlib
import multiprocessing as mp
import time
from threading import Timer
import numpy as np
# import pandas as pd

ip = "10.216.184.159"
port = 10234
cpu_cores = 10
HADOOP_FS_NAME = 'afs://cnn-bd-main.afs.baidu.com:9902'
HADOOP_UGI = 'nlp-bcp,bcp2021'
hadoop_fs_path = '/home/pipeline/hadoop-client-heng/hadoop/bin/hadoop fs -Dfs.default.name=%s -Dhadoop.job.ugi=%s -Dfs.afs.impl=org.apache.hadoop.fs.DFileSystem' % (HADOOP_FS_NAME, HADOOP_UGI)
sleep_time = 60

def smiles2pdb(id, smi, out_dir, babel_path):
    if smi.endswith('.pdb'):
        out_path = os.path.join(out_dir, os.path.basename(smi))
        cmd = "cp {} {}".format(smi, out_dir)
        os.system(cmd)
        return id, os.path.basename(out_path)
    else:
        hash = hashlib.new('md5', smi.encode(encoding='utf-8'))
        hash_value =  hash.hexdigest()
        out_path = os.path.join(out_dir, hash_value+'.pdb')
        if not os.path.exists(out_path):
            cmd = "{} -:\"{}\" -opdb -h --gen3d -O {}".format(babel_path, smi, out_path)
            os.system(cmd)
    return id, os.path.basename(out_path)


def process_ligand(smiles_list, babel_path, out_dir, tar_out_dir):
  
    s = time.time()
    current_time = str(int(time.time()))
    out_dir_ = os.path.join(out_dir, current_time)
    os.makedirs(out_dir_)
    pool = mp.Pool(cpu_cores)
    result = [pool.apply_async(smiles2pdb, args=(id, smi, out_dir_, babel_path))
              for id, smi in enumerate(smiles_list)]

    pool.close()
    pool.join()
    parallel_time = time.time() - s

    result = [r.get() for r in result]
    result.sort(key=lambda x: x[0])
    result = [r for id, r in result]
    
    print(f'smiles2pdb time of docking: {parallel_time}')
    tar_path = os.path.join(tar_out_dir, current_time+'.tgz')
    tar_cmd = 'tar -czvf %s %s' % (tar_path, os.path.basename(out_dir_))
    # tar_cmd = 'tar czf %s -C %s .' % (tar_path, out_dir)
    cpwd = os.getcwd()
    os.chdir(out_dir)
    os.system(tar_cmd)
    # import pdb
    # pdb.set_trace()
    os.chdir(cpwd)
    os.system('rm -rf %s' % out_dir)
    return dict(zip(result, smiles_list)), tar_path

def post_docking(protein_pdb_path, pocket_info, lig_path):
    """
    protein_pdb_path: 蛋白pdb文件的本地路径，将以文件的形式发送到服务器端。
    pocket_info: list，格式为 [x, y, z, size_x, size_y, size_z]
    lig_path: hadoop上的ligand压缩包路径，例子：/user/nlp-bcp/yanjunji/docking_pipeline/dataset/L4010_3D.tgz
              压缩包中的内容为`压缩包同名路径/pdb格式的小分子配体文件`：
              L4010_3D
                    |-  L4010_3D10000.pdb
                    |-  L4010_3D10001.pdb
                    |-  L4010_3D10002.pdb
                    |-  L4010_3D10003.pdb
                    |-  L4010_3D10004.pdb
                    |-  L4010_3D10005.pdb
                    |-  L4010_3D10006.pdb
                    |-  L4010_3D10007.pdb
                    |-  L4010_3D10008.pdb
    """
    url = f'http://{ip}:{port}/docking'

    #1.配体Hadoop路径以及节点数
    args_dict = {
        "dry_run": False ,          # 仅返回调用是否成功等信息，不启动任务
        'lig_path': lig_path,
        'pocket_info': ','.join(map(str, pocket_info))  # 口袋信息
    }
    
    #2.蛋白，后缀必须为.pdb
    protein_file = protein_pdb_path
    files = [("file", (basename(protein_file), open(protein_file, 'r')))]
    
    r = requests.post(url, files=files, data=args_dict)    # 上传文件
    flag = json.loads(r.text)['success']
    while not flag:
        r = requests.post(url, files=files, data=args_dict)    
        flag = json.loads(r.text)['success']        
    try:
        print(json.loads(r.text)['success'])
        print(json.loads(r.text)['message'])
        print(json.loads(r.text)['case_name'])
    except Exception:
        print(r.text)
    return json.loads(r.text)

def docking_get_result(case_name):
    """
    向服务器询问 `case_name` 任务的结果，如果已经运行完，则会返回成功标记和结果文件；否则提示等待。

    {
     'success': True, 
     'table_hadoop_path': '/user/nlp-bcp/yanjunji/docking_pipeline/output/docking_2023-06-14_191316/result/docking_2023-06-14_191316_result.csv', 
     'docking_res_hadoop_path': '/user/nlp-bcp/yanjunji/docking_pipeline/output/docking_2023-06-14_191316', 
     'message': 'Caculation done. Please download the result table file from hadoop.'
    }

    返回的table形如：
        ligand, top_score
        Targetmol10046,-9.9
        Targetmol10000,-8.3
        Targetmol10062,-7.4
        Targetmol10017,-5.9
        Targetmol10019,-7.6
        Targetmol10064,-9.1
        Targetmol10089,-8.0
        Targetmol10043,-7.2
        Targetmol1008,-4.6
        Targetmol10044,-7.5
    """
    args_dict = {
        'case_name': case_name,
    }
    url = f'http://{ip}:{port}/docking_get_result'

    r = requests.post(url, data=args_dict)
    print(json.loads(r.text))
    print(json.loads(r.text)['success'])
    print(json.loads(r.text)['message'])
    return json.loads(r.text)



def process_taosu(tgz_path, file2smi_path, babel_path, protein_pdb_path, pocket_info,
        out_dir, tar_out_dir, download_table_dir, download_pose_dir):
    with open(file2smi_path, 'rb') as f:
        file2smi = pickle.load(f)    
    # for file in os.listdir(pdb_dir):
    #     if not file.endswith('.tgz'):
    #         continue
    # time.sleep(np.random.rand()* 3)
    cur_time = str(int(time.time()*10000000))
    hadoop_cmd = '%s -mkdir /user/nlp-bcp/yanjunji/docking_pipeline/dataset/mol_gen/%s' % (hadoop_fs_path, cur_time) 
    os.system(hadoop_cmd)

    lig_path = tgz_path
    hadoop_cmd = '%s -put %s /user/nlp-bcp/yanjunji/docking_pipeline/dataset/mol_gen/%s' % (hadoop_fs_path, lig_path, cur_time) 
    os.system(hadoop_cmd)

    hadoop_lig_path = os.path.join('/user/nlp-bcp/yanjunji/docking_pipeline/dataset/mol_gen/%s' % cur_time, os.path.basename(lig_path))
    res = post_docking(protein_pdb_path, pocket_info, hadoop_lig_path)
    case_name = res['case_name']
    print('case_name', case_name)
    q_res = docking_get_result(case_name)
    success = q_res['success']
    while not success:
        time.sleep(sleep_time)
 
        q_res = docking_get_result(case_name)
        success = q_res['success']
    table_hadoop_path = q_res['table_hadoop_path']
    # import pdb
    # pdb.set_trace()
    hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, table_hadoop_path, download_table_dir) 
    os.system(hadoop_cmd)

    docking_res_hadoop_path = q_res['docking_res_hadoop_path']
    hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, docking_res_hadoop_path, download_pose_dir) 
    os.system(hadoop_cmd)


    with open(os.path.join(download_table_dir, os.path.basename(table_hadoop_path)), 'r')as f:
        docking_res = f.read().splitlines()[1:]
    smi_list = []
    score_list = []
    docking_list = []
    base_dir = tgz_path.split('/')[-1].split('.')[0]

    for i, item in enumerate(docking_res):
        file_name, score = item.split(',')
        smi = file2smi[os.path.join(base_dir, file_name+'.pdb')]
        score = float(score)
        # dock_file = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_pose_data/', file_name))
        smi_list.append(smi)
        score_list.append(score)
        # docking_list.append(dock_file)
    # current_time = str(int(time.time()))

    out_file = os.path.join(out_dir, '%s.txt' % base_dir)
    with open(out_file, 'w') as f:
        for smi, score in zip(smi_list, score_list):
            f.write('%s\t%f\n' % (smi, score))
    return out_file

            
    
def pipeline_taosu(pdb_dir, file2smi_path, babel_path, protein_pdb_path, pocket_info, cpu_cores):
    protein_name = os.path.basename(protein_pdb_path).split('.')[0]
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/results', protein_name)
    tar_out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/tar_data', protein_name)
    download_table_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_table_data', protein_name)
    download_pose_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_pose_data', protein_name)
    if not os.path.exists(download_pose_dir):
        os.mkdir(download_pose_dir)
    if not os.path.exists(download_table_dir):
        os.mkdir(download_table_dir)
    if not os.path.exists(tar_out_dir):
        os.mkdir(tar_out_dir)  
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)  
    pool = mp.Pool(cpu_cores)
    tgz_paths = []
    for file in os.listdir(pdb_dir):
        if file.endswith('.tgz'):
            tgz_paths.append(os.path.join(pdb_dir, file))
    # process_taosu(tgz_paths[0], file2smi_path, babel_path, protein_pdb_path, pocket_info, 
    #             out_dir, tar_out_dir, download_table_dir, download_pose_dir)
    result = [pool.apply_async(process_taosu, args=(tgz_path, file2smi_path, babel_path, protein_pdb_path, pocket_info, 
                out_dir, tar_out_dir, download_table_dir, download_pose_dir))
              for id, tgz_path in enumerate(tgz_paths)]
    pool.close()
    pool.join()
    result = [r.get() for r in result]
    # result = [r for id, r in result]
    total_result = []
    total_result_path = os.path.join(out_dir, 'total_result.txt')
    for path in result:
        with open(path, 'r') as f:
            data = f.read().splitlines()
            total_result.extend(data)
    # protein_name = os.path.basename(protein_pdb_path).split('.')[0]
    with open(total_result_path, 'w') as f:
        for line in total_result:
            f.write(line + '\n')
    return total_result_path

def pipeline(smiles_list, babel_path, protein_pdb_path, pocket_info):
    # import pdb
    # pdb.set_trace()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/mpi_data')
    tar_out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/tar_data')
    download_table_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_table_data')
    download_pose_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_pose_data')
    if not os.path.exists(download_pose_dir):
        os.mkdir(download_pose_dir)
    if not os.path.exists(download_table_dir):
        os.mkdir(download_table_dir)
    if not os.path.exists(tar_out_dir):
        os.mkdir(tar_out_dir)    
    if not os.path.exists(out_dir):
        os.mkdir(out_dir)
    file2smi, lig_path = process_ligand(smiles_list=smiles_list, babel_path=babel_path, out_dir=out_dir, tar_out_dir=tar_out_dir)
    cur_time = str(int(time.time()))
    hadoop_cmd = '%s -put %s /user/nlp-bcp/yanjunji/docking_pipeline/dataset/mol_gen/%s' % (hadoop_fs_path, lig_path, cur_time)
    os.system(hadoop_cmd)

    hadoop_lig_path = os.path.join('/user/nlp-bcp/yanjunji/docking_pipeline/dataset/mol_gen/%s' % cur_time, os.path.basename(lig_path))
    res = post_docking(protein_pdb_path, pocket_info, hadoop_lig_path)
    case_name = res['case_name']
    print('case_name', case_name)
    q_res = docking_get_result(case_name)
    success = q_res['success']
    while not success:
        time.sleep(sleep_time)
 
        q_res = docking_get_result(case_name)
        success = q_res['success']
    table_hadoop_path = q_res['table_hadoop_path']
    # import pdb
    # pdb.set_trace()
    # hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, table_hadoop_path, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_table_data/')) 
    hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, table_hadoop_path, download_table_dir) 
    os.system(hadoop_cmd)

    docking_res_hadoop_path = q_res['docking_res_hadoop_path']
    # hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, docking_res_hadoop_path, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_pose_data/')) 
    hadoop_cmd = '%s -get %s %s' % (hadoop_fs_path, docking_res_hadoop_path, download_pose_dir) 

    os.system(hadoop_cmd)


    with open(os.path.join(download_table_dir, os.path.basename(table_hadoop_path)), 'r')as f:
        docking_res = f.read().splitlines()[1:]
    smi_list = []
    score_list = []
    docking_list = []
    for i, item in enumerate(docking_res):
        file_name, score = item.split(',')
        smi = file2smi[file_name+'.pdb']
        score = float(score)
        # dock_file = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../data/download_pose_data/', file_name))
        smi_list.append(smi)
        score_list.append(score)
        # docking_list.append(dock_file)
    return smi_list, score_list, None




if __name__ == "__main__":
    # #1.post_docking
    # protein_pdb_path = "./demo/6mjw/6mjw_protein.pdb"
    # pocket_info = [35.34, 11.82, 10.77, 20, 20, 20]
    # lig_path = "/user/nlp-bcp/yanjunji/docking_pipeline/dataset/Targetmol100.tgz"
    # post_docking(protein_pdb_path, pocket_info, lig_path)
    
    # #2.get_result
    # # docking_get_result('2023-06-14_191316')
    
    # with open('../data/taosu.txt', 'r') as f:
    #     smiles_list = f.read().splitlines()[:10]
    # babel_path = '/home/pipeline/anaconda3/envs/py36/bin/obabel'
    # # process_ligand(smiles_list, babel_path)
    # protein_pdb_path = "../data/6mjw/protein/6mjw.pdb"
    # pocket_info = [35.34, 11.82, 10.77, 20, 20, 20]
    # pipeline(smiles_list, babel_path, protein_pdb_path, pocket_info)

    # res = docking_get_result('2023-06-19_190008')

    # pdb_dir = '/home/ssd4/taosu_pdb/sub_1w'
    # file2smiles = '/home/ssd4/taosu_pdb/sub_1w/dict_path_smiles.pkl'
    pdb_dir = '/home/ssd4/taosu_pdb/result_1kw_new/'
    file2smiles = '/home/ssd4/taosu_pdb/dict_path_smile_new.pkl'
    # pdb_dir = '/home/pipeline/hit-to-lead/molecule-chef/docking/smiles_docking/result'
    # file2smiles = '/home/ssd4/taosu_pdb/dict_path_smile_new.pkl'
    babel_path = '/home/pipeline/anaconda3/envs/py36/bin/obabel'
    # protein_pdb_path = "../data/6mjw/protein/6mjw.pdb"
    # pocket_info = [35.34, 11.82, 10.77, 20, 20, 20]
    # protein_pdb_path = "../data/4zyi/protein/4zyi_remove_water.pdb"
    # pocket_info = [11.535718256756757,7.620204243243242,14.355522148648646, 23,23,23]

    # protein_pdb_path = "../data/6mjw/protein/6mjw.pdb"
    # pocket_info = [35.34, 11.82, 10.77, 20, 20, 20]


    protein_pdb_path = "../data/cdk5/protein/7VDP.pdb"
    pocket_info = [54,-38,56, 21,21,21]

    # protein_pdb_path = "/home/pipeline/hit-to-lead/molecule-chef/docking/smiles_docking/result/protein/6mjw/6mjw_jiahao.pdb"
    # pocket_info = [35.34, 11.82, 10.77, 20, 20, 20]
    # protein_pdb_path = "/home/pipeline/hit-to-lead/molecule-chef/docking/smiles_docking/result/protein/4zyi/4zyi_remove_water-0_jiahao.pdb"
    # pocket_info = [11.535718256756757,7.620204243243242,14.355522148648646, 23,23,23]
    # file2smiles = '/home/ssd4/taosu_pdb/dict_path_smile_new.pkl'

    # protein_pdb_path = "/home/pipeline/hit-to-lead/molecule-chef/docking/smiles_docking/result/protein/cdk5/7VDP_pure-0_jiahao.pdb"
    # pocket_info = [54,-38,56, 21,21,21]
    cpu_cores = 10
    pipeline_taosu(pdb_dir, file2smiles, babel_path, protein_pdb_path, pocket_info, cpu_cores)

