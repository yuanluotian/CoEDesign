# encoding:utf-8
import os

## example 1.
# 用户上传蛋白pdb文件, pdb即时存放在 './data/pdb_files/自定义id/protein.pdb'，input_protein的路径是存放的绝对路径。
# user_defined=True, 自定义口袋的坐标，自定义则pocket_id需要接收一个list ：[center_x,center_y,center_z, size_x, size_y, size_z]
# ligand_files: 用户上传一个分子的pdb文件，即时存放在'./data/pdb_files/自定义id/ligand.pdb', 用list存放该文件的路径
input_json1 = {"input_protein": f'{os.getcwd()}/data/pdb_files/1/protein.pdb',
                  'user_defined': True, 'pocket_id': [40,40,40,50,50,50], # [center_x,center_y,center_z, size_x, size_y, size_z]
                  "ligand_files": ['./data/pdb_files/1/ligand.pdb']}


# example 2.
# 用户提供PDB_id, pdb文件已经提前存放在 './data/pdbid/相应蛋白id中
# user_defined=False, 用户选择自动搜索pocket，pocket_id=1 为默认，不用修改
# ligand_files: 用户输入smiles, .txt .csv. 读取并用list存放所有smiles
input_json2 = {"input_protein": '2RP3',
              'user_defined': False, 'pocket_id': 1, # default 1
              "ligand_files": ['C1CCC(CC1)(C)C','CCCCCC']}