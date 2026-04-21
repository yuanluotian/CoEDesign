# import h5py
# import pickle
# from sklearn.model_selection import train_test_split
#
# dataset = h5py.File('/Users/yexianbin/Desktop/docking/docking_pipeline/cnn_model/data_2013_core_rdkit.h5','r')
# X, y = dataset['test_x'],dataset['test_y']
#
# print(X,y)
#

## Bulid dataset
# #test_feature
import os
import h5py
import pickle
import pandas as pd
import numpy as np
from tqdm import *
from glob import glob

from docking_pipeline.feature_extraction import get_features_rdkit

refined_2016_dir = "./refined-set-2016/"
csv_2016 = refined_2016_dir + "index/INDEX_core_data.2016"
csv_2016_refined = refined_2016_dir + "index/INDEX_refined_data.2016"

pdbbind_dir = refined_2016_dir
# out_pkl = "../dataset/set_2016.pkl"
# out_h5 = "../dataset/data_rdkit.h5"

# 2016 core small
dataset_2016 = pd.read_csv(csv_2016, sep='\s+', usecols=[0, 1, 2, 3],
                   names=['pdbid',
                          'resolution',
                          'release_year',
                          'act'], comment='#')
ids_2016 = dataset_2016['pdbid'].tolist()
y_2016 = dataset_2016['act'].tolist()
y_2016 = dict(zip(ids_2016, y_2016))

# 2016 refined large
dataset_2016_refined = pd.read_csv(csv_2016_refined, sep='\s+', usecols=[0, 1, 2, 3],
                   names=['pdbid',
                          'resolution',
                          'release_year',
                          'act'], comment='#')
ids_2016_refined = dataset_2016_refined['pdbid'].tolist()
y_2016_refined = dataset_2016_refined['act'].tolist()
y_2016_refined = dict(zip(ids_2016_refined, y_2016_refined))

# remove core ids from the refined set.
y_2016_refined = {i:y_2016_refined[i] for i in ids_2016_refined if i not in y_2016.keys()}
ids_2016_refined = list(y_2016_refined.keys())

core_ids = ids_2016


from joblib import Parallel, delayed
num_cores = 8
print('use {} cores'.format(num_cores))

def process_pid(p_id):
    protein_file = os.path.join(pdbbind_dir, p_id, p_id + "_protein.pdb")
    ligand_file = os.path.join(pdbbind_dir, p_id, p_id + "_ligand.sdf")
    out_file = os.path.join(pdbbind_dir, p_id, p_id + "_feature.pkl")

    print(p_id)
    if os.path.exists(out_file):
        with open(out_file,'rb') as f:
            tmp_data = pickle.load(f)
            if np.sum(tmp_data.shape) == 88:
                return tmp_data
    else:
        features = None
        return features

    ## Not compute the loooooonger protein !!! 
    try:
        features = get_features_rdkit(protein_file, ligand_file)
        print('finished ', p_id)
        with open(out_file,'wb') as f:
            pickle.dump(features, f )
    except Exception as e:
        print("ERROR in ", p_id , " ", str(e))
    return features

results = Parallel(n_jobs=num_cores)(delayed(process_pid)(pid) for pid in core_ids)
results_refined = Parallel(n_jobs=num_cores)(delayed(process_pid)(pid) for pid in ids_2016_refined)

out_features = {}
for i in range(len(core_ids)):
    out_features[core_ids[i]] = results[i]
for i in range(len(ids_2016_refined)):
    out_features[ids_2016_refined[i]] = results_refined[i]

# with open(out_pkl,'wb') as f:
#     pickle.dump(out_features, f )
# print('par for ended')

# with open(out_pkl, 'rb') as f:
#     out_features = pickle.load(f)

pdb_ids = []
pdb_features = []
ids_check = []
for p in tqdm(core_ids):
    features = out_features[p]
    if features is None:
        ids_check.append(p)
        continue
    pdb_ids.append(p)
    pdb_features.append(features)

test_x = np.array(pdb_features, dtype=np.float32)
test_y = np.array([y_2016[_id] for _id in pdb_ids], dtype=np.float32)
print(ids_check)
print("Shapes in the test set: ", test_x.shape)
print("y:", test_y)


h5f = h5py.File('./core_set_2016_rdkit.h5', 'w')
h5f.create_dataset('data', data=test_x)
h5f.create_dataset('label', data=test_y)
h5f.close()


pdb_ids_refined = []
pdb_features_refined = []
ids_check_refined = []
for p in tqdm(ids_2016_refined):
    features = out_features[p]
    if features is None:
        ids_check_refined.append(p)
        continue
    pdb_ids_refined.append(p)
    pdb_features_refined.append(features)

train_x = np.array(pdb_features_refined, dtype=np.float32)
train_y = np.array([y_2016_refined[_id] for _id in pdb_ids_refined], dtype=np.float32)
print(ids_check_refined)
print("Shapes in the training set: ", train_x.shape)
print("y:", train_y)

# from sklearn.model_selection import train_test_split
#
# train_x, valid_x, train_y, valid_y = train_test_split(train_x, train_y, test_size=0.2, random_state=1)


h5f = h5py.File('./refined_set_2016_rdkit.h5', 'w')
h5f.create_dataset('data', data=train_x)
h5f.create_dataset('label', data=train_y)
h5f.close()