import os
import sys
import h5py
from tqdm import tqdm

import paddle
# device = 'gpu:4' if paddle.fluid.is_compiled_with_cuda() else 'cpu'
paddle.set_device('cpu') # cpu for predicting

from glob import glob
from model import SqueezeNet, ResSqueezeNet
from dataset import KdeepDataset,get_train_val_data
from dataset import concordance_index

import paddle.nn.functional as F
import numpy as np


# data_dir = './core_set_2016_rdkit.h5'
# h5f = h5py.File(data_dir, 'r')
# data = h5f['data'][:]
# data = np.moveaxis(data, -1, 1)  # change to channel_first
# label = h5f['label'][:]
# h5f.close()
data_dir = './data.h5'
test_x, test_y = get_train_val_data(h5_file=data_dir,mode='test') 


test_data = KdeepDataset(test_x,test_y)
batch_size = 4

# network = SqueezeNet(16)
network = ResSqueezeNet(16)

model = paddle.Model(network)
model.prepare()

model_prefix = 'kdeep_res'

f = open('log_test.txt', 'a')
f.write('Bulid_dataset.py data: {}; model name: {}\n'.format(data_dir, model_prefix))
def test(network,epoch):
    model_name = "./pdparams/{}_{}.pdparams".format(model_prefix, epoch)
    print(f'loading the model params from {model_name} .....')

    para_state_dict = paddle.load(model_name)
    network.set_state_dict(para_state_dict)

    pred_test = np.zeros(len(test_data))
    true_test = np.zeros(len(test_data))
    import pdb;pdb.set_trace()
    with paddle.no_grad():
        network.eval()
        for i in tqdm(range(len(test_data))):
            x_data,y_data = test_data.get_augmented_data([i])
            y_data = paddle.unsqueeze(y_data, 1)
            pred_test[i] = np.mean(network(x_data).numpy())
            true_test[i] = y_data.numpy()[0]
            #print('finish testing protein {}, MSE is: {}'.format(i,(true_test[i]-pred_test[i])**2 ) )
    
    R = np.corrcoef(true_test,pred_test)
    CI = concordance_index(true_test, pred_test)
    RMSE = np.sqrt(np.mean((pred_test - true_test)**2))
    MAE = np.mean(np.abs(pred_test - true_test))

    print("Pearson: ", R[0,1] )
    print("MAE: ", MAE )
    print("RMSE: ", RMSE )
    print("CI: ", CI)
    f.write("epoch: {}, Pearson is: {}, MAE is: {}, RMSE is: {}, CI is {}.\n".format(epoch, R[0,1], MAE, RMSE, CI))
    f.flush()


test(network,164)


f.close()


