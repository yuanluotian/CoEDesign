import warnings
warnings.filterwarnings("ignore")

import os
import sys
import h5py
from tqdm import tqdm

import paddle
paddle.set_device('cpu') # cpu for predicting

from glob import glob
from .model import SqueezeNet, ResSqueezeNet
from .dataset import KdeepDataset_predict
import paddle.nn.functional as F
import numpy as np


def run(network,data):
    # f = open('../log_predict.txt', 'a')
    # f.write('model name: {}\n'.format('kdeep_res'))
    pred_test = np.zeros(len(data))
    
    # import pdb;pdb.set_trace()
    with paddle.no_grad():
        network.eval()
        for i in tqdm(range(len(data))):
            x_data= data.get_augmented_data([i])
            pred_test[i] = np.mean(network(x_data).numpy())

    # f.write("the predict score is {}.\n".format(pred_test))
    # f.flush()
    # f.close()

    return pred_test

def predict(input_feature,weights_filepath):

    network = ResSqueezeNet(16)

    model = paddle.Model(network)
    model.prepare()

    print('Use the Kdeep cnn_model')
    print(f'loading the model params from {weights_filepath} .....')

    para_state_dict = paddle.load(weights_filepath)
    network.set_state_dict(para_state_dict)
    
    data = KdeepDataset_predict(input_feature)

    pred = run(network,data=data)
    return pred

    