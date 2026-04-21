import os
import paddle
device = 'gpu:5' if paddle.fluid.is_compiled_with_cuda() else 'cpu'
paddle.set_device(device)

import subprocess
from model import SqueezeNet, ResSqueezeNet
from dataset import KdeepDataset,get_train_val_data

import paddle.nn.functional as F
import numpy as np

# data_dir = '/workspace/docking/docking_pipeline/cnn_model/refined_set_2016_rdkit.h5'

# X_train,X_test,y_train,y_test = get_train_val_data(data_dir,val_frac=0.1,random_seed=42)
# train_data = KdeepDataset(X_train,y_train)
# val_data = KdeepDataset(X_test,y_test)

data_dir = './data.h5'
train_x, train_y = get_train_val_data(h5_file=data_dir,mode='train') 
val_x, val_y = get_train_val_data(h5_file=data_dir,mode='valid') 

train_data = KdeepDataset(train_x,train_y)
val_data = KdeepDataset(val_x,val_y)

network = ResSqueezeNet(16)
model = paddle.Model(network)
model.summary((-1,16,24,24,24))
model.prepare()

model_name = 'kdeep_res'
#para_state_dict = paddle.load("./pdparams/onion_res_490.pdparams")
#network.set_state_dict(para_state_dict)
def onion_loss(y_true, y_pred, alpha=0.7):
    """
    y_true, y_pred both shape (n,1)
    onion loss: alpha* pearson + (1-alpha)* RMSE
    """

    fsp = y_pred - paddle.mean(y_pred)
    fst = y_true - paddle.mean(y_true)

    devP = paddle.std(y_pred)
    devT = paddle.std(y_true)

    r = paddle.sqrt(paddle.mean(paddle.square(y_pred - y_true)))

    p = 1.0 - paddle.mean(fsp * fst) / (devP * devT)

    #p = tf.where(tf.is_nan(p), 0.25, p)

    return alpha * p + (1 - alpha) * r

def stop_training(val_loss):
    k = len(val_loss)
    val_loss = np.array(val_loss)
    if k < 200:
        return False
    else:
        if np.mean(val_loss[k-10:k]) > np.mean(val_loss[k-20:k-10]):
            return np.argmin(val_loss)
        else:
            return False

def train(network):
    network.train()
    epochs = 250
    previous_epochs = 0
    learning_rate = 1e-4
    batch_size = 4
    
    #scheduler = paddle.optimizer.lr.InverseTimeDecay(learning_rate=0.005, gamma=1e-6, verbose=True)
    #optim = paddle.optimizer.Momentum(learning_rate=scheduler, momentum=0.9, parameters=model.parameters())
    
    optim = paddle.optimizer.Adam(learning_rate=learning_rate, beta1=0.99, beta2=0.999, parameters=model.parameters())

    data_size = len(train_data)
    
    bs = paddle.io.BatchSampler(dataset=train_data,
                      shuffle=True,
                      batch_size=batch_size,
                      drop_last=False)

    f = open('logfile.txt', 'w+')
    train_history = np.zeros([epochs,2])
    val_losses = []

    for epoch in range(epochs):
        idx = epoch
        epoch = epoch + previous_epochs
        
        network.train()
        for b_id, batch_indices in enumerate(bs):
            
            #x_data,y_data = my_data.get_rotated_batch_data(batch_indices) get_augmented_data
            x_data,y_data = train_data.get_augmented_data(batch_indices)
            y_data = paddle.unsqueeze(y_data, 1)
            predicts = network(x_data)
            
            loss = F.mse_loss(predicts,y_data)
            #loss = onion_loss(predicts,y_data)
            acc = paddle.mean(paddle.abs(predicts-y_data))

            loss.backward()
            optim.step()
            optim.clear_grad()
            if b_id%100 == 0:
                print("epoch: {}, batch_id: {}, mse is: {}, mae is: {}".format(epoch, b_id, loss.numpy(), acc.numpy()))

        
        pred_val = np.zeros(len(val_data))
        true_val = np.zeros(len(val_data))
        with paddle.no_grad():
            network.eval()
            for i in range(len(val_data)):
                x_data,y_data = val_data.get_augmented_data([i]) #get_rotated_batch_data, get_augmented_data
                y_data = paddle.unsqueeze(y_data, 1)
                pred_val[i] = np.mean(network(x_data).numpy())
                true_val[i] = y_data.numpy()[0]

        val_loss = np.mean((pred_val-true_val)**2)

        state_dict = network.state_dict()
        train_history[idx,0] = loss.numpy()[0]
        train_history[idx,1] = val_loss
        val_losses.append(val_loss)

        paddle.save( state_dict, "./pdparams/{}_{}.pdparams".format(model_name, epoch))
        f.write("epoch: {}, loss is: {}, validation mse is: {}\n".format(epoch, loss.numpy(),val_loss))

        if not stop_training(val_losses):
            pass
        else: # stop   
            e = stop_training(val_losses)
            f.write("stop training at epoch: {}, the best model is at epoch: {}".format(epoch, e))
            break
    
    f.close()
    with open('./train_history_{}.npy'.format(model_name), 'wb') as f:
        np.save(f, train_history)
        # np.load(f)
        #para_state_dict = paddle.load("paddle_dy.pdparams")
        #network.set_state_dict(para_state_dict)
    subprocess.run("cp ./pdparams/{}_{}.pdparams ./pdparams_saved/".format(model_name, e), shell=True)

train(network)
