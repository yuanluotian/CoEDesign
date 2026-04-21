import os
import sys
import h5py
import paddle
import numpy as np

from itertools import permutations
from sklearn.model_selection import train_test_split

pa_dtype = paddle.get_default_dtype()


def concordance_index(y, f):
    """Compute the concordance index (CI).
    Args:
        y (ndarray): 1-dim ndarray representing the Kd from the ground truth.
        f (ndarray): 1-dim ndarray representing the predicted Kd from the model.
    Returns:
        ci (float): the concordance index.
    """
    ind = np.argsort(y)
    y = y[ind]
    f = f[ind]
    i = len(y)-1
    j = i-1
    z = 0.0 + 1e-6
    S = 0.0 + 1e-6
    while i > 0:
        while j >= 0:
            if y[i] > y[j]:
                z = z+1
                u = f[i] - f[j]
                if u > 0:
                    S = S + 1
                elif u == 0:
                    S = S + 0.5
            j = j - 1
        i = i - 1
        j = i-1
    ci = S/z
    return ci


def _rotate_sample_one(sample):
    """rotate an 3D image
    Args:
    sample: 3D image, (c,n,n,n)

    Returns:
    The rotated samples, (c,n,n,n)
    """
    #one of the 24 possible rotations
    output = np.zeros(sample.shape) 
    axes = [1, 2, 3]
    rotation_plane = [[1,2],[1,3],[2,1],[2,3],[3,1],[3,2]]
    rotated_sample = sample

    p = np.random.randint(6)
    plane = rotation_plane[p]
    counter = np.random.randint(4) #for angle in [0, 90, 180, 270]

    if counter == 0:
        output = rotated_sample
    else:
        for _ in range(counter):
            rotated_sample = np.rot90(rotated_sample, axes=plane) 
        output = rotated_sample

    return output

def _rotate_sample(sample):
    """rotate a 3D image
    Args:
    sample: 3D image, (c,n,n,n)

    Returns:
    24 rotated samples, (24,c,n,n,n)
    """
    counter = 0
    axes = [1, 2, 3]
    output = np.zeros((24,)+sample.shape) #24 possible rotation
    rotation_plane = permutations(axes, 2)
    rotated_sample = sample
    
    for plane in rotation_plane:
        #for angle in [0, 90, 180, 270]:
        output[counter] = rotated_sample
        counter = counter + 1
        for _ in range(3):
            rotated_sample = np.rot90(rotated_sample, axes=plane) #interpolation.rotate(input=sample, angle=angle, axes=plane, reshape=False)
            output[counter] = rotated_sample
            counter = counter + 1

    return output


class KdeepDataset_old(paddle.io.Dataset):
    """
    步骤一：继承paddle.io.Dataset类
    """

    def __init__(self, data_dir, mode='train'):
        """
        步骤二：实现构造函数，定义数据集大小
        """
        super(KdeepDataset_old, self).__init__()
        self.mode = mode.lower()

        assert self.mode in ['train', 'test', 'valid'], \
            "mode should be 'train' or 'test' or 'valid', but got {}".format(self.mode)

        h5f = h5py.File(data_dir, 'r')
        self.data = h5f['{}_x'.format(self.mode)][:]
        self.data = np.moveaxis(self.data, -1, 1)  # change to channel_first
        self.label = h5f['{}_y'.format(self.mode)][:]
        h5f.close()
        self.num_samples = self.data.shape[0]

    def __getitem__(self, index):
        """
        步骤三：实现__getitem__方法，定义指定index时如何获取数据，并返回单条数据（训练数据，对应的标签）
        """
        data = paddle.to_tensor(self.data[index])
        label = paddle.to_tensor(self.label[index])

        return data, label

    def __len__(self):
        """
        步骤四：实现__len__方法，返回数据集总数目
        """
        return self.num_samples

    def get_augmented_data(self, ids):
        """Augment data by rotation
        返回Tensor
        """
        sample_x = self.data[ids,]
        sample_y = self.label[ids,]
        aug_count = 24  # 24 possible rotation

        aug_data_x = np.zeros((sample_x.shape[0] * aug_count,) + sample_x.shape[1:])
        aug_data_y = np.zeros((sample_y.shape[0] * aug_count))

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample(sample_x[i])
            aug_y = np.repeat(sample_y[i], aug_x.shape[0])

            aug_data_x[i * aug_count:i * aug_count + aug_count] = aug_x
            aug_data_y[i * aug_count:i * aug_count + aug_count] = aug_y

        return paddle.to_tensor(aug_data_x, dtype=pa_dtype), paddle.to_tensor(aug_data_y, dtype=pa_dtype)

    def get_batch_data(self, ids):
        """Get batch data
        返回Tensor
        """
        batch_data_x = self.data[ids,]  # (batch,)
        batch_data_y = self.label[ids,]

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype), paddle.to_tensor(batch_data_y, dtype=pa_dtype)

    def get_rotated_batch_data(self, ids):
        """Get batch data by random rotation
        返回Tensor
        """
        sample_x = self.data[ids,]  # (batch,)
        sample_y = self.label[ids,]

        batch_data_x = np.zeros(sample_x.shape)
        batch_data_y = sample_y

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample_one(sample_x[i])
            batch_data_x[i] = aug_x

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype), paddle.to_tensor(batch_data_y, dtype=pa_dtype)


def get_train_val_data(h5_file, val_frac=0.1, random_seed=42,mode=None):
    if mode is None:
        print('default h5.files only contain data、label key...')
        print(f'Use the random split with seed-42. (trn : val = {1-val_frac}:{val_frac})')
        h5f = h5py.File(h5_file, 'r')
        data = h5f['data'][:]
        data = np.moveaxis(data, -1, 1)  # change to channel_first
        label = h5f['label'][:]
        h5f.close()

        X_train, X_test, y_train, y_test = train_test_split(data, label, test_size=val_frac, random_state=random_seed)

        return X_train, X_test, y_train, y_test
    else:
        print(f'h5.files contain {mode}_x and {mode}_y key, reading...')
        h5f = h5py.File(h5_file,'r')
        data = h5f[f'{mode}_x'][:]
        data = np.moveaxis(data, -1, 1)  # change to channel_first
        label = h5f[f'{mode}_y'][:]
        h5f.close()

        return data, label

class KdeepDataset(paddle.io.Dataset):
    def __init__(self, data, label):
        super(KdeepDataset, self).__init__()

        self.data = data
        self.label = label
        self.num_samples = self.data.shape[0]

    def __getitem__(self, index):
        data = paddle.to_tensor(self.data[index])
        label = paddle.to_tensor(self.label[index])

        return data, label

    def __len__(self):
        return self.num_samples

    def get_augmented_data(self, ids):
        sample_x = self.data[ids,]
        sample_y = self.label[ids,]
        aug_count = 24  # 24 possible rotation

        aug_data_x = np.zeros((sample_x.shape[0] * aug_count,) + sample_x.shape[1:])
        aug_data_y = np.zeros((sample_y.shape[0] * aug_count))

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample(sample_x[i])
            aug_y = np.repeat(sample_y[i], aug_x.shape[0])

            aug_data_x[i * aug_count:i * aug_count + aug_count] = aug_x
            aug_data_y[i * aug_count:i * aug_count + aug_count] = aug_y

        return paddle.to_tensor(aug_data_x, dtype=pa_dtype), paddle.to_tensor(aug_data_y, dtype=pa_dtype)

    def get_batch_data(self, ids):
        """Get batch data
        返回Tensor
        """
        batch_data_x = self.data[ids,]  # (batch,)
        batch_data_y = self.label[ids,]

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype), paddle.to_tensor(batch_data_y, dtype=pa_dtype)

    def get_rotated_batch_data(self, ids):
        """Get batch data by random rotation
        返回Tensor
        """
        sample_x = self.data[ids,]  # (batch,)
        sample_y = self.label[ids,]

        batch_data_x = np.zeros(sample_x.shape)
        batch_data_y = sample_y

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample_one(sample_x[i])
            batch_data_x[i] = aug_x

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype), paddle.to_tensor(batch_data_y, dtype=pa_dtype)




class KdeepDataset_predict(paddle.io.Dataset):
    def __init__(self, data):
        super(KdeepDataset_predict, self).__init__()

        if len(data.shape) == 4: # if only has one example 
            data = data[np.newaxis,:,:,:,:]
        data = np.moveaxis(data, -1, 1)
        self.data = data
        self.num_samples = self.data.shape[0]

    def __getitem__(self, index):
        data = paddle.to_tensor(self.data[index])
        return data

    def __len__(self):
        return self.num_samples

    def get_augmented_data(self, ids):
        sample_x = self.data[ids,]
        aug_count = 24  # 24 possible rotation

        aug_data_x = np.zeros((sample_x.shape[0] * aug_count,) + sample_x.shape[1:])

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample(sample_x[i])

            aug_data_x[i * aug_count:i * aug_count + aug_count] = aug_x

        return paddle.to_tensor(aug_data_x, dtype=pa_dtype)

    def get_batch_data(self, ids):
        """Get batch data
        返回Tensor
        """
        batch_data_x = self.data[ids,]  # (batch,)

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype)

    def get_rotated_batch_data(self, ids):
        """Get batch data by random rotation
        返回Tensor
        """
        sample_x = self.data[ids,]  # (batch,)

        batch_data_x = np.zeros(sample_x.shape)

        for i in range(sample_x.shape[0]):
            aug_x = _rotate_sample_one(sample_x[i])
            batch_data_x[i] = aug_x

        return paddle.to_tensor(batch_data_x, dtype=pa_dtype)




