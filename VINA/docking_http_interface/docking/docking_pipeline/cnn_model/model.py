import paddle
import paddle.nn as nn
import paddle.nn.functional as F

nn.initializer.set_global_initializer(nn.initializer.XavierUniform())
# data_formart = "NCDHW" paddle
class FireUnit(nn.Layer):
    """
    Fire module for squeezenet
    """
    def __init__(self,
                 in_channels,
                 squeeze,
                 expand,
                 padding='same',
                 data_format="NCDHW"):
        super(FireUnit, self).__init__()
        
        self.conv_squeeze = nn.Conv3D(in_channels, squeeze, 
                                      kernel_size=1, padding=padding, 
                                      data_format = data_format)
        self.conv_expand1 = nn.Conv3D(squeeze, expand, 
                                      kernel_size=1, padding=padding, 
                                      data_format = data_format)
        self.conv_expand2 = nn.Conv3D(squeeze, expand, 
                                      kernel_size=3, padding=padding, 
                                      data_format = data_format)

    def forward(self, inputs):
        squeezed = self.conv_squeeze(inputs)
        expand1 = self.conv_expand1(squeezed)
        expand2 = self.conv_expand2(squeezed)
        out = paddle.concat([expand1,expand2],axis=1)
        return out

class SqueezeNet(nn.Layer):
    """
    Squeeze Net
    """
    def __init__(self,
                 in_channels,
                 padding='same',
                 data_format='NCDHW'):
        super(SqueezeNet,self).__init__()

        number_of_channels = [96,128,128,256]
        self.conv_1 = nn.Conv3D(in_channels, number_of_channels[0],
                                kernel_size=3, stride=2, padding=padding, 
                                data_format = data_format)


        self.fire1 = []
        for i in range(3):
            squeeze = number_of_channels[i+1]//8
            expand = number_of_channels[i+1]//2
            in_channels = number_of_channels[i]
            block = self.add_sublayer('FireUnit1_{}'.format(i+1),
                                      FireUnit(in_channels, squeeze, expand))
            self.fire1.append(block)

        self.pool1 = nn.MaxPool3D(kernel_size=3, stride=2, padding='valid', data_format=data_format)

        number_of_channels = [256,256,384,384,512]
        self.fire2 = []
        for i in range(4):
            squeeze = number_of_channels[i+1]//8
            expand = number_of_channels[i+1]//2
            in_channels = number_of_channels[i]
            block = self.add_sublayer('FireUnit2_{}'.format(i+1),
                                      FireUnit(in_channels, squeeze, expand))
            self.fire2.append(block)
        self.pool2 = nn.AvgPool3D(kernel_size=3, stride=2, padding='valid', data_format=data_format)

        self.flatten = nn.Flatten()

        self.linear = paddle.nn.Linear(in_features=4096, out_features=1)

    def forward(self, x):
        x = self.conv_1(x)
        x = F.relu(x)

        for fire_unit in self.fire1:
            x = fire_unit(x)
            x = F.relu(x)

        x = self.pool1(x)

        for fire_unit in self.fire2:
            x = fire_unit(x)
            x = F.relu(x)

        x = self.pool2(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x


class ResSqueezeNet(nn.Layer):
    """
    Squeeze Net with Residues
    """
    def __init__(self,
                 in_channels,
                 padding='same',
                 data_format='NCDHW'):
        super(ResSqueezeNet,self).__init__()

        number_of_channels = [96,128,128,256]
        self.conv_1 = nn.Conv3D(in_channels, number_of_channels[0],
                                kernel_size=3, stride=2, padding=padding, 
                                data_format = data_format)


        self.fire1 = []
        for i in range(3):
            squeeze = number_of_channels[i+1]//8
            expand = number_of_channels[i+1]//2
            in_channels = number_of_channels[i]
            block = self.add_sublayer('FireUnit1_{}'.format(i+1),
                                      FireUnit(in_channels, squeeze, expand))
            self.fire1.append(block)

        self.pool1 = nn.MaxPool3D(kernel_size=3, stride=2, padding='valid', data_format=data_format)

        number_of_channels = [256,256,384,384,512]
        self.fire2 = []
        for i in range(4):
            squeeze = number_of_channels[i+1]//8
            expand = number_of_channels[i+1]//2
            in_channels = number_of_channels[i]
            block = self.add_sublayer('FireUnit2_{}'.format(i+1),
                                      FireUnit(in_channels, squeeze, expand))
            self.fire2.append(block)
        self.pool2 = nn.AvgPool3D(kernel_size=3, stride=2, padding='valid', data_format=data_format)

        self.flatten = nn.Flatten()

        self.linear = paddle.nn.Linear(in_features=4096, out_features=1)

    def forward(self, x):
        x = self.conv_1(x)
        x = F.relu(x)
        count_i = 0
        for fire_unit in self.fire1:
            count_i += 1
            if count_i == 2: #res only in the second fire layer
                fire_x = fire_unit(x)
                x = F.relu(fire_x + x)
            else:
                x = fire_unit(x)
                x = F.relu(x)

        x = self.pool1(x)

        count_i = 0
        for fire_unit in self.fire2:
            count_i += 1
            if count_i == 1 or count_i == 3: #res only in the fire layer 1,3
                fire_x = fire_unit(x)
                x = F.relu(fire_x + x)
            else:
                x = fire_unit(x)
                x = F.relu(x)

        x = self.pool2(x)
        x = self.flatten(x)
        x = self.linear(x)
        return x



