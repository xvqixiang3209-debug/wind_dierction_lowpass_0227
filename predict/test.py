import numpy as np

data1=np.load("/data02/AIUnet/dataset3D_CNN_fixedmask_notiming/cnn_diff/v1_0angle_CNN_diff.npy")
print(data1.shape)

data2=np.load("/data02/AIUnet/dataset3D_CNN_fixedmask_notiming/cnn_pred/v1_0angle_CNN_pred.npy")
print(data2.shape)