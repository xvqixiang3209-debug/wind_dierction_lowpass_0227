#=====================================================物理标准化====================================================
#  物理缩放，保留原特征/10，保证数值在-2,2]之间
from tqdm import tqdm 
import os
import glob
import numpy as np


def standardize(input_dir, output_dir, v_max):

    npy_files = glob.glob(os.path.join(input_dir, "*.npy"))
    success_count = 0
    fail_count = 0

    data_min=[]
    data_max=[]
    data_min_phys=[]
    data_max_phys=[]

    # 4. 遍历处理
    for file_path in tqdm(npy_files, desc="标准化进度"):
        filename = os.path.basename(file_path)
        
        # 解析 Key (例如 v1_Rencai... -> v1)
        key = filename.split('_')[0]
        
            
        # 获取参考速度
        v_ref = v_max[key]

        # 加载原始数据 (m/s)
        data_phys = np.load(file_path)
        data_min_phys.append(np.min(data_phys))
        data_max_phys.append(np.max(data_phys))
        
        # ⚡️ 核心操作：分别处理速度和湍流
        data_norm = np.zeros_like(data_phys, dtype=np.float32)
        
        # 前三个通道是速度 (u, v, w)：除以 v_ref
        data_norm[0:3] = data_phys[0:3] / v_ref

        # # 第四个通道是湍流：除以 v_ref^2
        if data_phys.shape[0]==4:
            data_norm[3] = data_phys[3] / (v_ref * v_ref)

        data_min.append(np.min(data_norm))
        data_max.append(np.max(data_norm))

        # 保存文件
        filename = filename.replace(".npy", "_wind_3D.npy")
        save_path = os.path.join(output_dir, filename)
        np.save(save_path, data_norm)
        
        success_count += 1
        
    print("物理最大值", np.max(data_max_phys))
    print("物理最小值", np.min(data_min_phys))
    print("标准化后最大值", np.max(data_max))
    print("标准化后最小值", np.min(data_min))
    print(f"成功处理: {success_count} 个文件")




import json
import os
import sys
# 读取路径 (确保路径和保存时一致)
load_path = os.path.join('/data02/AIUnet/dataset_fixedmask/mean_velocities.json')
with open(load_path, 'r') as f:
    # 这一步就把 json 完美还原成了 Python 字典
    v_mean = json.load(f)

print(v_mean)
modules = ['standardize']
for mod in modules:
    if mod in sys.modules:
        del sys.modules[mod]


# 1. 路径设置
cfd_input_stand = os.path.join('/data02/AIUnet/dataset_fixedmask/Norm_ave_rot')
cfd_output_stand = os.path.join('/data02/AIUnet/dataset_fixedmask/Norm_ave_rot_stand')

# 创建输出目录
os.makedirs(cfd_output_stand, exist_ok=True)

standardize(cfd_input_stand , cfd_output_stand, v_mean)