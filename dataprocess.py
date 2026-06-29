import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import json
from pathlib import Path
import re
import math
def load_dataset_statistics(stats_path):
        """
        加载数据集统计信息

        Args:
            stats_path (str): 统计信息文件路径

        Returns:
            dict: 统计信息字典
        """
        with open(stats_path, 'r', encoding='utf-8') as f:
            return json.load(f)

def data_denormalization(normalized_data):
    """
    反归一化数据
    
    Args:
        normalized_data (torch.Tensor): 归一化的数据
        min_values (dict): 最小值字典，包含'u'、'v'、'w'键
        max_values (dict): 最大值字典，包含'u'、'v'、'w'键normalize
        height_indices (list): 实际使用的高度层索引，如[5,6,7,8]
    
    Returns:
        torch.Tensor: 反归一化后的数据
    """
    assert isinstance(normalized_data, torch.Tensor), "Input must be a torch.Tensor"
    
    denormalized_data = normalized_data.clone()
    # num_layers = normalized_data.shape[-3]
    
    # for layer_idx in range(num_layers):
    #     stats_idx = height_indices[layer_idx] if height_indices else layer_idx
        
    #     # Process 'u', 'v' and 'w' components
    #     for channel, component in enumerate(['u', 'v','w']):
    #             min_val = float(min_values[component])
    #             max_val = float(max_values[component]) 
                
    #             # 反归一化: old = new * (max - min) + min
    #             denormalized_data[..., channel, layer_idx, :, :] = denormalized_data[..., channel, layer_idx, :, :] 
    
    return denormalized_data




class WindDataset(Dataset):
    def __init__(self, data_dir, split='train', data_args=None, verbose=False):
        """
        从已处理的组合数据集中加载数据
        
        Args:
            data_dir (str): 组合数据集的目录路径
            split (str): 数据集划分 - 'train', 'val', 'test'
            data_args (dict): 数据配置参数
            verbose (bool): 是否输出详细信息
        """
        super().__init__()
        self.data_args = data_args
        self.split = split
        self.verbose = verbose
        self.samples = []
        self.inflow_profiles = {}   #条件编码字典
        self.angle_files={}  # 角度编码字典，AI并不能理解45度是什么，你必须把45度转化成AI可以理解的场，然后这个场作为条件编码
        
        # 获取基础路径和配置
        base_path = data_args['base_path']
        self.height = data_args.get('height', [])
        
        # 扫描数据目录
        input_dir = os.path.join(base_path, 'input_cnn')  # 入流+掩码数据目录 (.pt文件)
        cfd_dir = os.path.join(base_path, 'Norm_cfd')  # CFD输出数据目录 (.npy文件)
        
        # 获取所有.pt文件
        pt_files = [f for f in os.listdir(input_dir) if f.endswith('.pt')]
        
        # 加载统计信息
        stats_path = data_args.get('stats_path')
        if stats_path and os.path.exists(stats_path):
            self.statistics = load_dataset_statistics(stats_path)
        else:
            self.statistics = None
            if verbose:
                print(f"警告: 未找到统计信息文件 {stats_path}")

        # 扫描并建立样本列表
        for pt_file in pt_files:
            # 从文件名提取条件标识和角度 (如从 "v1_45angle_inflow.pt" 提取 "v1" 和 "45angle")
            pattern = r'(v\d+)_(\d+angle)_inflow\.pt'
            match = re.match(pattern, pt_file)
            if match:
                condition = match.group(1)  # v1, v2等
                angle = match.group(2)      # 0angle, 45angle等
                
                # 构建文件路径
                input_path = os.path.join(input_dir, pt_file)  # .pt文件路径

                if condition not in self.inflow_profiles:
                    temp_data = torch.load(input_path)
                    combined_input = temp_data['combined_input']
                    combined_input=combined_input[:4]

                    v_component = combined_input[1].float()  # [Z,H,W]

                    target_indices = self.data_args.get('height', [])
                    if target_indices:
                        v_component = v_component[target_indices]  # [Z_sel,H,W]

                    # 每个高度层压缩成一个标量：对 H,W 做平均 -> [Z_sel]
                    v_profile = v_component.mean(dim=(-2, -1))  # [Z_sel]

                    # 你后续如果希望拼成 [2,Z,1,1]，这里存成 [Z_sel,1,1] 更方便
                    self.inflow_profiles[condition] = v_profile.view(-1, 1, 1)  # [Z_sel,1,1]

                
                    
                if angle not in self.angle_files:
                    # angle like "135angle" -> 135
                    angle_deg_val = float(re.match(r"(\d+)angle", angle).group(1))

                    print(f"正在处理角度条件:", angle_deg_val)

                    temp_data = torch.load(input_path)
                    combined_input = temp_data['combined_input']
                    combined_input=combined_input[:4]

                    # 用 v_component 的形状来生成角度场（[Z,H,W]）
                    v_component = combined_input[1]  # [Z,H,W]

                    target_indices = self.data_args.get('height', [])
                    if target_indices:
                        v_component = v_component[target_indices]

                    Z_sel = v_component.shape[0]

                    # 角度剖面：[Z_sel, 1, 1]（每层一个角度值，数值相同）
                    angle_profile = torch.full((Z_sel, 1, 1), angle_deg_val, dtype=torch.float32)

                    self.angle_files[angle] = angle_profile

                # CFD输出文件路径: v*_Rencai_park_*angle_wind_3D.npy
                cfd_filename = f"{condition}_Rencai_park_{angle}_tem_wind_3D.npy"
                cfd_path = os.path.join(cfd_dir, cfd_filename)
                
                # 添加到样本列表
                self.samples.append({
                    'input_path': input_path,    # .pt文件路径 (入流+掩码)
                    'cfd_path': cfd_path,        # CFD输出.npy文件路径
                    'condition': condition,      # 条件标识 (v1, v2等)
                    'angle': angle,              # 角度标识
                    'filename': pt_file          # 原始文件名
                })
            else:
                if verbose:
                    print(f"警告: 文件名格式不匹配: {pt_file}")
        
        # 根据划分筛选样本
        self.samples = self._filter_samples_by_split(self.samples)
        
        if verbose:
            print(f"加载 {split} 数据集: {len(self.samples)} 个样本")
    

    def encode_wind_condition(self, condition, angle):
        """
        将风条件字符串编码为数值向量
        
        Args:
            condition_str (str): 条件标识，如 'v1', 'v2'
            angle_str (str): 角度标识，如 '0angle', '45angle'
        
        Returns:
            torch.Tensor: 编码后的风条件向量 [4]
                - [0]: 风速 (从 v1, v2 等提取)
                - [1]: sin(角度)
                - [2]: cos(角度)
                - [3]: 归一化风速 (与 [0] 相同)
        """
        # 解析风速 (从 'v1' 中提取 1)

        profile_vec = self.inflow_profiles[condition] # [H_layers, H, W]

        # print("================================profile_vec",profile_vec)

        angle_vec=self.angle_files[angle] # # [H_layers, H, W]
        
        #  unsqueeze(0) 在第 0 维插入一个大小为 1 的维度
        wind_vec = torch.cat([
        profile_vec.unsqueeze(0),  # [1, H_layers, H, W]
        angle_vec.unsqueeze(0)     # [1, H_layers, H, W]
                ], dim=0)  # [2, H_layers, H, W]
        
        return wind_vec
    
    def _filter_samples_by_split(self, all_samples):
        """根据划分条件筛选样本"""
        val_conditions = self.data_args.get('val_conditions', [])
        test_conditions = self.data_args.get('test_conditions', [])
        
        if self.split == 'train':
            # ✅ 训练集 = 排除验证集和测试集之后的所有样本
            excluded_conditions = set(val_conditions + test_conditions)
            filtered_samples = [
                sample for sample in all_samples 
                if sample['condition'] not in excluded_conditions
            ]
        elif self.split == 'val':
            filtered_samples = [
                sample for sample in all_samples 
                if sample['condition'] in val_conditions
            ]
        elif self.split == 'test':
            filtered_samples = [
                sample for sample in all_samples 
                if sample['condition'] in test_conditions
            ]
        else:
            raise ValueError(f"无效的数据集划分: {self.split}")
        
        return filtered_samples
    
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """获取数据样本"""
        sample_info = self.samples[idx]
    
        # 加载输入数据 (.pt文件)
        # input_data = torch.load(sample_info['input_path'])
        # 修改后的代码：
        try:
            input_data = torch.load(sample_info['input_path'])
        except RuntimeError as e:
            print(f"\n{'!'*50}")
            print(f"发现损坏的文件: {sample_info['input_path']}")
            print(f"错误信息: {e}")
            print(f"{'!'*50}\n")
            # 你可以选择在这里 raise e 让程序停止，或者返回 None (需要 collate_fn 支持)
            # 建议直接报错停止，方便你去处理文件
            raise e
        except Exception as e:
            print(f"加载文件时发生其他错误: {sample_info['input_path']}")
            raise e

        combined_input = input_data['combined_input']  # [4, Z, X, Y]
        
        # 🎯 使用配置的高度索引
        height_indices = self.data_args.get('height', [])
        if height_indices:
            combined_input = combined_input[:, height_indices, :, :]

        # 分离入流场和建筑掩码
        inflow_field = combined_input[0:3]  # [3, H_layers, H, W] - U, V, W
        building_mask = combined_input[3:4]  # [1, H_layers, H, W]

        # 加载CFD输出数据作为target (.npy文件)
        cfd_data_np = np.load(sample_info['cfd_path'])  # Shape: [3, X, Y, Z] - U,V,W分量
        cfd_data = torch.from_numpy(cfd_data_np).float()
        cfd_data=cfd_data[:3]  # 只取U,V,W分量，忽略其他可能的通道
        cfd_data = cfd_data.permute(0, 3, 1, 2)  # [3, Z, X, Y] - U,V,W分量

        #==================================
        
        # 🎯 使用相同的高度索引
        if height_indices:
            cfd_data = cfd_data[:, height_indices, :, :]
        target_data = cfd_data  # [3, len(height), X, Y]

        #===============================================================================

        # 🎯 编码风条件
        wind_params = self.encode_wind_condition(sample_info['condition'], sample_info['angle'])

        
        return {
            'inflow': inflow_field,              # [3, len(height), X, Y] - 入流U,V,W
            'target': target_data,               # [3, len(height), X, Y] - CFD输出的U,V,W
            'building_mask': building_mask,      # [1, len(height), X, Y] - 建筑掩码
            'wind_params': wind_params,          # 🎯 [4] - 编码后的风条件参数
            'wind_condition': sample_info['condition'],  # 'v1', 'v2' 等
            'angle': sample_info['angle'],       # '0angle', '45angle' 等
            'height': height_indices,            # 实际使用的高度索引
            'filepath': sample_info['input_path'],

        }
    def get_statistics(self):
        """
        获取数据集的统计信息

        Returns:
            dict: 统计信息字典，如果未加载则返回None
        """
        return self.statistics