import torch
import numpy as np
import os
import yaml
import sys
import json
import importlib
from tqdm import tqdm

# 输出保存路径
save_root = "/data02/Unet/dataset"
os.makedirs(save_root, exist_ok=True)
os.makedirs(os.path.join(save_root, 'cnn_pred'), exist_ok=True) # �� 新增
os.makedirs(os.path.join(save_root, 'cnn_diff'), exist_ok=True) # �� 新增

def generate_all_splits_predictions():
    # ==========================================
    # 1. 环境与路径设置
    # ==========================================
    project_root = "/data02/Unet/wind_dierction_lowpass_0227"
    sys.path.append(project_root)
    
    # 重新加载模块
    modules_to_reload = ['models.unet.cnn_highAware_windf', 'models.model_highAware', 'dataprocess_windf']
    for module_name in modules_to_reload:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
            
    from models import model_highAware
    from dataprocess_windf import WindDataset

    def get_device():
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Mean Velocity 路径
    mean_json_path = '/data02/Unet/dataset/mean_velocities.json'
    with open(mean_json_path, 'r') as f:
        mean_dict = json.load(f)

    # ==========================================
    # 2. 模型与配置加载
    # ==========================================
    config_path = os.path.join(project_root, 'config', 'unet.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    model_args = config['model_args']
    data_args = config['data_args']

    checkpoint_path = os.path.join( "/data02/Unet/Tem_logs/unet/AI-CFD/0529-cnn-431-8dir-uvmap/checkpoints/epoch=281-val_loss=0.0654.ckpt")
    device = get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 创建模型
    trained_model = model_highAware.WindModel(
        model_args=model_args,
        data_args=data_args
    )

    # 清理并加载权重
    state_dict = checkpoint['state_dict']
    def clean_state_dict(state_dict):
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                cleaned[k[10:]] = v
            else:
                cleaned[k] = v
        return cleaned

    cleaned_state_dict = clean_state_dict(state_dict)
    trained_model.load_state_dict(cleaned_state_dict, strict=False)
    
    trained_model.setup(stage='test')
    trained_model.to(device)
    trained_model.eval()

    # ==========================================
    # 3. 定义处理函数 (避免代码重复)
    # ==========================================
    def process_split(split_name, dataset_obj):
        print(f"\n{'='*40}")
        print(f"�� 开始处理数据集: {split_name.upper()} (样本数: {len(dataset_obj)})")
        print(f"{'='*40}")

        # 建立索引映射
        sample_map = {} 
        for idx in tqdm(range(len(dataset_obj)), desc=f"Indexing {split_name}"):
            sample = dataset_obj[idx]
            w_cond = sample['wind_condition']
            angle = str(sample['angle'])
            
            if w_cond not in sample_map:
                sample_map[w_cond] = {}
            sample_map[w_cond][angle] = idx

        count = 0
        # 遍历 v1 - v243
        for v_idx in tqdm(range(1, 244), desc=f"Processing {split_name} Targets"):
            target_sample = f"v{v_idx}"
            
            if target_sample not in sample_map:
                continue
                
            if target_sample not in mean_dict:
                continue
            mean_val = mean_dict[target_sample]

            for angle_name, sample_idx in sample_map[target_sample].items():
                batch = dataset_obj[sample_idx]
                
                inputs = batch['inflow'].unsqueeze(0).contiguous().to(device)
                mask = batch['building_mask'].unsqueeze(0).contiguous().to(device)
                ground_truth = batch['target'].unsqueeze(0).contiguous().to(device)
                wind_params = batch['wind_params'].unsqueeze(0).contiguous().to(device)

                with torch.no_grad():
                    # 预测
                    predicted_UVW = trained_model(inputs, mask, wind_params)

                    # 还原物理单位 (m/s)
                    pred_phys = predicted_UVW
                    gt_phys = ground_truth
                    
                    # 计算误差 (GT - Pred)
                    diff_phys = gt_phys - pred_phys
                    
                    # 维度调整 [1, 3, 15, 201, 201] -> [3, 201, 201, 15]
                    pred_squeeze = pred_phys.squeeze(0)
                    diff_squeeze = diff_phys.squeeze(0)
                    
                    pred_final = pred_squeeze.permute(0, 2, 3, 1).cpu().numpy()
                    diff_final = diff_squeeze.permute(0, 2, 3, 1).cpu().numpy()
                    
                    # 保存
                    pred_filename = f"{target_sample}_{angle_name}_CNN_pred.npy"
                    diff_filename = f"{target_sample}_{angle_name}_CNN_diff.npy"

                    np.save(os.path.join(save_root, 'cnn_pred', pred_filename), pred_final)
                    np.save(os.path.join(save_root, 'cnn_diff', diff_filename), diff_final)

                    count += 1
        print(f"✅ {split_name} 处理完成，共保存 {count} 个样本。")

    # ==========================================
    # 4. 按顺序加载数据集并处理
    # ==========================================
    dataset_args = data_args.copy()
    dataset_args['verbose'] = False

    # --- Step 1: 必须先加载 TRAIN 集 (为了获取统计数据) ---
    print("\n�� 加载 Training Set (用于模型统计数据)...")
    train_dataset = WindDataset(
        data_dir=data_args['base_path'],
        data_args=dataset_args,
        split='train'
    )
    # 关键修复：将 train_dataset 绑定到模型，解决 AttributeError
    trained_model.train_dataset = train_dataset
    
    # 处理 Train 集
    process_split('train', train_dataset)

    # --- Step 2: 加载并处理 VAL 集 ---
    print("\n�� 加载 Validation Set...")
    val_dataset = WindDataset(
        data_dir=data_args['base_path'],
        data_args=dataset_args,
        split='val'
    )
    process_split('val', val_dataset)

    # --- Step 3: 加载并处理 TEST 集 ---
    print("\n�� 加载 Test Set...")
    test_dataset = WindDataset(
        data_dir=data_args['base_path'],
        data_args=dataset_args,
        split='test'
    )
    process_split('test', test_dataset)

    print(f"\n�� 所有数据集 (Train/Val/Test) 处理完毕！")
    print(f"�� 结果保存在: {save_root}")


def pad_diff_files_with_zeros():
    """
    读取指定文件夹下的 *diff.npy 文件
    在 Z 轴 (高度层) 的 0 层下方填充 4 层 0 值
    将形状从 [..., 15] 变为 [..., 19]
    """
    # 指定目标文件夹路径
    target_dir = os.path.join(save_root, 'cnn_diff')
    
    # 2. 再单独调用创建文件夹的方法
    os.makedirs(target_dir, exist_ok=True)

    if not os.path.exists(target_dir):
        print(f"❌ 错误: 文件夹不存在 -> {target_dir}")
        return

    # 筛选所有 diff.npy 文件
    files = [f for f in os.listdir(target_dir) if f.endswith('diff.npy')]
    
    if not files:
        print("⚠️ 该目录下未找到任何 *diff.npy 文件。")
        return

    count = 0
    # 使用 tqdm 显示进度
    for filename in tqdm(files, desc="Padding Z-layers"):
        file_path = os.path.join(target_dir, filename)
        
        try:
            # 1. 读取数据
            data = np.load(file_path) 
            # 预期形状可能是 (3, 201, 201, 15) 或 (15, ...) 取决于之前的保存方式
            # 但我们需要找到大小为 15 的那个维度作为 Z 轴
            
            z_axis = -1  # 默认假设 Z 在最后 (根据你之前的 permute 代码)
            
            # 自动检测 Z 轴 (防止维度顺序不一致)
            if data.shape[-1] != 15:
                # 寻找哪个维度是 15
                dims_15 = [i for i, s in enumerate(data.shape) if s == 15]
                if len(dims_15) == 1:
                    z_axis = dims_15[0]
                else:
                    # 如果找不到 15 或者有多个 15，打印警告并跳过
                    tqdm.write(f"⚠️ 跳过 {filename}: 无法确定 Z 轴 (shape={data.shape})")
                    continue
            
            # 2. 构造 4 层 0 值数据块
            # 复制原数据的 shape，把 Z 轴改成 4
            pad_shape = list(data.shape)
            pad_shape[z_axis] = 4
            zeros_block = np.zeros(pad_shape, dtype=data.dtype)
            
            # 3. 拼接
            # 在 0 层下方 padding = 在数组开头拼接
            # [Zeros(4), Data(15)] -> Result(19)
            new_data = np.concatenate((zeros_block, data), axis=z_axis)
            
            # 4. 覆盖保存
            np.save(file_path, new_data)
            count += 1
            
        except Exception as e:
            tqdm.write(f"❌ 处理 {filename} 失败: {e}")

    print(f"\n✅ Padding 完成！")
    print(f"�� 共处理文件: {count} 个")
    print(f"�� 最终 Z 轴层数: 19 (4层0 + 15层数据)")


if __name__ == "__main__":
    generate_all_splits_predictions()

    # pad_diff_files_with_zeros()
