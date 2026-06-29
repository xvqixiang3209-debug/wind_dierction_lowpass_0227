import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import yaml
import sys



import matplotlib as mpl
mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['axes.unicode_minus'] = False

project_root=r"/data02/Unet/wind_dierction_lowpass_0227"
sys.path.append(project_root)  # 添加项目根目录到路径
from models import model_highAware
from dataprocess_windf import WindDataset
from torch.utils.data import DataLoader

def get_device():
    """自动选择设备"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    else:
        return torch.device('cpu')
    
def visualize_velocityM(predicted_mag, ground_truth_mag, difference_mag, sample_idx, batch, save_dir=None,  height_layers=[0]):
    """可视化单个样本的预测结果
    
    Args:
        predicted_mag: 预测的风速大小，形状 (1, 1, 7, 201, 121)
        ground_truth_mag: 真实的风速大小，形状 (1, 1, 7, 201, 121)  
        difference_mag: 预测误差，形状 (1, 1, 7, 201, 121)
        sample_idx: 样本索引
        batch: 批次数据
        save_dir: 保存目录
        height_layers: 要显示的高度层列表，如 [0] 或 [0,1,2,3,4,5,6]
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    # 设置中文字体
    plt.rcParams['axes.unicode_minus'] = False
        # 1. 定义字体和字号字典
    font_options = {
        'family': 'Times New Roman', # 纯英文图表推荐用 Times New Roman
        'size': 18                  # �� 这里的全局字号才会真正生效！
    }

    # 2. 将字典应用到全局配置中 (您之前漏掉了这一句)
    plt.rc('font', **font_options)

    # 获取元数据
    wind_speed = "unknown"
    wind_direction = "unknown"
    mask = None

    if 'wind_speed' in batch:
        wind_speed = batch['wind_speed'][0] if isinstance(batch['wind_speed'], (list, tuple)) else batch['wind_speed']
    if 'wind_direction' in batch:
        wind_direction = batch['wind_direction'][0] if isinstance(batch['wind_direction'], (list, tuple)) else batch['wind_direction']
    if 'building_mask' in batch:
        mask = batch['building_mask'][0] if isinstance(batch['building_mask'], (list, tuple)) else batch['building_mask']

    # 移除批次维度和通道维度
    # 从 (1, 1, 7, 201, 121) 变成 (7, 201, 121)
    predicted_mag = predicted_mag.squeeze(0).squeeze(0)  # 移除批次和通道维度
    ground_truth_mag = ground_truth_mag.squeeze(0).squeeze(0)
    difference_mag = difference_mag.squeeze(0).squeeze(0)
    
    print(f"处理后的形状 - predicted: {predicted_mag.shape}, ground_truth: {ground_truth_mag.shape}, diff: {difference_mag.shape}")

    # 为每个高度层创建可视化
    for height_idx, height_layer in enumerate(height_layers):
        # 选择要显示的高度层
        predicted_np = predicted_mag[height_layer].numpy()  # 形状: (201, 121)
        ground_truth_np = ground_truth_mag[height_layer].numpy()  # 形状: (201, 121)
        difference_np = difference_mag[height_layer].numpy()  # 形状: (201, 121)

        print(f"高度层 {height_layer} 形状 - predicted: {predicted_np.shape}, ground_truth: {ground_truth_np.shape}")

        # 如果有mask，转换为numpy并选择相同的高度层
        if mask is not None:
            # 移除mask的批次维度
            if mask.dim() == 4:  # 形状 (1, 7, 201, 121)
                mask = mask.squeeze(0)  # 变成 (7, 201, 121)
            mask_np = mask[height_layer].cpu().numpy()  # 形状: (201, 121)
            
            # 获取原始 mask
            original_mask_np = mask[height_layer].cpu().numpy()  # 形状: (201, 121)
            
            # �� 新增：进行向右和向下平移
            shift_y = 10  # 向下平移 10 个单位 (行)
            shift_x = 10  # 向右平移 10 个单位 (列)
            
            # 创建一个全零的背景画布
            mask_np = np.zeros_like(original_mask_np)
            
            # 将原始 mask 切片后，赋值到偏移后的位置上
            # [10:, 10:] 接收原来 [:-10, :-10] 的数据
            mask_np[shift_y:, shift_x:] = original_mask_np[:-shift_y, :-shift_x]

        else:
            mask_np = None

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 预测的速度大小（叠加mask）
        vmin = min(predicted_np.min(), ground_truth_np.min())
        vmax = max(predicted_np.max(), ground_truth_np.max())

        # im1 = axes[0].imshow(predicted_np, cmap='jet', vmin=vmin, vmax=vmax)
        im1 = axes[0].imshow(predicted_np, cmap='jet', vmin=0, vmax=6)
        if mask_np is not None:

            # 创建明显的白色填充建筑区域
            building_overlay = np.zeros((*mask_np.shape, 4))  # RGBA数组
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]    # 透明背景
            axes[0].imshow(building_overlay)
            # 添加黑色边框
            axes[0].contour(mask_np, colors='black', linewidths=0.5)
        # axes[0].set_title(f'CNN')
        # plt.colorbar(im1, ax=axes[0])

        # 真实的速度大小（叠加mask）
        # im2 = axes[1].imshow(ground_truth_np, cmap='jet', vmin=vmin, vmax=vmax)
        im2 = axes[1].imshow(ground_truth_np, cmap='jet', vmin=0, vmax=6)
        if mask_np is not None:
            building_overlay = np.zeros((*mask_np.shape, 4))
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]
            axes[1].imshow(building_overlay)
            axes[1].contour(mask_np, colors='black', linewidths=0.5)
        # axes[1].set_title(f'Ground Truth')
        # plt.colorbar(im2, ax=axes[1])

        # 误差（叠加mask）
        diff_max = max(abs(difference_np.min()), abs(difference_np.max()))
        # im3 = axes[2].imshow(difference_np, cmap='RdBu_r', vmin=-diff_max, vmax=diff_max)
        im3 = axes[2].imshow(difference_np, cmap='RdBu_r', vmin=0, vmax=6)
        if mask_np is not None:
            building_overlay = np.zeros((*mask_np.shape, 4))
            building_overlay[mask_np == 1] = [1, 1, 1, 0.8]  # 白色，高不透明度
            building_overlay[mask_np == 0] = [0, 0, 0, 0]
            axes[2].imshow(building_overlay)
            axes[2].contour(mask_np, colors='black', linewidths=0.5)
        # axes[2].set_title(f'Error')
        # plt.colorbar(im3, ax=axes[2])

        plt.tight_layout()

        if save_dir:
            filename = f"0507.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            print(f"图片已保存: {filename}")

        # 显示图片
        plt.show()
        plt.close()

        # 打印统计信息
        print(f"样本 {sample_idx} 统计 (高度层 {height_layer}):")
        print(f"  预测速度大小 - 最小值: {predicted_np.min():.3f}, 最大值: {predicted_np.max():.3f}")
        print(f"  真实速度大小 - 最小值: {ground_truth_np.min():.3f}, 最大值: {ground_truth_np.max():.3f}")
        print(f"  预测误差 - 均值: {difference_np.mean():.3f}, 绝对值均值: {np.abs(difference_np).mean():.3f}")

        # 打印mask信息
        if mask_np is not None:
            building_ratio = mask_np.mean()
            print(f"  建筑mask - 建筑区域比例: {building_ratio:.3f} ({building_ratio*100:.1f}%)")
        print("-" * 50)

    
    #==========================================================
import torch.nn.functional as F
def lowpass_3d( x, factor: int):
    """
    x: [B, 3, Z, H, W]
    return: [B, 3, Z, H, W] 的低频分量
    """
    if factor == 1:
        return x
    B, C, Z, H, W = x.shape
    x2 = x.reshape(B * C * Z, 1, H, W)
    x_ds = F.avg_pool2d(x2, kernel_size=factor, stride=factor)
    x_lp = F.interpolate(x_ds, size=(H, W), mode="bilinear", align_corners=False)
    return x_lp.reshape(B, C, Z, H, W)

#=====================================================


def visualize_test_results(height_layers=None, target_sample=None):
    """在测试集上进行预测并与ground truth对比可视化"""
    import torch
    import matplotlib.pyplot as plt
    import numpy as np
    import os
    import yaml
    import sys
    import importlib  

    # 重新加载相关模块
    modules_to_reload = ['models.unet.cnn_highAware', 'models.model_highAware', 'dataprocess']
    for module_name in modules_to_reload:
        if module_name in sys.modules:
            importlib.reload(sys.modules[module_name])
            print(f"已重新加载: {module_name}")

    # 设置项目根目录
    project_root = "/data02/Unet/wind_dierction_lowpass_0227"
    sys.path.append(project_root)
    
    # 修改导入路径
    from models import model_highAware_ave  # 改为新的模型
    from dataprocess_windf import WindDataset
    from torch.utils.data import DataLoader

    def get_device():
        if torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')
            
    if height_layers is None:
        height_layers = [0, 1, 2, 3, 4, 5, 6, 7]
        print("使用默认高度层: [0, 1, 2, 3, 4, 5, 6, 7]")
    else:
        print(f"使用外部指定的高度层: {height_layers}")
        
    # 1. 加载配置文件
    config_path = os.path.join(project_root, 'config', 'unet.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    model_args = config['model_args']
    data_args = config['data_args']
    print("当前读取的 config_path =", config_path)
    print("test_conditions =", data_args['test_conditions'])
    print("val_conditions =", data_args['val_conditions'])
    print("base_path =", data_args['base_path'])
    # 2. 加载训练好的模型
    checkpoint_path = os.path.join( "/data02/Unet/Tem_logs/unet/AI-CFD/0529-cnn-431-8dir-uvmap/checkpoints/epoch=281-val_loss=0.0654.ckpt")
    device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 创建模型 - 使用新的模型类
    trained_model = model_highAware.WindModel(  # 改为 model_highAware
        model_args=model_args,
        data_args=data_args
    )

    # 加载状态字典
    state_dict = checkpoint['state_dict'] # 模型网络权重

    def clean_state_dict(state_dict):
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith('_orig_mod.'):
                cleaned[k[10:]] = v
            else:
                cleaned[k] = v
        return cleaned

    cleaned_state_dict = clean_state_dict(state_dict)

    # 加载状态字典
    missing_keys, unexpected_keys = trained_model.load_state_dict(cleaned_state_dict, strict=False)
    print("missing_keys:", len(missing_keys), missing_keys[:20])
    print("unexpected_keys:", len(unexpected_keys), unexpected_keys[:20])
    trained_model.setup(stage='test')
    trained_model.to(device)
    trained_model.eval()
    
    # 3. 加载测试数据
    dataset_data_args = data_args.copy()
    dataset_data_args['verbose'] = False

    test_dataset = WindDataset(
        data_dir=data_args['base_path'],
        data_args=dataset_data_args,
        split='test'
    )

    print(f"测试数据集样本数量: {len(test_dataset)}")
    print("test_dataset samples:")
    for i in range(len(test_dataset)):
        s = test_dataset.samples[i]
        print(i, s['condition'], s['angle'], s['filename'])
    # 4. 设置保存目录
    save_dir = os.path.join(project_root, f"0426-test_results_{target_sample}_all_directions")
    os.makedirs(save_dir, exist_ok=True)

    # 5. 找到目标风条件的所有样本索引
    target_indices = []
    angle_names = []
    angle_values = []
    
    print(f"搜索风条件 '{target_sample}' 的所有样本...")
    for i in range(len(test_dataset)):
        sample = test_dataset[i]
        if sample['wind_condition'] == target_sample:
            target_indices.append(i)
            angle_names.append(sample['angle'])
            angle_values.append(sample['angle'])

    
   
    if not target_indices:
        print(f"❌ 未找到风条件 '{target_sample}' 的任何样本")
        return
    
    print(f"找到 {len(target_indices)} 个样本，风向: {angle_names}")
    
    # 6. 对每个风向进行预测 - 关键修改！
    with torch.no_grad():
        for idx, (sample_idx, angle_name, angle_value) in enumerate(zip(target_indices, angle_names, angle_values)):
            print(f"\n{'='*60}")
            print(f"处理第 {idx+1}/{len(target_indices)} 个样本")
            print(f"风条件: {target_sample}, 风向: {angle_name}, 角度: {angle_value}°")
            print(f"{'='*60}")
            
            batch = test_dataset[sample_idx]
            
            # 将单个样本转换为batch形式
            inputs = batch['inflow'].unsqueeze(0)
            ground_truth = batch['target'].unsqueeze(0)
            #ground_truth = ground_truth-lowpass_3d(ground_truth, factor=16) # 对ground truth进行低通滤波
            mask = batch['building_mask'].unsqueeze(0)
            wind_params = batch['wind_params'].unsqueeze(0)  # 添加风参数

            # 确保张量是连续的
            inputs = inputs.contiguous()
            ground_truth = ground_truth.contiguous()
            mask = mask.contiguous()
            wind_params = wind_params.contiguous()
        
            # 移动到设备
            inputs = inputs.to(device)
            ground_truth = ground_truth.to(device)
            mask = mask.to(device)
            wind_params = wind_params.to(device)
            print("inputs range:", inputs.min(), inputs.max())
            print("mask unique:", torch.unique(mask), "mask sum:", mask.sum())
            print("ground_truth range:", ground_truth.min().item(), ground_truth.max().item())
            print("ground_truth std:", ground_truth.std().item())
            
            # 模型预测 - 直接调用，不需要手动reshape！

            print("开始模型预测...")
            predicted_UVW = trained_model(inputs, mask, wind_params)  # 直接调用
            print(f"模型预测成功，输出形状: {predicted_UVW.shape}")
            print("predicted_UVW range:", predicted_UVW.min().item(), predicted_UVW.max().item())
            print("predicted_UVW std:", predicted_UVW.std().item()) 
            print("pred layer3 u range:", predicted_UVW[0,0,3].min().item(), predicted_UVW[0,0,3].max().item())
            print("pred layer3 v range:", predicted_UVW[0,1,3].min().item(), predicted_UVW[0,1,3].max().item())
            print("pred layer3 w range:", predicted_UVW[0,2,3].min().item(), predicted_UVW[0,2,3].max().item())

            print("gt layer3 u range:", ground_truth[0,0,3].min().item(), ground_truth[0,0,3].max().item())
            print("gt layer3 v range:", ground_truth[0,1,3].min().item(), ground_truth[0,1,3].max().item())
            print("gt layer3 w range:", ground_truth[0,2,3].min().item(), ground_truth[0,2,3].max().item())
            # 反标准化
            predicted_UVW = trained_model.denormalize_outputs(predicted_UVW)
            ground_truth_UVW = trained_model.denormalize_outputs(ground_truth)

            # 计算三维速度大小 - 注意：先检查是否需要修正项
            print(f"反标准化后数值范围:")
            print(f"  predicted_UVW: [{predicted_UVW.min():.3f}, {predicted_UVW.max():.3f}]")
            print(f"  ground_truth_UVW: [{ground_truth_UVW.min():.3f}, {ground_truth_UVW.max():.3f}]")
            
            import json
            MEAN_JSON_PATH = '/data02/Unet/dataset/mean_velocities.json'

            with open(MEAN_JSON_PATH, 'r') as f:
                mean_val = json.load(f)[target_sample]

            # 先不加修正项，看看原始结果
            predicted_U = predicted_UVW[:, 0:1, :, :] 
            predicted_V = predicted_UVW[:, 1:2, :, :]  
            predicted_W = predicted_UVW[:, 2:3, :, :]  
            predicted_magnitude = mean_val*torch.sqrt(predicted_U**2 + predicted_V**2 + predicted_W**2)
            
            ground_truth_U = ground_truth_UVW[:, 0:1, :, :]
            ground_truth_V = ground_truth_UVW[:, 1:2, :, :]
            ground_truth_W = ground_truth_UVW[:, 2:3, :, :]
            ground_truth_magnitude = mean_val*torch.sqrt(ground_truth_U**2 + ground_truth_V**2 + ground_truth_W**2)
            
            print(f"三维速度大小计算完成:")
            print(f"  predicted_magnitude范围: [{predicted_magnitude.min():.3f}, {predicted_magnitude.max():.3f}]")
            print(f"  ground_truth_magnitude范围: [{ground_truth_magnitude.min():.3f}, {ground_truth_magnitude.max():.3f}]")
            
            # 如果预测值还是太大，可能需要检查反归一化过程
            if predicted_magnitude.max() > 100:  # 如果预测值异常大
                print("⚠️  警告: 预测值异常大，可能需要检查反归一化过程")
            
            # 计算预测误差
            difference_magnitude = predicted_magnitude - ground_truth_magnitude

            # 移回CPU
            predicted_magnitude = predicted_magnitude.cpu().squeeze(0)
            ground_truth_magnitude = ground_truth_magnitude.cpu().squeeze(0)
            difference_magnitude = difference_magnitude.cpu().squeeze(0)
            
            # 创建batch字典
            visualization_batch = {
                'wind_speed': target_sample,
                'wind_direction': f"{angle_name}({angle_value}°)",
                'building_mask': mask.cpu().squeeze(0),
                'angle_name': angle_name,
                'angle_value': angle_value
            }
            
            # 调用可视化函数
            visualize_velocityM(
                predicted_magnitude, 
                ground_truth_magnitude, 
                difference_magnitude, 
                idx, 
                visualization_batch, 
                save_dir, 
                height_layers
            )

    print(f"\n🎉 测试集风条件 '{target_sample}' 的所有 {len(target_indices)} 个风向可视化完成！")
    print(f"结果保存在: {save_dir}")


visualize_test_results(height_layers=[0], target_sample='v9')
