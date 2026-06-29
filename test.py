import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm  # 用于显示进度条

# ================= 配置区域 =================
INPUT_DIR = "/data02/AIUnet/dataset_fixedmask/Norm_tem_rot"  # 输入数据目录，包含 .npy 文件
OUTPUT_DIR = "/data02/AIUnet/dataset_fixedmask/Norm_tem_rot/plots"

CUSTOM_VMIN = 0     # 自定义最小值
CUSTOM_VMAX = 2     # 自定义最大值
HEIGHT_LAYER = 5    # 第5层索引高度 (Z轴索引为5)
# ===========================================

def process_and_plot():
    # 1. 确保输出文件夹存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 2. 获取所有 .npy 文件
    npy_files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.npy')]
    
    if not npy_files:
        print(f"❌ 在 {INPUT_DIR} 中没有找到任何 .npy 文件！")
        return
        
    print(f"�� 找到 {len(npy_files)} 个 .npy 文件，开始处理...")
    
 

    # 4. 遍历处理每个文件
    for filename in tqdm(npy_files, desc="处理进度"):
        file_path = os.path.join(INPUT_DIR, filename)
        
        try:
            # 读取数据，形状应为 (1, 3, 30, 201, 201)
            read = np.load(file_path)
            
            # 去除 Batch 维度 (1, 3, 30, 201, 201) -> (3, 30, 201, 201)
            if read.ndim == 5 and read.shape[0] == 1:
                data = read[0]
            else:
                data = read
                
            # 提取 U, V, W 通道并计算合速度
            u = data[0]
            v = data[1]
            w = data[2] if data.shape[0] >= 3 else 0
            
            # velocity_mag 形状: (30, 201, 201)
            velocity_mag = np.sqrt(u**2 + v**2 + w**2)
            
            # 提取指定高度层 (Z, Y, X) -> 取第 Z 层
            velocity_2d = velocity_mag[:, :, HEIGHT_LAYER]
            
            # 创建画布
            fig, ax = plt.subplots(figsize=(8, 6))
            
            im = ax.imshow(
                velocity_2d, 
                cmap='jet', 
                origin='lower',
                vmin=CUSTOM_VMIN,
                vmax=CUSTOM_VMAX
            )
            
            title_str = f'{filename}\n高度层索引 {HEIGHT_LAYER} (范围: {CUSTOM_VMIN}~{CUSTOM_VMAX} m/s)'
            ax.set_title(title_str)
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            
            plt.colorbar(im, ax=ax, label='风速 (m/s)')
            plt.tight_layout()
            
            # 保存图像，命名与 npy 文件一致
            save_name = filename.replace('.npy', '.png')
            save_path = os.path.join(OUTPUT_DIR, save_name)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            
            # 关闭画布释放内存
            plt.close(fig)
            
        except Exception as e:
            print(f"\n⚠️ 处理文件 {filename} 时出错: {e}")

    print(f"\n✅ 所有文件处理完毕！图像已保存至: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_and_plot()
