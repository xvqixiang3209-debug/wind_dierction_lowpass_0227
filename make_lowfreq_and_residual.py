import os
import glob
import numpy as np
import torch
import torch.nn.functional as F

DATASET_ROOT = r"D:\Unet\dataset"

AVE_DIR = os.path.join(DATASET_ROOT, "cfddata_ave")
TEM_DIR = os.path.join(DATASET_ROOT, "cfddata")

LOW_DIR = os.path.join(DATASET_ROOT, "cfddata_ave_lowfreq_f16")
RES_DIR = os.path.join(DATASET_ROOT, "cnn_diff_lowfreq_f16")

FACTOR = 16

os.makedirs(LOW_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)


def lowpass_3d(x, factor):
    """
    x: [B, 3, Z, H, W]
    return: [B, 3, Z, H, W]
    """
    if factor == 1:
        return x

    B, C, Z, H, W = x.shape
    x2 = x.reshape(B * C * Z, 1, H, W)

    x_ds = F.avg_pool2d(x2, kernel_size=factor, stride=factor)
    x_lp = F.interpolate(x_ds, size=(H, W), mode="bilinear", align_corners=False)

    return x_lp.reshape(B, C, Z, H, W)


def np_to_bczhw(arr):
    """
    arr: [3, H, W, Z]
    return: [1, 3, Z, H, W]
    """
    x = torch.from_numpy(arr[:3]).float()
    x = x.permute(0, 3, 1, 2).unsqueeze(0)
    return x


def bczhw_to_np(x):
    """
    x: [1, 3, Z, H, W]
    return: [3, H, W, Z]
    """
    return x.squeeze(0).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)


def main():
    ave_files = sorted(glob.glob(os.path.join(AVE_DIR, "v*_LG_*angle_ave.npy")))

    if not ave_files:
        print(f"[error] 没找到 ave 文件: {AVE_DIR}")
        return

    for ave_path in ave_files:
        name = os.path.basename(ave_path)

        # v200_LG_0angle_ave.npy -> v200_LG_0angle_tem.npy
        tem_name = name.replace("_ave.npy", "_tem.npy")
        tem_path = os.path.join(TEM_DIR, tem_name)

        if not os.path.exists(tem_path):
            print(f"[skip] 找不到对应瞬时场: {tem_path}")
            continue

        ave = np.load(ave_path)[:3]   # [3,H,W,Z]
        tem = np.load(tem_path)[:3]   # [3,H,W,Z]

        ave_tensor = np_to_bczhw(ave)
        low_tensor = lowpass_3d(ave_tensor, FACTOR)

        low_np = bczhw_to_np(low_tensor)
        residual_np = tem - low_np

        low_path = os.path.join(LOW_DIR, name)
        res_path = os.path.join(RES_DIR, tem_name)

        np.save(low_path, low_np)
        np.save(res_path, residual_np.astype(np.float32))

        print(f"[ok] {name}")
        print(f"     ave      std: {ave.std():.4f}")
        print(f"     lowfreq  std: {low_np.std():.4f}")
        print(f"     residual std: {residual_np.std():.4f}")
        print(f"     low saved: {low_path}")
        print(f"     res saved: {res_path}")


if __name__ == "__main__":
    main()
