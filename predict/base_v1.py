import os
import sys
import json
import yaml
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

mpl.rcParams['font.family'] = 'Times New Roman'
mpl.rcParams['mathtext.fontset'] = 'stix'
mpl.rcParams['axes.unicode_minus'] = False

project_root = r"D:\Unet\wind_dierction_lowpass_0227"
sys.path.append(project_root)

from models import model_highAware_ave
from dataprocess_windf_ave import WindDataset


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_3d(x):
    """把 [1,1,Z,H,W] / [1,Z,H,W] / [Z,H,W] 统一成 [Z,H,W]"""
    while x.ndim > 3:
        x = x.squeeze(0)
    return x


def visualize_velocityM(
    predicted_mag,
    ground_truth_ave_mag,
    ground_truth_tem_mag,
    difference_mag,
    sample_idx,
    batch,
    save_dir=None,
    height_layers=[0],
):
    plt.rc("font", family="Times New Roman", size=18)

    mask = batch.get("building_mask", None)
    angle_name = batch.get("angle_name", "unknown")

    predicted_mag = to_3d(predicted_mag)
    ground_truth_ave_mag = to_3d(ground_truth_ave_mag)
    ground_truth_tem_mag = to_3d(ground_truth_tem_mag)
    difference_mag = to_3d(difference_mag)

    if mask is not None:
        mask = to_3d(mask)

    print(
        "处理后形状:",
        "pred", predicted_mag.shape,
        "ave", ground_truth_ave_mag.shape,
        "tem", ground_truth_tem_mag.shape,
        "diff", difference_mag.shape,
    )

    for height_layer in height_layers:
        predicted_np = predicted_mag[height_layer].numpy()
        ave_np = ground_truth_ave_mag[height_layer].numpy()
        tem_np = ground_truth_tem_mag[height_layer].numpy()
        diff_np = difference_mag[height_layer].numpy()

        if mask is not None:
            original_mask_np = mask[height_layer].cpu().numpy()

            shift_y = 10
            shift_x = 10
            mask_np = np.zeros_like(original_mask_np)
            mask_np[shift_y:, shift_x:] = original_mask_np[:-shift_y, :-shift_x]
        else:
            mask_np = None

        fig, axes = plt.subplots(1, 4, figsize=(24, 5))

        vmax = max(predicted_np.max(), ave_np.max(), tem_np.max())
        vmax = max(vmax, 1e-6)
        
        ims = []
        ims.append(axes[0].imshow(predicted_np, cmap="jet", vmin=0, vmax=vmax))
        axes[0].set_title("CNN Pred")

        ims.append(axes[1].imshow(ave_np, cmap="jet", vmin=0, vmax=vmax))
        axes[1].set_title("GT Ave")

        ims.append(axes[2].imshow(tem_np, cmap="jet", vmin=0, vmax=vmax))
        axes[2].set_title("GT Tem")

        diff_max = max(abs(diff_np.min()), abs(diff_np.max()), 1e-6)
        ims.append(axes[3].imshow(diff_np, cmap="RdBu_r", vmin=-diff_max, vmax=diff_max))
        axes[3].set_title("Pred - GT Ave")

        if mask_np is not None:
            overlay = np.zeros((*mask_np.shape, 4))
            overlay[mask_np == 1] = [1, 1, 1, 0.8]
            overlay[mask_np == 0] = [0, 0, 0, 0]

            for ax in axes:
                ax.imshow(overlay)
                ax.contour(mask_np, colors="black", linewidths=0.5)

        plt.colorbar(ims[2], ax=axes[:3], fraction=0.025, pad=0.02)
        plt.colorbar(ims[3], ax=axes[3], fraction=0.046, pad=0.04)

        plt.tight_layout()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            filename = f"{sample_idx}_{angle_name}_H{height_layer}_pred_ave_tem_diff.png"
            filepath = os.path.join(save_dir, filename)
            plt.savefig(filepath, dpi=150, bbox_inches="tight")
            print(f"图片已保存: {filepath}")

        plt.show()
        plt.close()

        print(f"样本 {sample_idx}, 风向 {angle_name}, 高度层 {height_layer}")
        print(f"  Pred min/max/mean/std: {predicted_np.min():.3f}, {predicted_np.max():.3f}, {predicted_np.mean():.3f}, {predicted_np.std():.3f}")
        print(f"  Ave  min/max/mean/std: {ave_np.min():.3f}, {ave_np.max():.3f}, {ave_np.mean():.3f}, {ave_np.std():.3f}")
        print(f"  Tem  min/max/mean/std: {tem_np.min():.3f}, {tem_np.max():.3f}, {tem_np.mean():.3f}, {tem_np.std():.3f}")
        print(f"  |Tem-Ave| mean: {np.abs(tem_np - ave_np).mean():.3f}")
        print("-" * 60)


def load_tem_gt(data_args, target_sample, angle_name, device):
    tem_path = os.path.join(
        data_args["base_path"],
        "cfddata",
        f"{target_sample}_LG_{angle_name}_tem.npy",
    )

    if not os.path.exists(tem_path):
        raise FileNotFoundError(f"瞬时场文件不存在: {tem_path}")

    tem_np = np.load(tem_path)[:3]  # [3,H,W,Z]
    tem_tensor = torch.from_numpy(tem_np).float().permute(0, 3, 1, 2).unsqueeze(0)

    height_indices = data_args.get("height", [])
    if height_indices:
        tem_tensor = tem_tensor[:, :, height_indices, :, :]

    return tem_tensor.contiguous().to(device)


def magnitude(uvw, mean_val):
    u = uvw[:, 0:1]
    v = uvw[:, 1:2]
    w = uvw[:, 2:3]
    return mean_val * torch.sqrt(u ** 2 + v ** 2 + w ** 2)


def visualize_test_results(height_layers=None, target_sample="v200"):
    if height_layers is None:
        height_layers = [0, 1, 2, 3, 4, 5]

    config_path = os.path.join(project_root, "config", "unet.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_args = config["model_args"]
    data_args = config["data_args"]
    data_args["use_angles"] = ["0angle", "45angle"]

    print("config_path =", config_path)
    print("test_conditions =", data_args["test_conditions"])
    print("val_conditions =", data_args["val_conditions"])
    print("base_path =", data_args["base_path"])

    checkpoint_path = r"D:\Unet\Tem_logs\unet\AI-CFD\0615-cnn-lowfreq-f16-0-45\checkpoints\epoch=39-val_loss=1.3485.ckpt"
    device = get_device()

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint["state_dict"]

    def clean_state_dict(sd):
        cleaned = {}
        for k, v in sd.items():
            if k.startswith("_orig_mod."):
                k = k[len("_orig_mod."):]
            cleaned[k] = v
        return cleaned

    trained_model = model_highAware_ave.WindModel(
        model_args=model_args,
        data_args=data_args,
    )

    missing_keys, unexpected_keys = trained_model.load_state_dict(
        clean_state_dict(state_dict),
        strict=False,
    )

    print("========== Checkpoint Load Debug ==========")
    print("Missing keys number:", len(missing_keys))
    print("Unexpected keys number:", len(unexpected_keys))

    print("Missing keys:")
    for k in missing_keys[:50]:
        print("  ", k)

    print("Unexpected keys:")
    for k in unexpected_keys[:50]:
        print("  ", k)
    print("==========================================")
    print("missing_keys:", len(missing_keys), missing_keys[:20])
    print("unexpected_keys:", len(unexpected_keys), unexpected_keys[:20])

    trained_model.setup(stage="test")
    trained_model.to(device)
    trained_model.eval()

    dataset_data_args = data_args.copy()
    dataset_data_args["verbose"] = False

    test_dataset = WindDataset(
        data_dir=data_args["base_path"],
        data_args=dataset_data_args,
        split="test",
    )

    test_dataset.samples = [
        s for s in test_dataset.samples
        if s["angle"] in ["0angle", "45angle"]
    ]

    print("WindDataset 来自:", WindDataset.__module__)
    print(f"测试数据集样本数量: {len(test_dataset)}")
    print("test_dataset samples:")
    for i, s in enumerate(test_dataset.samples):
        print(i, s["condition"], s["angle"], s["filename"], s["cfd_path"])

    target_indices = []
    angle_names = []

    for i in range(len(test_dataset)):
        sample = test_dataset.samples[i]
        if sample["condition"] == target_sample:
            target_indices.append(i)
            angle_names.append(sample["angle"])

    if not target_indices:
        print(f"未找到风条件 {target_sample}")
        return

    save_dir = os.path.join(
        project_root,
        f"ave_tem_compare_{target_sample}",
    )
    os.makedirs(save_dir, exist_ok=True)

    mean_json_path = r"D:\Unet\dataset\mean_velocities.json"
    with open(mean_json_path, "r") as f:
        mean_val = json.load(f)[target_sample]

    print("mean_val:", mean_val)

    with torch.no_grad():
        for idx, (sample_idx, angle_name) in enumerate(zip(target_indices, angle_names)):
            print("=" * 80)
            print(f"处理 {idx + 1}/{len(target_indices)}: {target_sample}, {angle_name}")
            print("=" * 80)

            batch = test_dataset[sample_idx]

            inputs = batch["inflow"].unsqueeze(0).contiguous().to(device)
            ground_truth_ave = batch["target"].unsqueeze(0).contiguous().to(device)
            ground_truth_tem = load_tem_gt(data_args, target_sample, angle_name, device)

            mask = batch["building_mask"].unsqueeze(0).contiguous().to(device)
            wind_params = batch["wind_params"].unsqueeze(0).contiguous().to(device)

            print("inputs range:", inputs.min().item(), inputs.max().item())
            print("mask unique:", torch.unique(mask), "mask sum:", mask.sum().item())
            print("ave gt range:", ground_truth_ave.min().item(), ground_truth_ave.max().item())
            print("tem gt range:", ground_truth_tem.min().item(), ground_truth_tem.max().item())

            predicted_UVW = trained_model(inputs, mask, wind_params)

            predicted_UVW = trained_model.denormalize_outputs(predicted_UVW)
            ground_truth_ave_UVW = trained_model.denormalize_outputs(ground_truth_ave)
            ground_truth_tem_UVW = trained_model.denormalize_outputs(ground_truth_tem)

            predicted_mag = magnitude(predicted_UVW, mean_val)
            ground_truth_ave_mag = magnitude(ground_truth_ave_UVW, mean_val)
            ground_truth_tem_mag = magnitude(ground_truth_tem_UVW, mean_val)

            difference_mag = predicted_mag - ground_truth_ave_mag

            print("pred mag:", predicted_mag.min().item(), predicted_mag.max().item(), predicted_mag.mean().item(), predicted_mag.std().item())
            print("ave  mag:", ground_truth_ave_mag.min().item(), ground_truth_ave_mag.max().item(), ground_truth_ave_mag.mean().item(), ground_truth_ave_mag.std().item())
            print("tem  mag:", ground_truth_tem_mag.min().item(), ground_truth_tem_mag.max().item(), ground_truth_tem_mag.mean().item(), ground_truth_tem_mag.std().item())

            visualization_batch = {
                "wind_speed": target_sample,
                "wind_direction": angle_name,
                "building_mask": mask.cpu().squeeze(0),
                "angle_name": angle_name,
                "angle_value": angle_name,
            }

            visualize_velocityM(
                predicted_mag.cpu(),
                ground_truth_ave_mag.cpu(),
                ground_truth_tem_mag.cpu(),
                difference_mag.cpu(),
                idx,
                visualization_batch,
                save_dir,
                height_layers,
            )

    print(f"完成，结果保存在: {save_dir}")


if __name__ == "__main__":
    visualize_test_results(height_layers=[0], target_sample="v200")
