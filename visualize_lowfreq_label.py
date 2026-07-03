import os
import numpy as np
import matplotlib.pyplot as plt

DATASET_ROOT = r"D:\Unet\dataset"

SAMPLE = "v200"
ANGLE = "0angle"
Z = 0

ave_path = os.path.join(DATASET_ROOT, "cfddata_ave", f"{SAMPLE}_LG_{ANGLE}_ave.npy")
low_path = os.path.join(DATASET_ROOT, "cfddata_ave_lowfreq_f16", f"{SAMPLE}_LG_{ANGLE}_ave.npy")
tem_path = os.path.join(DATASET_ROOT, "cfddata", f"{SAMPLE}_LG_{ANGLE}_tem.npy")
res_path = os.path.join(DATASET_ROOT, "cnn_diff_lowfreq_f16", f"{SAMPLE}_LG_{ANGLE}_tem.npy")

out_dir = os.path.join(DATASET_ROOT, "lowfreq_check")
os.makedirs(out_dir, exist_ok=True)

def load_mag(path, z):
    a = np.load(path)  # [3, H, W, Z]
    print(path, a.shape, a.min(), a.max(), a.mean(), a.std())
    u = a[0, :, :, z]
    v = a[1, :, :, z]
    w = a[2, :, :, z]
    return np.sqrt(u**2 + v**2 + w**2)

ave = load_mag(ave_path, Z)
low = load_mag(low_path, Z)
tem = load_mag(tem_path, Z)
res = load_mag(res_path, Z)

fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# 前三张用同一个 colorbar 范围
vmin = min(ave.min(), low.min(), tem.min())
vmax = max(ave.max(), low.max(), tem.max())

items = [
    ("GT Ave", ave, vmin, vmax, "jet"),
    ("LowFreq Label", low, vmin, vmax, "jet"),
    ("GT Tem", tem, vmin, vmax, "jet"),
    ("Residual |Tem-Low|", res, res.min(), res.max(), "RdBu_r"),
]

for ax, (title, img, v0, v1, cmap) in zip(axes, items):
    im = ax.imshow(img, cmap=cmap, vmin=v0, vmax=v1)
    ax.set_title(f"{title} | {SAMPLE} {ANGLE} z={Z}")
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)

plt.tight_layout()

save_path = os.path.join(out_dir, f"{SAMPLE}_{ANGLE}_z{Z}_lowfreq_check.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight")
plt.show()

print("saved:", save_path)
