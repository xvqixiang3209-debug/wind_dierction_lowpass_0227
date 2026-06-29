import argparse
import os
import random
import time


def clean_cuda_env():
    os.environ["CUDA_PATH"] = ""
    parts = os.environ.get("PATH", "").split(os.pathsep)
    parts = [p for p in parts if not p.lower().startswith(r"e:\cuda")]
    os.environ["PATH"] = os.pathsep.join(parts)


clean_cuda_env()

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models.model_highAware import WindModel


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.contiguous().to(device, non_blocking=False)
        else:
            moved[key] = value
    return moved


def memory_mb():
    return round(torch.cuda.memory_allocated() / 1024 / 1024, 1)


def peak_memory_mb():
    return round(torch.cuda.max_memory_allocated() / 1024 / 1024, 1)


def compute_loss(model, batch):
    inputs = batch["inflow"]
    targets = batch["target"]
    mask = batch["building_mask"]
    wind_params = batch["wind_params"]

    outputs = model.forward(inputs, mask, wind_params)
    outputs_denorm = model.denormalize_outputs(outputs)
    targets_denorm = model.denormalize_outputs(targets)

    mae_loss = model.loss_MAE(outputs_denorm, targets_denorm)
    continuity_weight = float(model.model_args.get("continuity_weight", 0.0))
    moment_weight = float(model.model_args.get("moment_weight", 0.0))
    cont_loss = model.continuity_loss(outputs_denorm) if continuity_weight else outputs_denorm.new_tensor(0.0)
    mom_loss = model.moment_loss(outputs_denorm) if moment_weight else outputs_denorm.new_tensor(0.0)

    return mae_loss + continuity_weight * cont_loss + moment_weight * mom_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/unet.yaml")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--shuffle", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model_args = cfg["model_args"]
    data_args = cfg["data_args"]
    model_args["num_workers"] = 0
    data_args["batch_size"] = args.batch_size
    data_args["pin_memory"] = False
    data_args["persistent_workers"] = False

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment.")

    device = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    start = time.time()
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}, cuda: {torch.version.cuda}, cudnn_enabled: {torch.backends.cudnn.enabled}")
    print(f"batch_size: {args.batch_size}")

    model = WindModel(model_args, data_args)
    model.setup("fit")
    model = model.to(device)
    print(f"after model_to_device memory_mb={memory_mb()} peak_mb={peak_memory_mb()}")

    loader = DataLoader(
        model.train_dataset,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        num_workers=0,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False,
    )

    batch = next(iter(loader))
    print(f"loaded batch inflow_shape={tuple(batch['inflow'].shape)}")
    batch = move_batch_to_device(batch, device)
    print(f"after batch_to_device memory_mb={memory_mb()} peak_mb={peak_memory_mb()}")

    opt_cfg = model.configure_optimizers()
    optimizer = opt_cfg["optimizer"] if isinstance(opt_cfg, dict) else opt_cfg

    model.train()
    optimizer.zero_grad(set_to_none=True)
    loss = compute_loss(model, batch)
    torch.cuda.synchronize()
    print(f"after forward_loss loss={float(loss.detach().cpu()):.6f} memory_mb={memory_mb()} peak_mb={peak_memory_mb()}")

    loss.backward()
    torch.cuda.synchronize()
    print(f"after backward memory_mb={memory_mb()} peak_mb={peak_memory_mb()}")

    optimizer.step()
    torch.cuda.synchronize()
    print(f"after optimizer_step memory_mb={memory_mb()} peak_mb={peak_memory_mb()}")
    print(f"probe done seconds={time.time() - start:.2f}")


if __name__ == "__main__":
    main()
