import argparse
import os
import random
import time
from pathlib import Path


def clean_cuda_env():
    os.environ["CUDA_PATH"] = ""
    parts = os.environ.get("PATH", "").split(os.pathsep)
    parts = [p for p in parts if not p.lower().startswith(r"e:\cuda")]
    os.environ["PATH"] = os.pathsep.join(parts)


clean_cuda_env()

import torch
import yaml
import numpy as np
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


@torch.no_grad()
def run_validation(model, val_loader, device):
    model.eval()
    loss_sum = 0.0
    count = 0

    for batch_idx, batch in enumerate(val_loader):
        batch = move_batch_to_device(batch, device)
        loss = compute_loss(model, batch)
        loss_value = float(loss.detach().cpu())
        loss_sum += loss_value
        count += 1

        if (batch_idx + 1) % 10 == 0 or batch_idx == 0 or (batch_idx + 1) == len(val_loader):
            torch.cuda.synchronize()
            avg_loss = loss_sum / max(count, 1)
            print(f"val step {batch_idx + 1}/{len(val_loader)} loss={loss_value:.6f} avg={avg_loss:.6f}")

    return loss_sum / max(count, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/unet.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--save-dir", default=r"D:\Unet\wind_dierction_lowpass_0227\logs\unet\manual_gpu")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    model_args = cfg["model_args"]
    data_args = cfg["data_args"]
    epochs = args.epochs if args.epochs is not None else int(model_args.get("epochs", 1))

    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment.")

    device = torch.device("cuda")
    model = WindModel(model_args, data_args)
    model.setup("fit")
    model = model.to(device)

    opt_cfg = model.configure_optimizers()
    optimizer = opt_cfg["optimizer"] if isinstance(opt_cfg, dict) else opt_cfg
    scheduler = opt_cfg.get("lr_scheduler") if isinstance(opt_cfg, dict) else None

    train_num_workers = int(model_args.get("num_workers", 0))
    train_loader = DataLoader(
        model.train_dataset,
        batch_size=int(data_args["batch_size"]),
        shuffle=args.shuffle,
        num_workers=train_num_workers,
        pin_memory=bool(data_args.get("pin_memory", False)),
        persistent_workers=bool(data_args.get("persistent_workers", False)) and train_num_workers > 0,
        drop_last=bool(data_args.get("drop_last", False)),
    )
    val_loader = None
    if not args.no_validate:
        val_loader = DataLoader(
            model.val_dataset,
            batch_size=int(data_args["batch_size"]),
            shuffle=False,
            num_workers=train_num_workers,
            pin_memory=bool(data_args.get("pin_memory", False)),
            persistent_workers=bool(data_args.get("persistent_workers", False)) and train_num_workers > 0,
            drop_last=False,
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"torch: {torch.__version__}, cuda: {torch.version.cuda}, cudnn_enabled: {torch.backends.cudnn.enabled}")
    print(f"train samples: {len(model.train_dataset)}, batches per epoch: {len(train_loader)}, epochs: {epochs}")
    if val_loader is not None:
        print(f"val samples: {len(model.val_dataset)}, val batches: {len(val_loader)}")

    global_step = 0
    start = time.time()
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.0
        count = 0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(train_loader):
            batch = move_batch_to_device(batch, device)
            loss = compute_loss(model, batch)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            if scheduler is not None:
                scheduler.step(global_step + 1)

            loss_value = float(loss.detach().cpu())
            loss_sum += loss_value
            count += 1
            global_step += 1

            if (batch_idx + 1) % 10 == 0 or batch_idx == 0 or (batch_idx + 1) == len(train_loader):
                torch.cuda.synchronize()
                avg_loss = loss_sum / max(count, 1)
                print(
                    f"epoch {epoch + 1}/{epochs} "
                    f"step {batch_idx + 1}/{len(train_loader)} "
                    f"loss={loss_value:.6f} avg={avg_loss:.6f}"
                )

        avg_loss = loss_sum / max(count, 1)
        val_loss = None
        if val_loader is not None:
            val_loss = run_validation(model, val_loader, device)

        ckpt_path = save_dir / f"manual_epoch{epoch + 1}.pt"
        torch.save(
            {
                "epoch": epoch + 1,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_args": model_args,
                "data_args": data_args,
                "avg_loss": avg_loss,
                "val_loss": val_loss,
            },
            ckpt_path,
        )
        val_msg = f" val_loss={val_loss:.6f}" if val_loss is not None else ""
        print(
            f"epoch {epoch + 1} done avg_loss={avg_loss:.6f}{val_msg} "
            f"seconds={time.time() - epoch_start:.2f} saved={ckpt_path}"
        )

    print(f"training done seconds={time.time() - start:.2f}")


if __name__ == "__main__":
    main()
