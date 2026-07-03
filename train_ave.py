import os
import sys
os.environ['WANDB_API_KEY'] = '93b3b718edf831b1c33fd998712b3b1a7080ebb0' #W&B的API-Key 
os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890" # 电脑代理时开启
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890" # 电脑代理时开启
import argparse
from pathlib import Path
import yaml
import torch
import lightning.pytorch as pl #lisghting 主包
from lightning.pytorch import loggers as pl_loggers
from lightning.pytorch.loggers import WandbLogger, CSVLogger
from lightning.pytorch.callbacks import ModelCheckpoint, StochasticWeightAveraging, Callback

from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.strategies.ddp import DDPStrategy
import wandb


# 1. 执行代码并存储结果，读取config的配置

# 2. 宏观调参









# 确保 torch.compile 可用，需要 PyTorch 2.0 及以上版本
if not hasattr(torch, 'compile'):
    print("Warning: torch.compile is not available. Please upgrade PyTorch to version 2.0 or higher for acceleration.")

pl.seed_everything(42)
CONFIG_PATH = r"D:\Unet\wind_dierction_lowpass_0227"  # 配置文件路径



# 优化加速
torch.set_float32_matmul_precision('high')


def main(args):





    #  ===============读取config配置文件=============
    config_filepath = os.path.join(CONFIG_PATH, "config", "unet.yaml")
    
    with open(config_filepath, 'r', encoding='utf-8') as f:
        hyperparams = yaml.load(f, Loader=yaml.FullLoader)

    model_args = hyperparams['model_args']
    data_args = hyperparams['data_args']
    data_args['use_angles'] = ['0angle', '45angle']
    tags = []
    group = None

    print("=" * 50)
    print(f"  空间维度: {data_args['spatial_dims']}")
    print(f"  高度层: {data_args['height']}")  
    print(f"  测试条件: {data_args['test_conditions']}")
    print(f"  验证条件: {data_args['val_conditions']}")
    print(f"  批大小: {data_args['batch_size']}")
    print("=" * 50)


    from models import model_highAware_ave
    mymodel = model_highAware_ave.WindModel(model_args=model_args, data_args=data_args)
    tags.append("unet")




    # ===============记录训练结果==============

    #创建日志文件夹

    log_dir = Path(r'D:\Unet\Tem_logs') / model_args['model_name']
    os.makedirs(log_dir, exist_ok=True)

    wandb_id = None

    if args.wandb_id:
        wandb_id = args.wandb_id

    wandb_logger = WandbLogger(
        name = model_args['model_name'],
        save_dir=log_dir,
        offline=True,
        id=wandb_id,
        resume="allow" if wandb_id else None,
        project="AI-CFD",
        group=group,
        tags=tags,
        config={**model_args, **data_args},
        version="0615-cnn-lowfreq-f16-0-45" #########  自定义log命名
    )

    #回调一：模型保存---自动保存损失最小
    checkpoint_callback = ModelCheckpoint(
        monitor='val_loss', 
        mode='min', 
        save_top_k=1,
        filename='{epoch}-{val_loss:.4f}'
    )
    #回调二：训练控制---早停：若loss连续150次没有提升
    early_stopping = EarlyStopping(
        
        monitor='train_loss',
        patience=150,
        #min_delta=0.001,  # 🎯 关键：只有改善>1%才算"改善"  
        mode='min',
        strict=True
    )
    #回调三：学习率记录---记录每个step的学习率
    lr_monitor = LearningRateMonitor(logging_interval='step')

    callbacks = [checkpoint_callback, early_stopping, lr_monitor]





    # ==============宏观调整训练参数==============
    trainer = pl.Trainer(
        devices=-1,
        accelerator='gpu',
        strategy="auto",
        precision="32",
        max_epochs=model_args['epochs'],
        logger=wandb_logger,
        check_val_every_n_epoch=1, ###每个epoch验证一次，可以改为2减少验证频率
        sync_batchnorm=True,
        callbacks=callbacks,
        gradient_clip_val=1.0,
        gradient_clip_algorithm="value",
        log_every_n_steps=5,  # 更频繁的日志记录
        # val_check_interval=1,  ##### 每10个interval验证一次
        accumulate_grad_batches=1,  # 梯度累积
        detect_anomaly=False,  # 关闭异常检测以提高性能
        enable_progress_bar=True,  # 禁用进度条以减少输出干扰
        
    )

    # 使用torch.compile加速
    if args.compile_model and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile for acceleration...")
        mymodel = torch.compile(mymodel)



     #----------------------从检查点恢复训练---------------
    keys_to_exclude = []
    if args.resume_from_checkpoint: #如果从检查点恢复
        checkpoint = torch.load(args.resume_from_checkpoint)
        state_dict = checkpoint['state_dict']

        # 过滤 state_dict，排除指定的键
        # target_model = mymodel
        filtered_state_dict = {}
        for k, v in state_dict.items():
            if k not in keys_to_exclude:
                filtered_state_dict[k] = v

        if args.compile_model and hasattr(mymodel, '_orig_mod'):
            target_model = mymodel._orig_mod
            print("Loading checkpoint into mymodel._orig_mod (due to torch.compile).")
        else:
            target_model = mymodel
            print("Loading checkpoint into mymodel.")

        missing_keys, unexpected_keys = target_model.load_state_dict(filtered_state_dict, strict=False)
        print("###############################################################")
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
        print("###############################################################")
        # 修复权重后继续运行
        print("开始训练...")
        trainer.fit(mymodel)
    else:#如果没有恢复
        print("开始训练...")
        trainer.fit(mymodel)
    #----------------------从检查点恢复训练---------------


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    default_config = os.path.join(CONFIG_PATH, "config", "unet.yaml")
    parser.add_argument('--config_filepath', default=default_config, help='Path to the default model config (unet.yaml)')
    parser.add_argument('--resume_from_checkpoint', default=None, help='Path to checkpoint for resuming training')
    parser.add_argument('--wandb_id', default=None, help='Wandb run ID to continue logging to the same run')
    parser.add_argument('--compile_model', action='store_true',
                        help='Use torch.compile to accelerate model training (requires PyTorch 2.0+).')
    # 🎯 新增：调试参数
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode with more verbose output')

    args = parser.parse_args()
    
    if args.debug:
        print("调试模式已启用")
        os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    
    # 调控中心---主函数运行
    main(args)
    print('训练完成！')
