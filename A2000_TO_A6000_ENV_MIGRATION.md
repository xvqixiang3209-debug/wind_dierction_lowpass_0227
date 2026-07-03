# A2000 到 A6000 环境迁移准备清单

目标：在不修改训练代码、模型结构、batch size、loss、优化器和训练逻辑的前提下，把 A2000 上已经能跑通的 Windows 环境尽量完整复刻到 A6000。

## 1. 先在 A2000 记录“可运行环境指纹”

在 A2000 上进入能跑通代码的 conda 环境，然后执行：

```powershell
nvidia-smi

python -c "import sys, torch; print('python', sys.version); print('torch', torch.__version__); print('torch_cuda', torch.version.cuda); print('cudnn', torch.backends.cudnn.version()); print('cuda_available', torch.cuda.is_available()); print('gpu', torch.cuda.get_device_name(0)); print('cudnn_enabled', torch.backends.cudnn.enabled)"

conda info
conda list
conda env export --no-builds > a2000_env_no_builds.yml
conda list --explicit > a2000_env_explicit.txt

echo CUDA_PATH=%CUDA_PATH%
echo PATH=%PATH%
```

同时记录：

- Windows 版本
- NVIDIA Driver 版本，也就是 `nvidia-smi` 里的 `Driver Version`
- A2000 上运行训练的命令
- 训练时用的代码目录
- 数据集目录是否真的存在：`/data02/Unet/dataset` 和 `/data02/Unet/dataset_fixedmask/dataset_minmax.json`

## 2. A6000 这边需要对齐的东西

优先级从高到低：

1. NVIDIA 驱动版本  
   conda 环境不会包含显卡驱动。如果 A2000 能跑、A6000 不能跑，驱动版本必须重点对齐。

2. PyTorch / CUDA runtime / cuDNN 版本  
   以 A2000 上 `torch.__version__`、`torch.version.cuda`、`torch.backends.cudnn.version()` 为准。

3. Python 版本和 conda 包  
   以 `a2000_env_explicit.txt` 或完整复制后的 conda 环境为准。

4. PATH / CUDA_PATH  
   A6000 之前 PATH 里有 `E:\cuda` 残留，容易造成 CUDA DLL 版本错配。迁移前要确认 A6000 启动训练时不要混入旧 CUDA toolkit。

5. 数据路径  
   当前代码已经恢复原配置，路径是：

```text
/data02/Unet/wind_dierction_lowpass_0227
/data02/Unet/dataset
/data02/Unet/dataset_fixedmask/dataset_minmax.json
```

Windows 下也要保证这些路径能被 Python 找到；如果 A2000 是靠同名目录、盘符映射、WSL 风格路径或软链接跑通，A6000 也要一致。

## 3. 推荐迁移方式

优先推荐 `conda-pack`，比直接复制 env 文件夹更稳，因为 Windows conda 环境里有不少绝对路径。

在 A2000：

```powershell
conda activate <A2000能跑通的环境名>
conda install -c conda-forge conda-pack
conda pack -n <A2000能跑通的环境名> -o a2000_env.tar.gz
```

把 `a2000_env.tar.gz` 拷到 A6000。

在 A6000：

```powershell
mkdir C:\Users\1\.conda\envs\a2000_clone
tar -xzf a2000_env.tar.gz -C C:\Users\1\.conda\envs\a2000_clone
C:\Users\1\.conda\envs\a2000_clone\Scripts\conda-unpack.exe
```

如果 `conda-pack` 不方便，再用 `a2000_env_explicit.txt` 重建环境；但这通常需要联网或本地 conda 包缓存。

## 4. A6000 迁移后先做小验证

先不要直接跑 300 epoch。按顺序执行：

```powershell
C:\Users\1\.conda\envs\a2000_clone\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.get_device_name(0))"

C:\Users\1\.conda\envs\a2000_clone\python.exe -m py_compile train.py models\model_highAware.py models\unet\cnn_highAware_windf.py

C:\Users\1\.conda\envs\a2000_clone\python.exe train.py
```

第一次训练建议临时只跑很短时间观察是否进入第一个 train step。如果需要临时验证 1 epoch，改完后记得恢复 `config/unet.yaml` 的 `epochs: 300`。

## 5. 如果迁移后仍然崩溃

按这个顺序排查：

1. 对比 A2000 和 A6000 的 `nvidia-smi` 输出，尤其是 Driver Version。
2. 对比两边的 `torch / CUDA / cuDNN` 输出。
3. 检查 A6000 的 `PATH` 是否还有 `E:\cuda` 或其他旧 CUDA 路径。
4. 检查 A6000 是否是 WDDM 显示模式；如果 A2000 能跑但 A6000 仍崩，可能需要对齐驱动，或考虑 TCC/headless/降低 Windows TDR 影响。
5. 确认没有后台 Python 进程占用 GPU：

```powershell
nvidia-smi
Get-Process | Where-Object { $_.ProcessName -like "*python*" }
```

## 6. 成功标准

满足以下条件才算环境迁移成功：

- 原始 `train.py` 不加 A6000 workaround
- 原始 `config/unet.yaml` 保持 `batch_size: 8`
- 能通过 Lightning sanity check
- 能进入第一个 training step
- 至少完成一次 forward、backward、optimizer step

如果 A2000 的环境完整复制后满足这些条件，再跑完整训练。

## 7. 建议补充采集项

如果 A2000 已经确认能跑通，除了上面的基础信息，最好再补充这些内容。它们能帮助判断 A6000 到底差在 conda 环境、驱动、PATH，还是 Windows 图形驱动模式。

### 7.1 一键保存 A2000 环境指纹

在 A2000 的可运行 conda 环境里执行：

```powershell
$out = "a2000_fingerprint_$(Get-Date -Format yyyyMMdd_HHmmss).txt"

"===== nvidia-smi =====" | Tee-Object -FilePath $out
nvidia-smi | Tee-Object -FilePath $out -Append

"===== nvidia-smi -q driver/model =====" | Tee-Object -FilePath $out -Append
nvidia-smi -q | Select-String -Pattern "Driver Version|CUDA Version|Driver Model|Display Mode|TCC|WDDM" | Tee-Object -FilePath $out -Append

"===== python / torch / cudnn =====" | Tee-Object -FilePath $out -Append
python -c "import sys, torch; print('python_exe', sys.executable); print('python', sys.version); print('torch', torch.__version__); print('torch_file', torch.__file__); print('torch_cuda', torch.version.cuda); print('cudnn', torch.backends.cudnn.version()); print('cuda_available', torch.cuda.is_available()); print('gpu_count', torch.cuda.device_count()); print('gpu0', torch.cuda.get_device_name(0)); print('cudnn_enabled', torch.backends.cudnn.enabled); print('matmul_tf32', torch.backends.cuda.matmul.allow_tf32); print('cudnn_tf32', torch.backends.cudnn.allow_tf32)" | Tee-Object -FilePath $out -Append

"===== key python packages =====" | Tee-Object -FilePath $out -Append
python -m pip show torch torchvision torchaudio lightning pytorch-lightning wandb timm xarray netCDF4 h5py numpy scipy pandas pyyaml | Tee-Object -FilePath $out -Append

"===== conda =====" | Tee-Object -FilePath $out -Append
conda info | Tee-Object -FilePath $out -Append
conda list | Tee-Object -FilePath $out -Append

"===== path commands =====" | Tee-Object -FilePath $out -Append
where python | Tee-Object -FilePath $out -Append
where conda | Tee-Object -FilePath $out -Append
where nvidia-smi | Tee-Object -FilePath $out -Append
where nvcc | Tee-Object -FilePath $out -Append

"===== env vars =====" | Tee-Object -FilePath $out -Append
"CUDA_PATH=$env:CUDA_PATH" | Tee-Object -FilePath $out -Append
"PATH entries containing cuda/nvidia/conda:" | Tee-Object -FilePath $out -Append
($env:PATH -split ";") | Where-Object { $_ -match "cuda|nvidia|conda|anaconda" } | Tee-Object -FilePath $out -Append

"===== TDR registry =====" | Tee-Object -FilePath $out -Append
reg query HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers /v TdrDelay | Tee-Object -FilePath $out -Append
reg query HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers /v TdrDdiDelay | Tee-Object -FilePath $out -Append
```

如果 `where nvcc` 或 TDR 两条 `reg query` 报找不到，不一定是问题，把报错也保留下来即可。

### 7.2 确认原配置里的 Linux 风格路径在 Windows 上如何解析

当前原配置使用：

```text
/data02/Unet/wind_dierction_lowpass_0227
/data02/Unet/dataset
/data02/Unet/dataset_fixedmask/dataset_minmax.json
```

在 A2000 和 A6000 都执行：

```powershell
python -c "from pathlib import Path; paths=['/data02/Unet/wind_dierction_lowpass_0227','/data02/Unet/dataset','/data02/Unet/dataset_fixedmask/dataset_minmax.json']; [print(p, '=>', Path(p).resolve(), 'exists=', Path(p).exists()) for p in paths]"
```

两边解析出来的实际 Windows 路径要一致，至少数据集和 `dataset_minmax.json` 必须存在。否则即使环境一致，也会在读取数据或反归一化时出问题。

### 7.3 保存 A2000 成功烟测日志

只说“能跑”还不够，最好保留一段能证明它经过关键阶段的日志：

```powershell
python -u train.py *> a2000_train_smoke.log
```

看到这些信息后就可以手动停止：

- `GPU available: True`
- Lightning model summary
- `Sanity Checking` 通过
- 进入第一个 `Training`
- 至少完成第一个 train batch

保留 `a2000_train_smoke.log`，明天和 A6000 的失败日志逐行对比最有用。

### 7.4 迁移包本身也要留版本

如果用 `conda-pack`，同时保存：

```powershell
conda-pack --version
conda list --explicit > a2000_env_explicit.txt
conda env export --no-builds > a2000_env_no_builds.yml
```

`a2000_env.tar.gz` 是迁移用的包，`a2000_env_explicit.txt` 和 `a2000_env_no_builds.yml` 是追溯和重建用的证据。
