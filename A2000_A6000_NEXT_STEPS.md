# 现在要做什么：A2000 环境迁移到 A6000 操作清单

目标：不改训练代码、不改模型、不改 batch size，先把 A2000 上能跑的 Windows 环境完整搬到 A6000，再判断是否需要对齐驱动。

## 当前已知结论

A2000 上看到的关键信息：

```text
GPU: NVIDIA RTX A2000 12GB
Driver Version: 595.71
Driver Model: WDDM
Python env: myplot
env path: D:\ProgramData\anaconda3\envs\myplot
Python: 3.9.24
torch: 2.7.1+cu118
torch_cuda: 11.8
cuDNN: 90100
lightning: 2.5.5
wandb: 0.22.2
```

A6000 之前失败时的关键信息：

```text
Driver Version: 572.83
torch: 2.3.1 + CUDA 11.8
```

所以现在优先做两件事：

1. 把 A2000 的 `myplot` 环境完整打包。
2. 在 A6000 上先用这个环境跑原始代码。

暂时不要先改 A6000 驱动。只有环境复制后仍然崩溃，再考虑把 A6000 驱动对齐到 A2000 的 `595.71`。

## 第 1 步：在 A2000 确认 torch 版本来源

你之前的输出里有一个矛盾：

```text
python -c 显示 torch 2.7.1+cu118
conda list 显示 torch 2.8.0
```

先在 A2000 的 `myplot` 环境里执行：

```powershell
conda activate myplot

python -c "import sys, torch, importlib.metadata as md; print('python_exe=', sys.executable); print('torch_version=', torch.__version__); print('torch_file=', torch.__file__); print('metadata_torch=', md.version('torch'))"

python -m pip show torch
python -m pip list | findstr /I "torch lightning wandb timm numpy"
where python
where pip
```

把这段输出保存下来。我们要确认训练实际用的是哪个 `torch`。

## 第 2 步：在 A2000 正确记录 PATH / CUDA_PATH

你之前用了 CMD 写法，PowerShell 没有展开变量：

```text
CUDA_PATH=%CUDA_PATH%
PATH=%PATH%
```

现在改用下面这组：

```powershell
conda activate myplot

echo CUDA_PATH=$env:CUDA_PATH
echo PATH=$env:PATH

($env:PATH -split ";") | Where-Object { $_ -match "cuda|nvidia|conda|anaconda" }

where nvidia-smi
where nvcc
```

如果 `where nvcc` 报找不到，不一定是问题，保留输出即可。

## 第 3 步：在 A2000 检查原配置路径是否存在

原始配置使用这些路径：

```text
/data02/Unet/wind_dierction_lowpass_0227
/data02/Unet/dataset
/data02/Unet/dataset_fixedmask/dataset_minmax.json
```

在 A2000 执行：

```powershell
conda activate myplot

python -c "from pathlib import Path; paths=['/data02/Unet/wind_dierction_lowpass_0227','/data02/Unet/dataset','/data02/Unet/dataset_fixedmask/dataset_minmax.json']; [print(p, '=>', Path(p).resolve(), 'exists=', Path(p).exists()) for p in paths]"
```

这一步非常重要。如果 A2000 上能跑，说明这些路径在它那里一定有某种方式能解析；A6000 也要一致。

## 第 4 步：在 A2000 生成训练烟测日志

进入 A2000 上能跑通的代码目录，执行：

```powershell
conda activate myplot
python -u train.py *> a2000_train_smoke.log
```

看到进入 `Training`，并至少完成第一个 train batch 后，可以手动停止。

需要保留这个文件：

```text
a2000_train_smoke.log
```

它用来证明 A2000 不是只安装成功，而是真的跑过原始训练流程。

## 第 5 步：在 A2000 完成 conda-pack 打包

你之前打包停在 60%，需要等它完整结束。

在 A2000 执行：

```powershell
conda activate myplot
conda pack -n myplot -o a2000_env.tar.gz
```

打包完成后检查文件：

```powershell
Get-Item a2000_env.tar.gz
Get-FileHash a2000_env.tar.gz
```

同时保留这两个环境描述文件：

```powershell
conda env export --no-builds > a2000_env_no_builds.yml
conda list --explicit > a2000_env_explicit.txt
```

如果再次遇到：

```text
EnvironmentNotWritableError
```

不用管 `conda install conda-pack` 这一步，因为你机器上已经能运行 `conda pack`。直接执行 `conda pack -n myplot -o a2000_env.tar.gz` 即可。

## 第 6 步：从 A2000 拿回这些文件

至少带回这 4 个：

```text
a2000_env.tar.gz
a2000_env_explicit.txt
a2000_env_no_builds.yml
a2000_train_smoke.log
```

最好再带回：

```text
第 1 步 torch 版本确认输出
第 2 步 PATH / CUDA_PATH 输出
第 3 步 /data02 路径检查输出
a2000_env.tar.gz 的 Get-FileHash 输出
```

## 第 7 步：在 A6000 解包 A2000 环境

把 `a2000_env.tar.gz` 放到 A6000 上，例如放到：

```text
D:\Unet\a2000_env.tar.gz
```

然后在 A6000 执行：

```powershell
mkdir C:\Users\1\.conda\envs\a2000_clone
tar -xzf D:\Unet\a2000_env.tar.gz -C C:\Users\1\.conda\envs\a2000_clone
C:\Users\1\.conda\envs\a2000_clone\Scripts\conda-unpack.exe
```

如果目标目录已存在，先换一个新名字，例如：

```text
C:\Users\1\.conda\envs\a2000_clone_2
```

不要覆盖旧环境。

## 第 8 步：在 A6000 做最小验证

先不要跑完整训练，先执行：

```powershell
C:\Users\1\.conda\envs\a2000_clone\python.exe -c "import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda); print(torch.backends.cudnn.version()); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

C:\Users\1\.conda\envs\a2000_clone\python.exe -m py_compile train.py models\model_highAware.py models\unet\cnn_highAware_windf.py
```

确认输出里必须有：

```text
torch 约等于 A2000 的版本
torch.version.cuda = 11.8
torch.cuda.is_available() = True
GPU = NVIDIA RTX A6000
```

## 第 9 步：在 A6000 跑原始训练烟测

在原代码目录执行：

```powershell
C:\Users\1\.conda\envs\a2000_clone\python.exe -u train.py *> a6000_train_smoke.log
```

观察是否通过：

```text
GPU available: True
Lightning model summary
Sanity Checking
进入 Training
完成第一个 train batch
```

如果能进入并完成第一个 train batch，说明环境迁移基本成功。

## 第 10 步：如果 A6000 仍然 CUDA 崩溃

如果仍然出现：

```text
illegal memory access
CUBLAS_STATUS_INTERNAL_ERROR
CUDNN_STATUS_EXECUTION_FAILED
```

再做驱动对齐。

A2000 可运行驱动是：

```text
595.71
```

A6000 当前失败驱动是：

```text
572.83
```

这时建议把 A6000 驱动升级或对齐到 `595.71` 同分支版本。驱动安装后必须重启，再重新执行第 8 步和第 9 步。

## 最终成功标准

满足以下条件，才算迁移成功：

- 使用原始 `train.py`
- 使用原始 `config/unet.yaml`
- `batch_size: 8` 不变
- 不加 A6000 workaround
- 通过 Lightning sanity check
- 进入 training
- 至少完成一个 forward、backward、optimizer step

如果这些都满足，再开始正式跑完整训练。
