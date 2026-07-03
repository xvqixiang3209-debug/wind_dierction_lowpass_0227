# A2000 文件检查结果与下一步操作

这份文档基于你已经带回来的文件：

```text
H:\a2000_env.tar.gz
H:\a2000_env_explicit.txt
H:\a2000_env_no_builds.yml
```

以及你补充的 A2000 输出。

## 1. 现在最关键的发现

A2000 上实际运行时导入的是：

```text
python_exe = D:\ProgramData\anaconda3\envs\myplot\python.exe
torch_version = 2.7.1+cu118
torch_file = C:\Users\Admin\AppData\Roaming\Python\Python39\site-packages\torch\__init__.py
metadata_torch = 2.7.1+cu118
```

这说明：A2000 的 `myplot` 环境虽然被激活了，但真正用到的 `torch 2.7.1+cu118` 不在 conda 环境目录里，而在用户目录：

```text
C:\Users\Admin\AppData\Roaming\Python\Python39\site-packages
```

而 `a2000_env.tar.gz` 是从这个目录打包的：

```text
D:\ProgramData\anaconda3\envs\myplot
```

我检查了压缩包，里面包含的是：

```text
Lib/site-packages/torch-2.8.0.dist-info/METADATA
```

所以当前这个 `a2000_env.tar.gz` 并没有完整包含 A2000 实际运行时用到的 `torch 2.7.1+cu118`。

这不是坏消息，但它意味着：不能直接认为解包后就是 A2000 的真实运行环境。解包后必须先修正 torch。

## 2. 另一个重要发现：A2000 路径和当前原配置不一致

A2000 上检查 `/data02/...` 的结果是：

```text
/data02/Unet/wind_dierction_lowpass_0227 => C:\data02\Unet\wind_dierction_lowpass_0227 exists= False
/data02/Unet/dataset => C:\data02\Unet\dataset exists= False
/data02/Unet/dataset_fixedmask/dataset_minmax.json => C:\data02\Unet\dataset_fixedmask\dataset_minmax.json exists= False
```

这说明 A2000 能跑的那份代码或配置，和现在恢复出来的 `原配置.zip` 不是完全同一套路径。

如果 A6000 继续使用原始配置里的：

```text
/data02/Unet/wind_dierction_lowpass_0227
/data02/Unet/dataset
/data02/Unet/dataset_fixedmask/dataset_minmax.json
```

在 Windows 上实际会解析成：

```text
C:\data02\Unet\...
```

所以要么创建对应路径映射，要么只做路径配置修改。为了“不改训练逻辑”，推荐优先创建路径映射。

## 3. 现在不要做什么

暂时不要先改 A6000 驱动。

原因：

- 现在还没验证 `torch 2.7.1+cu118` 在 A6000 上的表现。
- 当前 `a2000_env.tar.gz` 需要先修 torch。
- A6000 驱动对齐到 `595.71` 应该放在环境修正后仍然 CUDA 崩溃的情况下。

## 4. 现在应该做什么：A6000 上的推荐顺序

### 第一步：解包 A2000 环境到 A6000

在 A6000 上执行：

```powershell
mkdir C:\Users\1\.conda\envs\a2000_clone
tar -xzf H:\a2000_env.tar.gz -C C:\Users\1\.conda\envs\a2000_clone
C:\Users\1\.conda\envs\a2000_clone\Scripts\conda-unpack.exe
```

如果 `a2000_clone` 已存在，换一个新名字：

```text
C:\Users\1\.conda\envs\a2000_clone_2
```

不要覆盖旧环境。

### 第二步：检查解包后的 torch

执行：

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\1\.conda\envs\a2000_clone\python.exe -c "import sys, torch; print('python=', sys.executable); print('torch=', torch.__version__); print('torch_file=', torch.__file__); print('cuda=', torch.version.cuda); print('cudnn=', torch.backends.cudnn.version()); print('cuda_available=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0))"
```

这里大概率会看到 `torch 2.8.0`，因为压缩包里就是这个。

如果不是：

```text
torch 2.7.1+cu118
cuda 11.8
```

就继续第三步。

### 第三步：在 A6000 的解包环境里安装 A2000 实际使用的 torch

执行：

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\1\.conda\envs\a2000_clone\python.exe -m pip install --force-reinstall --no-cache-dir torch==2.7.1+cu118 torchvision==0.22.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118
```

安装后再次确认：

```powershell
$env:PYTHONNOUSERSITE = "1"
C:\Users\1\.conda\envs\a2000_clone\python.exe -c "import sys, torch; print('python=', sys.executable); print('torch=', torch.__version__); print('torch_file=', torch.__file__); print('cuda=', torch.version.cuda); print('cudnn=', torch.backends.cudnn.version()); print('cuda_available=', torch.cuda.is_available()); print('gpu=', torch.cuda.get_device_name(0))"
```

目标输出应该类似：

```text
torch=2.7.1+cu118
cuda=11.8
cuda_available=True
gpu=NVIDIA RTX A6000
```

注意：不要依赖 A6000 的用户目录 site-packages。用 `$env:PYTHONNOUSERSITE = "1"` 是为了避免再次出现“conda 环境里一个 torch，用户目录里另一个 torch”的情况。

### 第四步：处理原配置的 `/data02` 路径

当前 A6000 上已有：

```text
D:\Unet\dataset
D:\Unet\wind_dierction_lowpass_0227
```

但没有：

```text
D:\Unet\dataset_fixedmask
```

原配置里的 `/data02/...` 在 Windows 会解析到 `C:\data02\...`。

推荐创建路径映射，让原配置不用改：

```powershell
mkdir C:\data02\Unet
New-Item -ItemType Junction -Path C:\data02\Unet\wind_dierction_lowpass_0227 -Target D:\Unet\wind_dierction_lowpass_0227
New-Item -ItemType Junction -Path C:\data02\Unet\dataset -Target D:\Unet\dataset
```

然后确认 `dataset_minmax.json` 在哪里。如果当前确实没有：

```text
D:\Unet\dataset_fixedmask\dataset_minmax.json
```

有两个选择：

1. 从 A2000 或原服务器把 `dataset_fixedmask\dataset_minmax.json` 拷过来。
2. 只做路径配置修改，把 `stats_path` 改成空字符串 `""`，这会跳过反归一化统计文件读取。

第二种是路径/数据文件配置问题，不改模型算法，但它会影响是否使用外部统计文件。优先推荐把 `dataset_minmax.json` 拷过来。

### 第五步：做代码语法检查

在项目目录：

```powershell
cd D:\Unet\wind_dierction_lowpass_0227
$env:PYTHONNOUSERSITE = "1"
C:\Users\1\.conda\envs\a2000_clone\python.exe -m py_compile train.py models\model_highAware.py models\unet\cnn_highAware_windf.py
```

### 第六步：跑 A6000 烟测

```powershell
cd D:\Unet\wind_dierction_lowpass_0227
$env:PYTHONNOUSERSITE = "1"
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

如果能完成第一个 train batch，就说明 A2000 环境迁移方向有效。

## 5. 如果仍然 CUDA 崩溃

如果修正到 `torch 2.7.1+cu118` 后，A6000 仍然报：

```text
illegal memory access
CUBLAS_STATUS_INTERNAL_ERROR
CUDNN_STATUS_EXECUTION_FAILED
```

再考虑驱动。

A2000 可运行驱动：

```text
595.71
```

A6000 当前失败驱动：

```text
572.83
```

这时建议把 A6000 驱动升级到 `595.71` 或同分支版本，重启后重新执行 torch 检查和训练烟测。

## 6. 一句话结论

现在不要直接拿 `a2000_env.tar.gz` 当作完整可运行环境。

正确路线是：

```text
解包 a2000_env.tar.gz
-> 禁用用户 site-packages
-> 把解包环境里的 torch 修正到 2.7.1+cu118
-> 创建 /data02 路径映射或补齐 dataset_minmax.json
-> 用原始 train.py 做 A6000 烟测
-> 若仍崩，再对齐驱动到 595.71
```
