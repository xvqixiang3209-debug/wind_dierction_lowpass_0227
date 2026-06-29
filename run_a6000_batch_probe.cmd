@echo off
set CUDA_PATH=
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$env:PATH=(($env:PATH -split ';') | Where-Object { -not $_.ToLower().StartsWith('e:\cuda') }) -join ';'; & 'C:\Users\1\.conda\envs\unet231\python.exe' '%~dp0a6000_batch_probe.py' %*"
