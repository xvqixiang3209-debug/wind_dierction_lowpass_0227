param(
    [string]$Python = "C:\Users\1\.conda\envs\unet231\python.exe",
    [string]$Config = "config/unet.yaml",
    [string]$SaveDir = "logs\unet\manual_gpu",
    [int]$Epochs = -1,
    [int]$BatchSize = -1,
    [switch]$NoValidate,
    [switch]$Shuffle,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $Python)) {
    throw "Python not found: $Python"
}

$env:CUDA_PATH = ""
$env:PATH = (($env:PATH -split [IO.Path]::PathSeparator) |
    Where-Object { -not $_.ToLower().StartsWith("e:\cuda") }) -join [IO.Path]::PathSeparator

if (-not [IO.Path]::IsPathRooted($SaveDir)) {
    $SaveDir = Join-Path $PSScriptRoot $SaveDir
}

if ($BatchSize -gt 0) {
    $sourceConfig = $Config
    if (-not [IO.Path]::IsPathRooted($sourceConfig)) {
        $sourceConfig = Join-Path $PSScriptRoot $sourceConfig
    }
    if (-not (Test-Path -LiteralPath $sourceConfig)) {
        throw "Config not found: $sourceConfig"
    }

    $configDir = Join-Path $PSScriptRoot "logs\unet\a6000_batch_configs"
    New-Item -ItemType Directory -Force -Path $configDir | Out-Null

    $configText = Get-Content -LiteralPath $sourceConfig -Raw
    $updatedConfigText = [regex]::Replace(
        $configText,
        "(?m)^(\s*batch_size:\s*)\d+(\s*(?:#.*)?)$",
        "`${1}$BatchSize`${2}",
        1
    )
    if ($updatedConfigText -eq $configText) {
        throw "Could not find a batch_size entry in config: $sourceConfig"
    }

    $Config = Join-Path $configDir ("unet_bs{0}.yaml" -f $BatchSize)
    Set-Content -LiteralPath $Config -Value $updatedConfigText -Encoding UTF8
}

$argsList = @("train_manual_gpu.py", "--config", $Config, "--save-dir", $SaveDir)

if ($Epochs -ge 0) {
    $argsList += @("--epochs", [string]$Epochs)
}
if ($NoValidate) {
    $argsList += "--no-validate"
}
if ($Shuffle) {
    $argsList += "--shuffle"
}
if ($ExtraArgs) {
    $argsList += $ExtraArgs
}

& $Python @argsList
exit $LASTEXITCODE
