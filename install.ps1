param([switch]$WithModels, [switch]$DownloadSam)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Please install uv first: https://docs.astral.sh/uv/getting-started/installation/'
}
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    uv venv .venv --python python
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create virtual environment' }
}
if ($WithModels) {
    uv pip install --python .venv\Scripts\python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install GPU PyTorch' }
    uv pip install --python .venv\Scripts\python.exe -e '.[models,dev]'
} else {
    uv pip install --python .venv\Scripts\python.exe -e '.[dev]'
}
if ($LASTEXITCODE -ne 0) { throw 'Failed to install dependencies' }
if ($DownloadSam) {
    .venv\Scripts\python.exe tools\download_sam.py
    if ($LASTEXITCODE -ne 0) { throw 'Failed to download SAM model' }
}
Write-Output 'Ready. Open launch.cmd to start the workbench.'
