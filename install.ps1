# Mini ANPR - Windows PowerShell installer.  Usage:  .\install.ps1 [-Gpu]
param([switch]$Gpu)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
$pyArgs = if ($py -eq "py") { @("-3") } else { @() }
& $py @pyArgs -c "import sys; assert sys.version_info >= (3,9)"
if (-not (Test-Path .venv)) { & $py @pyArgs -m venv .venv }
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
if ($Gpu) { & $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 }
else      { & $vpy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu }
& $vpy -m pip install -r requirements.txt
& $vpy -m pip uninstall -y opencv-python opencv-python-headless 2>$null
& $vpy -m pip install opencv-python-headless
if (-not (Test-Path config.json)) { Copy-Item config.example.json config.json }
try { & $vpy scripts\download_models.py } catch { Write-Warning "Model download failed - models will be fetched on first start." }
Write-Host "`nDone. Start with .\run.ps1 and open http://localhost:8000"
