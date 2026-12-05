# Mini ANPR - start the dashboard.  Example: .\run.ps1 --host 0.0.0.0 --port 8080
Set-Location $PSScriptRoot
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { Write-Error "Run install.ps1 first."; exit 1 }
Start-Process "http://localhost:8000"
& $vpy -m anpr @args
