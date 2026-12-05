@echo off
REM Mini ANPR - start the dashboard. Extra args are passed through, e.g. run.bat --host 0.0.0.0 --port 8080
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run install.bat first. & exit /b 1)
start "" http://localhost:8000
.venv\Scripts\python.exe -m anpr %*
