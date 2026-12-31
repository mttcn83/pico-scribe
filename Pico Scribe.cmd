@echo off
setlocal
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
if exist "pico_scribe\_generated\studio_server.py" (
    "%PY%" -B -X utf8 -m pico_scribe
) else (
    "%PY%" -B -X utf8 runtime\studio_server.py
)
if errorlevel 1 pause
