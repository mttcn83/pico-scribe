@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0files" || goto :missing
if not exist "uv.exe" goto :missing
if not exist "quickcheck\run.py" goto :missing
echo Pico Scribe v1.1.0-preview.1 benchmark for Windows x64
echo.
echo  1   CPU check       Three short clips. Works without an NVIDIA GPU.
echo  2   CUDA benchmark  Pico Scribe twice on the published 256 recordings.
echo  3   Compare five    Full GPU comparison. Allow 25 GB free and a long first download.
echo  Q   Quit
echo.
echo GPU tests require an NVIDIA GPU with compute capability 12.0.
echo First use downloads Python and model files into this folder. Allow 2 GB for 1 or 2.
echo No recording or results are uploaded. Close other GPU work before testing.
echo.
choice /c 123Q /n /m "Choose 1, 2, 3 or Q: "
if errorlevel 4 exit /b 0
if errorlevel 3 (set "TEST=compare") else if errorlevel 2 (set "TEST=cuda") else if errorlevel 1 (set "TEST=cpu") else exit /b 0
set "UV_PYTHON_INSTALL_DIR=%CD%\python"
set "UV_PYTHON_BIN_DIR=%CD%\bin"
set "UV_CACHE_DIR=%CD%\cache"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
echo.
if exist ".venv\Scripts\python.exe" goto :run
echo Preparing Python 3.12 in this folder...
".\uv.exe" --no-config venv --managed-python --python 3.12.16 .venv
if errorlevel 1 goto :failed
:run
".venv\Scripts\python.exe" -B -X utf8 -u -m quickcheck.run %TEST%
if errorlevel 1 goto :failed
echo.
pause
exit /b 0
:missing
echo Extract the entire benchmark ZIP first. Keep the files folder next to this launcher.
:failed
echo.
echo No complete score was issued. Check the message above and try again.
pause
exit /b 1
