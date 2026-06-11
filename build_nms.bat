@echo off
REM Build the LaneATT NMS CUDA extension for RTX 5060 (Blackwell).
REM Uses MSVC from VS Build Tools 2022 + CUDA 12.4 (same major as torch's CUDA 12.8).
REM Arch 9.0+PTX: nvcc 12.4 can't emit sm_120, so we ship PTX and let the driver JIT to Blackwell at runtime.

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "CUDA_PATH=%CUDA_HOME%"
set "PATH=%CUDA_HOME%\bin;%PATH%"
set "TORCH_CUDA_ARCH_LIST=9.0+PTX"
set "DISTUTILS_USE_SDK=1"

cd /d "e:\Programming\Python\Project\AI\CV\Detection\LaneDetection\LaneATT"
".venv\Scripts\python.exe" -m pip install --no-build-isolation --no-deps --force-reinstall ".\lib\nms"
