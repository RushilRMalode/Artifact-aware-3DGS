
@echo off
setlocal

if "%~2"=="" (
    echo Usage: view_3dgs.bat VIDEO BRANCH
    exit /b 1
)

set "VIDEO=%~1"
set "BRANCH=%~2"

echo.
echo Opening 3DGS viewer: %VIDEO% / %BRANCH%
echo Open http://localhost:6006 in your browser
echo Press Ctrl+C to stop viewing this model.
echo.

wsl bash -lc "source ~/nerf_env/bin/activate && export CC=/usr/bin/gcc-12 CXX=/usr/bin/g++-12 PYTHONPATH=$HOME/gsplat_source/examples:$PYTHONPATH MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.6 && cd /mnt/c/Users/Legion/Desktop/ECE285/ECE_253/reconstruction_tool && nerfbaselines viewer --checkpoint runs/%VIDEO%/%BRANCH%/05_3dgs/checkpoint-7000 --data runs/%VIDEO%/%BRANCH%/04_colmap --backend python --port 6006"
