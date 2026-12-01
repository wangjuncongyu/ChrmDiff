@echo off
setlocal
rem ============================================================
rem ChrmDiff training launcher
rem ------------------------------------------------------------
rem Double-click this file, or run it from a command prompt.
rem To use a specific Python interpreter, set CHRM_PYTHON first:
rem   set CHRM_PYTHON=C:\ProgramData\Anaconda3\envs\your_env\python.exe
rem ============================================================

cd /d "%~dp0"

set "PYTHON=python"
if defined CHRM_PYTHON set "PYTHON=%CHRM_PYTHON%"

echo ============================================================
echo  ChrmDiff training
rem change to your data root path
echo  Data roots:
echo    W:\chrm_ddim\multicenters\renji\normal_train_set
echo  Interpreter: %PYTHON%
echo ============================================================
echo.

rem change to your data root path
"%PYTHON%" train.py ^
  --img-roots "W:\chrm_ddim\multicenters\renji\normal_train_set" ^
  --checkpoint "checkpoints/chrm_diff/final.pth" ^
  --output-dir "checkpoints/chrm_diff" ^
  --preview-mask-dir "W:\chrm_ddim\test_diff_masks" ^
  --epochs 500 ^
  --subset-size 36000 ^
  --batch-size 36 ^
  --num-counterfactual-labels 12 ^
  --ema-alpha 0.0 ^
  --num-workers 8

set "EXIT_CODE=%ERRORLEVEL%"
echo.
echo Training process exited with code %EXIT_CODE%.
pause
endlocal & exit /b %EXIT_CODE%
