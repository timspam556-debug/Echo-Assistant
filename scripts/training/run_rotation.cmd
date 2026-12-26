@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" scripts/training/train_cardiacudc.py --data "%ECHO_DATA_ROOT%\echo_accepted_v7" --checkpoint "outputs/training/starting_points/rotation_epoch33_0bcbaa98.pt" --epochs 20 --threads 5 --batch-size 4 --lr 0.00001 --head-lr 0.00001 --perimeter-weight 0.02 --connectivity-weight 0.02 --rotate180-prob 0.5 --background-fp-limit 0.03 --device cpu %*
set "rc=%errorlevel%"
popd
exit /b %rc%
