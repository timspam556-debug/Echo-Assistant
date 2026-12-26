@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" scripts/training/train_temporal.py --data "%ECHO_DATA_ROOT%\cardiacudc_temporal_context17_v1" --checkpoint "outputs/training/temporal/20261119_100108_313216/best.pt" --epochs 20 --threads 5 --batch-size 1 --hidden-channels 32 --class-confusion-multiplier 2 --sequence-length 5 --frame-stride 4 %*
set "rc=%errorlevel%"
popd
exit /b %rc%
