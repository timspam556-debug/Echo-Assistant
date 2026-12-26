@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" scripts/training/train_temporal.py --data "%ECHO_DATA_ROOT%\cardiacudc_temporal_v1" --checkpoint "outputs/training/starting_points/convlstm_source_b9576eba.pt" --checkpoint-sha256 b9576ebac172ae2fe48332d53e4b469785add27bbc8ffbbc105c7fbc181aaf9d --epochs 200 --threads 5 --batch-size 1 --hidden-channels 32 --class-confusion-multiplier 2 --sequence-length 5 %*
set "rc=%errorlevel%"
popd
exit /b %rc%
