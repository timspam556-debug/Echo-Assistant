@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" scripts/training/train_temporal.py --data "%ECHO_DATA_ROOT%\cardiacudc_hard160_v1" --checkpoint "%ECHO_DATA_ROOT%\cardiacudc_hard160_v1\starting_point.pt" --epochs 20 --threads 5 --batch-size 1 --sequence-length 5 --frame-stride 4 --finetune-backbone --lr 0.0001 --backbone-lr 0.00001 --class-confusion-multiplier 2 %*
set "rc=%errorlevel%"
popd
exit /b %rc%
