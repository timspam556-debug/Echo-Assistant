@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0..\.." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" scripts/training/train_orientation_experiment.py --data "%ECHO_DATA_ROOT%\orientation_geometry_v3" --checkpoint "outputs/training/starting_points/orientation_source_epoch20_34bc9fd2.pt" --checkpoint-sha256 34bc9fd2ed030b270140ce560a2f754be45c23f20f215f90009c529408df2a2b --epochs 20 --threads 5 --batch-size 4 %*
set "rc=%errorlevel%"
popd
exit /b %rc%
