@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0." || exit /b 1
call "..\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" live_dataset.py %*
set "rc=%errorlevel%"
popd
exit /b %rc%
