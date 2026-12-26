@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0." || exit /b 1
call "scripts\windows\launch-env.cmd" || (popd & exit /b 1)
"%ECHO_LAUNCH_PY%" echo_sequence_viewer.py %*
set "rc=%errorlevel%"
popd
exit /b %rc%
