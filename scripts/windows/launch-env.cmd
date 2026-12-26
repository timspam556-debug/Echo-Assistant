@echo off
rem Caller owns SETLOCAL. No activation or installation is performed.
set "ECHO_LAUNCH_PY=python"
if exist "%~dp0..\..\.venv\Scripts\python.exe" set "ECHO_LAUNCH_PY=%~dp0..\..\.venv\Scripts\python.exe"
if not defined ECHO_DATA_ROOT set "ECHO_DATA_ROOT=%USERPROFILE%\Echo Ai\dataset"
exit /b 0
