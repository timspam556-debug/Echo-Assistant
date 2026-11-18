@echo off
cd /d "%~dp0"
python echo_sequence_viewer.py %*
if errorlevel 1 pause
