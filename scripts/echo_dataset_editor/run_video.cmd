@echo off
cd /d "%~dp0"
python video_main.py
if errorlevel 1 pause
