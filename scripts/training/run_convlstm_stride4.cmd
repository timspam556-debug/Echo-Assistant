@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_temporal.py --data "%USERPROFILE%\Echo Ai\dataset\cardiacudc_temporal_context17_v1" --checkpoint "outputs/training/temporal/20261119_100108_313216/best.pt" --epochs 20 --threads 5 --batch-size 1 --hidden-channels 32 --class-confusion-multiplier 2 --sequence-length 5 --frame-stride 4 %*
if errorlevel 1 pause
