@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_temporal.py --data "%USERPROFILE%\Echo Ai\dataset\cardiacudc_temporal_v1" --checkpoint "outputs/training/starting_points/convlstm_source_b9576eba.pt" --checkpoint-sha256 b9576ebac172ae2fe48332d53e4b469785add27bbc8ffbbc105c7fbc181aaf9d --epochs 200 --threads 5 --batch-size 1 --hidden-channels 32 --class-confusion-multiplier 2 --sequence-length 5 %*
if errorlevel 1 pause
