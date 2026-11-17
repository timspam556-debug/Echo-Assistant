@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_cardiacudc.py --data "%USERPROFILE%\Echo Ai\dataset\echo_accepted_v7" --checkpoint "outputs/training/starting_points/rotation_epoch33_0bcbaa98.pt" --epochs 20 --threads 5 --batch-size 4 --lr 0.00001 --head-lr 0.00001 --perimeter-weight 0.02 --connectivity-weight 0.02 --rotate180-prob 0.5 --background-fp-limit 0.03 --device cpu
if errorlevel 1 pause
