@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_temporal.py --data "%USERPROFILE%\Echo Ai\dataset\cardiacudc_hard160_v1" --checkpoint "%USERPROFILE%\Echo Ai\dataset\cardiacudc_hard160_v1\starting_point.pt" --epochs 20 --threads 5 --batch-size 1 --sequence-length 5 --frame-stride 4 --finetune-backbone --lr 0.0001 --backbone-lr 0.00001 --class-confusion-multiplier 2 %*
if errorlevel 1 pause
