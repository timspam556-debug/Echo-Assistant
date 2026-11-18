@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_orientation_experiment.py --data "%USERPROFILE%\Echo Ai\dataset\orientation_geometry_v3" --checkpoint "outputs/training/starting_points/class_confusion_orientation_bfa2b1d4.pt" --checkpoint-sha256 bfa2b1d4b219ee12003f3a4be3d52813943650d0734842b41a37d74cc658d7a9 --epochs 20 --threads 5 --batch-size 4 --train-segmentation --freeze-orientation --centres-weight 0.05 --class-confusion-multiplier 2 %*
if errorlevel 1 pause
