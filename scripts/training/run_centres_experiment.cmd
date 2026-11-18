@echo off
cd /d "%~dp0\..\.."
python scripts/training/train_orientation_experiment.py --data "%USERPROFILE%\Echo Ai\dataset\orientation_geometry_v3" --checkpoint "outputs/training/starting_points/orientation_source_epoch20_34bc9fd2.pt" --checkpoint-sha256 34bc9fd2ed030b270140ce560a2f754be45c23f20f215f90009c529408df2a2b --epochs 20 --threads 5 --batch-size 4 --train-segmentation --centres-weight 0.05 %*
if errorlevel 1 pause
