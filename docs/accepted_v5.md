# Accepted archive v5
Input: scripts/echo_dataset_editor/echo_accepted.zip, SHA256 6ec6886c6c5fddcadd6999bd73326e61d16050fdd4ca5e037b20fad97c3952cd.
130 accepted samples only: 112 training, 14 CardiacUDC validation, 1 video validation, 3 background validation. 73 CardiacUDC, 21 video frames, 36 COVID background. No quality review of annotations. No exact duplicate images. Source patient/video groups recovered by canonical pixel hashes against prior frozen datasets and accepted video exports; previous split assignments retained. Provenance and archive hash stored with prepared dataset. Holdout is very small and does not establish generalization.

Dataset: %USERPROFILE%/Echo Ai/dataset/echo_accepted_v5.
Run manually in PowerShell: ./scripts/training/run_accepted_v5.ps1
Starting weights: original 5-class best epoch 24, not the previous adaptation experiment. New run directory, 10 epochs, CPU 5 threads, lr 1e-5, regularization weights .02.
Preparation tool requires --archive, --provenance (pixel-hash to original source row JSON), --output. This provenance index is local data, not included in Git. Dataset-local provenance.json can be used to rebuild this same accepted archive.

Simplified evaluation: echo_accepted_v6 combines 14 old and 1 video holdout into validation.csv (15 total). Training remains 112, background holdout 3. Run scripts/training/run_accepted.ps1. No separate video_validation.csv or video Dice. Model selection now weights combined segmentation Dice and background specificity equally.
