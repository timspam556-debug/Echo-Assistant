# Rotation experiment

Starting checkpoint: outputs/training/starting_points/rotation_epoch33_0bcbaa98.pt
Source epoch 33, background FP pixel rate 0.028896314373929467, SHA256 0bcbaa989dc61b310e2256d32e2633abf9837508317452d3aacdf3ac8a20e235.

Run manually: scripts/training/run_rotation.cmd. No automatic training. Training-only 180 degree rotation, probability 0.5, applied jointly to raw image and mask before resizing; class IDs unchanged. Validation is fixed and unaugmented. No reflection or other new augmentation. Same learning rates and loss weights as previous experiment. New optimizer via --checkpoint; 20 epochs, separate output directory.

Best selection retains per-source Dice baseline guard, and additionally requires background FP pixel fraction <=0.03. Baseline preserved. This metric is measured on the nine empty holdout frames, not pixels outside individual chambers. Starting weights are local ignored data; launcher needs the snapshot.
