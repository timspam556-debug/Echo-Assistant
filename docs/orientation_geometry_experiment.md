# Controlled orientation and chamber-centre experiments

Run manually in PowerShell from the repository: ./scripts/training/run_orientation_experiment.cmd
Default: train only the image-based 0/180 orientation classifier for 20 epochs, 5 CPU threads. Existing segmentation weights are frozen. No training is run during preparation. The CMD launcher avoids PowerShell execution-policy problems.

Source: outputs/training/multiclass/20261118_003104_750174/last.pt, epoch 20, background FP 2.8597%. Frozen local copy: outputs/training/starting_points/orientation_source_epoch20_34bc9fd2.pt, SHA256 34bc9fd2ed030b270140ce560a2f754be45c23f20f215f90009c529408df2a2b. Weights and datasets remain local, outside Git.

Data: %USERPROFILE%/Echo Ai/dataset/orientation_geometry_v3. 72 training frames (26 corrected, weight 1; 46 drafts, weight 0.85), 10 corrected holdout frames, 20 draft diagnostic frames, 9 background holdout frames. No empty masks in training. Five non-A4C frames excluded. Original source/patient split assignments preserved. Draft holdouts never select best.pt. Cross-video patient identity is unknown. This is a small reused experimental holdout, not an independent clinical test.

Orientation targets come from the relative positions of annotated ventricular and atrial centres, referenced to corrected TRAINING anchors. Images and masks remain in their original coordinates. Each training sample supplies both original and 180-degree inputs with known opposite orientation targets. Validation images are never rotated using their masks. The detector receives ONLY image tensors. Canonicalization at inference uses its prediction, and logits are transformed back to input coordinates. GUI inference automatically loads orientation_state_dict from these checkpoints. A 180-degree stress test applies a fixed known input transform and undoes it after inference; masks are used only for scoring and orientation target comparison. It does not cover arbitrary angles, mirror images, other views or prove recognition of valves.

Starting control and subsequent summaries show original-view Dice, 180-degree stress Dice, orientation accuracy, and background FP pixels. These are a different protocol from the earlier mixed-domain Dice. best.pt maximizes mean of the two Dice values minus 0.1 times background FP fraction, with NO hard 3% threshold. best_dice.pt independently preserves the highest mean Dice. last.pt each epoch, epoch_005.pt etc every five epochs; history.jsonl stores details and draft diagnostics every five epochs. Baseline epoch 0 is preserved if training does not improve selection.

Optional second experiment, launched separately from the SAME initial segmentation weights: ./scripts/training/run_centres_experiment.cmd. This additionally trains segmentation with weighted CE/Dice plus chamber-centre and relative-centre supervision (weight 0.05). Training-only canonicalization may use training orientation labels; inference never uses labels. This auxiliary task uses mask centroids, not valve landmarks, and gives no guarantee of anatomical validity. Compare this separately rather than attributing all changes to orientation.

Read-only checks: ./scripts/training/run_orientation_experiment.cmd --check-data
Tests: python scripts/training/test_orientation_experiment.py
Preparation: python scripts/data/prepare_orientation_mixed.py --review REVIEW_FOLDER --output NEW_FOLDER --background-source PREVIOUS_DATASET --draft-weight 0.85
The launchers use an immutable snapshot of data. Further edits in my_annotations_review require preparing a new snapshot.

## Chamber-class experiment update
run_centres_experiment.cmd now starts from the trained orientation experiment best.pt (epoch 1), stored as starting_points/class_confusion_orientation_bfa2b1d4.pt, and freezes its orientation head. It trains segmentation, centre supervision, and --class-confusion-multiplier 2. Draft weight remains 0.85.
The CE term decomposes as foreground/background presence plus conditional choice among chambers. For foreground targets, conditional chamber CE gets weight 2, while presence CE and background targets retain their original weights. The complete loss is not globally doubled: Dice, centres, perimeter and connectivity weights are unchanged. No argmax gate is used. Compare multiplier 1 and 2 from identical starting weights for an isolated test. No training is automatically started.

Isolated class-confusion run: ./scripts/training/run_class_confusion.cmd. Same learned orientation frozen, centre penalty 0, confusion multiplier 2. For its control use the same command with --class-confusion-multiplier 1; the last argument overrides the launcher default. Compare from the identical immutable starting weights and dataset.
