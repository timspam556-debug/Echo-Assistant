# Training evaluation v2
The multiclass trainer evaluates validation.csv and, when present, video_validation.csv and background_validation.csv separately. Background holdout must contain only zero masks. Logs in history.jsonl include per-domain Dice and false-positive pixel/frame rates. An empty class with no predictions has Dice 1.

Best checkpoint selection: equal mean of available foreground domain mean Dice and background specificity, where specificity = 1 - (false-positive frame rate + false-positive pixel rate)/2. This heuristic must be reviewed on representative holdouts; three video frames are not a robust benchmark.

The starting model is evaluated and saved at epoch 0. Resume loads and reevaluates sibling best.pt rather than treating last.pt as the historical best. Resume requires matching selections including all holdouts. Older experiments with connectivity loss must use --checkpoint because the loss changed.

Connectivity remains an experimental surrogate: for each annotated connected region split into multiple predicted pieces, it adds cross entropy on missing target pixels. It also suppresses extra islands outside truth. It does not guarantee anatomical validity or detect every form of topological error. Perimeter penalty is unchanged.

Regression tests: python scripts/training/test_training_review.py
No training is performed by --check-data.
