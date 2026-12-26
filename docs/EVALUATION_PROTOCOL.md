# Patient-level mask evaluation

The published checkpoints do not explicitly declare channel semantics or include the patient list used for training/selection. **Independent test-set status is unknown.** The historical Dice values in the model release are not directly comparable or clinical validation. No real patient-level results are calculated here.

This offline utility scores native-resolution prediction masks paired with reference masks. It does not load or run models, choose thresholds, train, or automatically assign anatomical labels. First confirm the class semantics and annotation completeness for each view. The dataset, patient list, mask files and intermediate outputs must remain private.

## Inputs

Supply a local JSON manifest alongside `.npy` masks (nonempty, two-dimensional integer values 0–4; no pickle). For example, with invented identifiers:

```json
{"rows": [
  {"patient_id":"demo-train", "split":"training"},
  {"patient_id":"demo-val", "split":"validation"},
  {"patient_id":"demo-test", "split":"test", "view":"synthetic", "frame_id":"frame-0",
   "annotated_classes":[1,2], "truth":"truth.npy", "prediction":"pred.npy"}
]}
```

All rows use explicit consistent private patient IDs, not video IDs if different videos can represent the same patient. The `view` field must be a generic category without identifying information. Training and validation rows record patients only; include complete lists for every model under comparison. Test rows specify only classes exhaustively annotated in that frame. Do not mark an unannotated class or frame as a negative example. Never treat numeric channel IDs as anatomical labels until verified.

```bash
python -m pip install numpy
python -B -m unittest discover -s scripts/evaluation -v
python -B scripts/evaluation/patient_dice.py /private/manifest.json --output /private/report.json
```

The report omits patient IDs and input paths, and reports counts, mean, population standard deviation and min/max across patient means by view and class. It refuses overlapping patient IDs in the provided splits, duplicate test frame keys, incompatible masks, inconsistent labels and absent annotations list. An overlap check on supplied IDs cannot prove the identity mapping or completeness of a historical checkpoint's training manifest. The report always records checkpoint training independence as unknown. Do not publish even aggregate results without reviewing possible disclosure risks, especially tiny groups.

## Scoring and comparison policy

Compute Dice per annotated class/frame as 2 × intersection / (reference pixels + prediction pixels). When only one mask is empty Dice = 0. When both are empty, exclude that frame/class from Dice and count the event separately. Ignore classes not annotated, not as negatives. Average valid frames within each patient, then give equal weight to all contributing patients for the same view/class. Counts and spread accompany the mean; a class with no contributing frames produces JSON null, not 1 or 0.

For U-Net, ConvLSTM and 3D U-Net, first verify all released checkpoints' class mappings and exact training/selection patient lists. Compare only identical test frames, preprocessing, resolution, permitted context and metric policy; keep temporal context within its source sequence. Record checkpoint SHA-256, input dimensions, temporal length/stride, CPU model and thread count. Separately time preprocessing and inference with fixed warmup and repetitions; do not time concurrently with other experiments. Select typical and weak patient examples by a declared ranking rule, not after inspecting outputs. Only approved non-identifying images may be shared. Until these inputs are available, comparison accuracy and latency remain unmeasured; historical validation results remain labeled as such. This tool is not a clinical metric implementation or proof of generalization.
