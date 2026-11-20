# Causal CardiacUDC ConvLSTM experiment

## Run manually

From the Echo-Assistant repository in PowerShell:

```powershell
.\scripts\training\run_convlstm.cmd
```

This starts 20 epochs with current + 4 previous consecutive frames, batch 1, 5 CPU threads, hidden channels 32, temporal LR 0.001, class-confusion multiplier 2. Training was not started during preparation. Source is the last successful class-confusion best.pt (epoch 20), copied to outputs/training/starting_points/convlstm_source_b9576eba.pt with SHA256 b9576ebac172ae2fe48332d53e4b469785add27bbc8ffbbc105c7fbc181aaf9d. It includes the trained 0/180 orientation detector. The source weights are local ignored data, not in Git.

Initially the complete frame U-Net and orientation detector are frozen. Only the ConvLSTM and its residual projection train. The projection starts at zero, making the initial temporal predictions equal to the source single-frame model. All frames in a window get the same image-only orientation decision, based on the current frame. No annotation enters the model forward pass. State is reset for each window; it is not shared across patients, sequences or shuffled examples.

To finetune the U-Net as well, explicitly append --finetune-backbone (backbone LR defaults to 0.00001). This is a separate experiment, not the default.

## Prepared data

Folder: %USERPROFILE%/Echo Ai/dataset/cardiacudc_temporal_v1.
500 accepted targets: 400 training, 100 validation, across 102 original Site_G sequences. The 36 current accepted corrections replace their previous masks. Other accepted targets have training weight 0.85, corrected targets weight 1.0. Weighting multiplies per-example losses before averaging, so it also works with batch 1. Original native images and target masks are saved; every target image was checked against the exact source NIfTI frame, including transpose and frame index.

There are 3114 unique preprocessed context frames. Unannotated source frames are context ONLY, never assumed to have background masks. This first controlled experiment does not use all 2130 previously prepared masks or new sites with unverified patient identities. Existing conservative Site_G patient splits are retained across Site_G_100 and Site_G_20 aliases. Whole source volumes and target image hashes are checked for cross-split duplicates. Sources are the original multipart NIfTI archive; originals are unchanged.

Window t with length L uses max(0,t-L+1), ..., t. No future frame enters an example. At the start, frame 0 is repeated: 53 of the 500 targets have fewer than five real prior/current frames. There is no looping through the end of a video. Length is a frame count; frame rates/time durations are not standardized. Only the current target mask supervises the window.

Context cache contains up to 15 historical frames per target. Model input is per-frame minmax normalized, aspect-preserving bilinear resize/zero letterbox to 256, float32, cached once. This is about 0.82 GB for frame tensors plus native targets. Cache hashes, masks, selection and volume provenance are recorded. Further editor changes require preparing a new dataset snapshot.

## Controlled comparisons

```powershell
.\scripts\training\run_convlstm_single.cmd
.\scripts\training\run_convlstm.cmd --sequence-length 10
.\scripts\training\run_convlstm.cmd --sequence-length 15
```

Each launch starts from the SAME frozen source model with a fresh zero-projected ConvLSTM. Length 1 is a capacity/control experiment with the same temporal module but only the current image. Compare on the identical patient holdout. Do not run all variants simultaneously on the laptop.

Each validation also compares (1) actual causal context, (2) the current frame through the same U-Net without the residual temporal module, (3) the last frame repeated L times through the same trained temporal module. The displayed context gain is Dice(actual history) minus Dice(repeated last frame). A better Dice alone does not prove the model learned motion. Native-resolution logits are cropped/interpolated before argmax, matching the still-image pipeline. Detailed per-class metrics and corrected-only target metrics are in history.jsonl.

Best selection uses temporal mean foreground Dice, includes the starting model at epoch 0, and does not introduce a 3% background cap. This CardiacUDC-only protocol does not measure false positives on empty videos or guarantee temporal stability on unlabelled frames. It is not comparable directly to Dice on the previous 10-frame or mixed-source holdouts.

## Check without training

```powershell
.\scripts\training\run_convlstm.cmd --check-data
.\scripts\training\run_convlstm.cmd --sequence-length 10 --check-data
python scripts/training/test_temporal.py
```

The read-only check validates immutable files/groups, causal indices and native/current-frame alignment, and runs real forward passes. No optimizer steps or checkpoint writes occur. Unit tests cover recurrent history sensitivity/gradients, initial U-Net equivalence, reset behavior, repeated-frame controls, orientation, cache integrity and checkpoint handling.

## Save and resume

Runs go to outputs/training/temporal/<timestamp>. Files: best.pt, last.pt and epoch_005.pt etc every five epochs, config.json, selection.json, history.jsonl. The original weights are preserved. A new run from --checkpoint may use a temporal or ordinary source; --resume requires a temporal checkpoint, unchanged data/context/optimizer settings and sibling best.pt, and preserves the historical best.

```powershell
python scripts/training/train_temporal.py --data "C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_v1" --resume "FULL_PATH_TO_LAST.pt" --epochs 40 --threads 5
```

Here 40 is the final total epoch, not an extra 40.

## Inspect temporal results

Use `python echo_sequence_viewer.py` for causal video/NIfTI inference and direct multipart CardiacUDC browsing. Select a temporal checkpoint and a sequence; the GUI uses its configured history window and offers single/repeated-frame controls. See [viewer instructions](SEQUENCE_VIEWER.md). For an isolated still image, the adapter repeats the image to the configured window length through the complete trained temporal model and marks it as repeated-frame inference without motion history. Real video context is retained, and decoding errors never trigger an automatic repetition fallback. The main GUI and video annotation editor also support real causal windows.

The evaluator can export native masks and comparison images (source image, single-frame prediction, temporal prediction, supplied mask):

```powershell
python scripts/training/train_temporal.py --data "C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_v1" --checkpoint "FULL_PATH_TO_BEST.pt" --eval-only --export-dir "C:\Users\username\Documents\ChatGPT\ML\temporal_review" --threads 5
```

The export directory must be new. Pillow (already used by the dataset editor) is required only for PNG exports. The GUI and evaluator both consume a full causal window per prediction, resetting state between windows.

## Architecture reference

The temporal cell uses spatial input/state convolutions and LSTM gates, without peephole connections, as a compact ConvLSTM variant. The bottleneck residual and frozen-U-Net initialization are specific to this experiment. Original ConvLSTM paper: https://arxiv.org/abs/1506.04214. No superiority over the single-frame model is claimed before evaluation.


## Five frames with source-frame stride 2

Run a separate experiment from the previous experiment's best checkpoint (epoch 28):

```powershell
cd "C:\Users\username\Echo-Assistant"
.\scripts\training\run_convlstm_stride2.cmd
```

This uses `--sequence-length 5 --frame-stride 2`, sampling `[t-8,t-6,t-4,t-2,t]`, with frame 0 repeated at the start. Here stride 2 means every second source frame, leaving one unsampled frame between neighbours. The existing max-context-15 cache contains the required nine-frame span: no dataset rebuild or split changes are needed. Masks still belong to frame t.

This is 20 additional experiment epochs, numbered from 1, in a new output folder. It loads all learned weights from `outputs/training/temporal/20261119_100108_313216/best.pt`, starts a new optimizer, and retains the frozen backbone and existing loss settings. This is a warm-start interval experiment, not an independent comparison trained from the original source model. Original checkpoints remain unchanged.

`frame_stride` is saved in checkpoint config and inherited for evaluation, resuming and GUI inference. Old checkpoints default to stride 1. A resume cannot change stride: use `--checkpoint` to start an experiment with changed sampling. To resume this experiment later, pass its new `last.pt` with `--resume`; `--epochs` then denotes the final total epoch.

The training and validation datasets both use the chosen stride; single/repeated-frame controls remain unchanged. The console reports the length, stride and historical span. Cache validation rejects windows beyond prepared coverage or missing required indices.


## Five frames with source-frame stride 4

```powershell
cd "C:\Users\username\Echo-Assistant"
.\scripts\training\run_convlstm_stride4.cmd
```

This uses `[t-16,t-12,t-8,t-4,t]`, spanning 17 source-frame positions. It starts from the SAME epoch-28 checkpoint as the stride-2 launcher, with the same optimizer initialization, loss, frozen backbone, 20 experiment epochs and 400/100 target split. This isolates the sampling change instead of compounding it with the stride-2 trained weights. Results go to a new timestamped training folder. Starting a launcher is the user's action; preparing the cache does not train a model.

The separate cache is `C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_context17_v1`. Its native samples and CSV manifests are copied byte-for-byte from `cardiacudc_temporal_v1`, preserving mask revisions, quality weights and split membership. Existing cached frames are copied exactly. Only missing historical frames are read from original NIfTI volumes, checked against recorded volume hashes, and preprocessed. No labels are added or reassessed.

To reproduce preparation in a new output folder:

```powershell
python scripts/data/extend_temporal_context.py --data "C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_v1" --output "C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_context17_v1" --max-context 17 --threads 2
```

Preparation refuses an existing output folder and keeps `complete=false` on failure. `python scripts/data/test_extend_temporal_context.py` checks preservation of samples, splits, weights and cached pixels, causal padding and rejection of changed source volumes.

Stride 4 is an experiment, not evidence of improved motion use. Compare its true-history/repeated-frame difference and validation Dice to stride 2. A longer span may expose motion but may also make correspondence harder. Frame-0 padding still limits history near the start of each source sequence.

Verified prepared cache: 400 training / 100 validation targets, 102 source sequences, 3241 context frames (127 added). All 3114 existing cached frames and target manifest bytes were checked unchanged. A real stride-4 window including newly added history matched archive preprocessing, GUI inference and native evaluator output. No training steps were run.


## Compact hard-example experiment (120 + 40 training targets)

```powershell
cd "C:\Users\username\Echo-Assistant"
.\scripts\training\run_convlstm_hard.cmd
```

This launches joint U-Net + ConvLSTM fine-tuning for 20 experiment epochs, with the same window length 5, stride 4, loss, learning rates (`1e-4` temporal / `1e-5` U-Net) and 5 CPU threads. It starts from the exact mining checkpoint snapshot saved as `starting_point.pt` in `C:\Users\username\Echo Ai\dataset\cardiacudc_hard160_v1`. It does not resume an old optimizer or overwrite the original checkpoints. Preparation itself never runs training.

The new training manifest contains 120 hard targets and 40 ordinary targets. Hardness is `1 - per-frame macro Dice + 0.25 * foreground class-confusion rate`, ranked by the frozen snapshot's native-resolution predictions. Frame Dice uses the same foreground classes present in truth or any comparison prediction, excluding jointly absent classes. Ordinary targets are sampled reproducibly from the upper half of training-frame Dice values. Selection is disjoint, deduplicated by source pixel hash, with at most 4 targets per sequence and 8 per patient. Limits cover both groups together. Selection fails explicitly if quotas cannot be met.

Only the original 400 training targets are scored/ranked. The full 100-frame validation manifest, samples and context caches are copied unchanged. No validation forward passes inform selection. Existing patient/sequence/image leakage checks remain enabled. All selected native image/mask NPZ files and annotation weights remain unchanged; labels are neither repaired nor rejected. Training context caches are reduced to the exact causal indices needed by selected windows, preserving their existing float values. Other sampling lengths/strides may require the original full cache.

Artifacts in the new dataset:

- `training_scores.csv`: all 400 training-frame scores, class-confusion rates and comparison results.
- `selection.csv`: selected 160 rows with `hard` / `regular` membership and source indices.
- `report.json`: checkpoint hash/epoch, source manifest hashes, quotas, caps and selection summaries.
- `starting_point.pt`: byte-identical checkpoint snapshot used for mining and new training.

`context_gain` compares real history with repeated current-frame input. `history_effect` marks `helps` at >=+0.005, `hurts` at <=-0.005, otherwise `similar`. This threshold describes individual training examples, not statistical significance. The `single` comparison disables the temporal module of the same jointly trained network; it is not an independently optimized U-Net. These diagnostics do not change selection weights or the training loss. Per-frame ranking Dice is not the pooled validation Dice printed during training.

Reproduce in a NEW output folder:

```powershell
python scripts/data/prepare_hard_temporal.py --data "C:\Users\username\Echo Ai\dataset\cardiacudc_temporal_context17_v1" --checkpoint "outputs/training/temporal/20261119_192953_592723/best.pt" --output "C:\Users\username\Echo Ai\dataset\cardiacudc_hard160_v1" --hard 120 --regular 40 --threads 2
```

`python scripts/data/test_hard_temporal.py` checks deterministic balanced selection, duplicate rejection, absent-class scoring, validation preservation and that neither a validation sample nor an optimizer is used during mining. The builder verifies selected cached tensors, resized targets and annotation weights against the source after materialization, and validates both final splits before returning success.

Prepared result: 160 training / 100 validation targets, using the joint model from epoch 4. The context cache contains 1310 frames versus 3241 in the source. Of the selected hard examples, 33 meet the per-frame history-help threshold, 6 the harm threshold, and 81 are within ±0.005; ordinary examples: 5 help and 35 similar. These are training-only diagnostics, not validation improvements.


## Альтернативный исследовательский метод

Причинная 3D U-Net по временной оси реализована отдельно: [архитектура, контроли и запуск](UNET3D.md). Она использует те же окна и проверочные кадры, но заменяет LSTM полнообъёмными свёртками энкодера/декодера. Код и формат checkpoints ConvLSTM сохранены.
