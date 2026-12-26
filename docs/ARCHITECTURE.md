# Implemented architecture

This document describes the desktop research prototype, not the historical service architecture proposed in [PIPELINE.md](PIPELINE.md).

## Runtime data flow

1. A local media reader decodes images or sequences and exposes frames and available calibration.
2. Model-specific preprocessing prepares input for a compatible user-supplied PyTorch checkpoint. Frame-based U-Net and temporal ConvLSTM / causal 3D U-Net are supported.
3. Predicted masks are mapped to source image coordinates. Class labels follow checkpoint semantics rather than inferred anatomical names.
4. The workbench displays overlays and permits manual corrections with undo/redo.
5. Measurements and quality indicators consume the working masks. Calibration determines whether spatial measurements can be expressed in physical units.
6. Session persistence records source identity and mask artifacts. Batch processing creates a separate work session.
7. Reports and video overlays are exported locally.

## Quality indicators

Adjacent compatible masks are compared using intersection over union, relative area change and centroid displacement. Connected-component fragmentation is also reported. Missing or incompatible frames interrupt comparisons. These signals are heuristic, not validated clinical error detectors.

Model uncertainty visualization uses one minus predicted-class confidence. It is not a calibrated probability of error and does not change when a human edits a mask.

## Validation

Run `python scripts/review/run_regression.py` from the repository root. The Linux CPU CI workflow exercises the supported headless regression suite. Historical synthetic integration tests cover all three model architectures and a video-to-report workflow. They do not establish clinical segmentation accuracy.

See [feature details](FEATURES_RU.md) and [historical integration report](CLOUD_VALIDATION_RU.md).

## Scope and reproducibility

Weights and datasets are not bundled. Only trusted compatible checkpoints should be loaded. Windows CLI and offscreen startup of both GUI entry points were checked on release source revision `72787e8`; a fresh Windows installation, visible GUI behavior, real-data performance and clinical validity require separate verification. EF, volume estimation, automatic phase selection and production PACS integration are not part of the verified implementation. No automatic anonymization is provided; do not redistribute patient data or derived artifacts without authorization.
