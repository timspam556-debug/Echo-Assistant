# Echo Assistant

**Local computer vision workbench for echocardiography research.**

Echo Assistant brings ultrasound video viewing, PyTorch segmentation, interactive mask correction, temporal quality review and reporting together in a desktop application. The project explores how frame-based and temporal segmentation models can be integrated into a reproducible human-in-the-loop workflow.

> Research prototype only. Not a medical device or a diagnostic tool. Clinical performance and the reliability of measurements have not been established.

[Русская документация](README.ru.md) · [Implemented architecture](docs/ARCHITECTURE.md) · [Historical validation](docs/CLOUD_VALIDATION_RU.md)

## Capabilities

| Component | Implementation |
| --- | --- |
| Media viewer | Images, common video formats, NPZ, 2D/3D NIfTI and DICOM (compressed DICOM may require additional decoders). |
| Inference | U-Net, ConvLSTM and causal 3D U-Net; single-frame and range processing with compatible checkpoints. |
| Human review | Overlay inspection, mask brush and eraser, per-frame undo/redo and class labels defined by the checkpoint. |
| Temporal analysis | Area trajectories, changes in overlap and centroid, fragmentation checks, and uncalibrated model confidence visualization. |
| Persistence | Session manifests, source checksums, mask files and recovery of completed batch frames. |
| Export | Selected frames to PDF/HTML/JSON, measurements to CSV/JSON, and video overlays to MP4/AVI. |

An additional sequence viewer and dataset editor support research and annotation workflows.

## Architecture

```mermaid
flowchart TD
    A["Local image / video / medical file"] --> B["Media reader and preprocessing"]
    B --> C["PyTorch inference"]
    C --> D["Segmentation masks"]
    B --> E["PySide6 workbench"]
    D --> E
    E --> F["Manual review and correction"]
    F --> G["Measurements and temporal quality checks"]
    F --> H["Session persistence"]
    G --> I["Reports and video exports"]
    H --> I
```

- **Computer vision:** model architectures and training utilities are separated from the desktop application.
- **Inference:** the GUI runs compatible user-supplied checkpoints without a training dataset.
- **Workflow:** batch processing creates a separate session to avoid replacing manual edits in the current work.
- **Persistence:** newer sessions verify source identity with SHA-256; legacy sessions retain size/time checks.

## Quick start

Python 3.12 is recommended. Clone the repository and run the commands from its root.

### Linux, CPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cloud-tested.txt
python echo_gui.py
```

The dependency file records the main versions used during historical Linux validation; it is not a complete lockfile. A graphical session is required for the visible GUI.

### Windows, CPU (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/gui.txt -r scripts/echo_dataset_editor/requirements.txt
.\.venv\Scripts\python.exe echo_gui.py
```

The supplied historical integration validation was performed on Linux; Windows installation and codec compatibility still require independent verification.

## Using the workbench

1. Open a local image or video (select the frame axis for NIfTI when required).
2. To run inference, select a trusted compatible `.pt` or `.pth` checkpoint. Model weights and datasets are not supplied.
3. Segment the current frame or a selected range, then inspect and correct the masks.
4. Check spatial calibration before interpreting geometric measurements. Without calibration, values are displayed in pixels.
5. Save a session to a separate directory and preserve its original media and NPZ files.
6. Reopen the session or export selected results.

Do not load checkpoints from untrusted sources. Class indices without explicit checkpoint semantics are not automatically interpreted as cardiac chambers.

## Synthetic demo

Generate a three-panel preview from four geometric shapes. The demo introduces a hole and an isolated pixel, then checks that mask normalization corrects exactly ten pixels and preserves the original mask. It uses fictional spacing and runs without model weights, a display or video codecs.

From the repository root with dependencies installed, choose a new output directory.

```bash
PYTHONPATH=src python -B scripts/demo/synthetic_demo.py --out outputs/demo
```

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
.\.venv\Scripts\python.exe -B scripts/demo/synthetic_demo.py --out outputs/demo
```

Open `outputs/demo/preview.png` to compare the generated input, deliberately damaged mask and corrected result. The folder also contains `demo.npz` and `measurements.json`. Omit `--out outputs/demo` for an in-memory check. Existing directories are never overwritten.

## Synthetic model integration test

After installing the dependencies, run the synthetic integration test from the project root.

```bash
python scripts/review/test_cloud_pipeline.py -v
```

The test creates temporary video and model fixtures, runs all three architectures, edits a mask, restores a session and checks report export. Expect `OK` in the terminal. The temporary outputs are discarded. This checks software behavior only.

## Validation

```bash
python scripts/review/run_regression.py
```

This headless regression runner executes the supported review, data and dataset-editor tests without training. Historical documentation records **94 passing tests across 20 files** in the final cloud regression, including synthetic end-to-end testing. This is a software regression result, not a medical segmentation accuracy measurement or a clinical validation result. The initial portfolio-readiness CI run also passed; subsequent commits are checked independently by GitHub Actions.

- [Cloud integration report](docs/CLOUD_VALIDATION_RU.md)
- [Feature validation report](docs/FEATURES_RU.md)
- [Regression workflow](.github/workflows/regression.yml)

## Repository layout

| Path | Role |
| --- | --- |
| `echo_gui.py` | Main desktop entry point |
| `echo_sequence_viewer.py` | Sequence viewer entry point |
| `src/echo_ai/gui/` | Application, inference, media, sessions, measurements and exports |
| `src/echo_ai/models/` | Model architectures |
| `scripts/data/` | Dataset preparation |
| `scripts/training/` | Training and experiments |
| `scripts/review/` | Diagnostics and regression tests |
| `scripts/echo_dataset_editor/` | Dataset annotation and review tools |
| `docs/` | Technical and historical documentation |

## Limitations and data handling

- Model confidence and temporal quality signals are uncalibrated research heuristics, not probabilities of error or clinical findings.
- No automatic anonymization is provided. Reports, images, overlays and sessions may contain identifiers from the original study.
- Clinical validation, EF or volume estimation and automatic cardiac phase detection are outside the verified feature scope.
- Large sequences, compressed DICOM decoding and Windows GUI behavior need further verification.
- Obtain the relevant rights and permissions for any data, checkpoints or example assets before redistribution. Code licensing is pending an ownership and contribution review.
