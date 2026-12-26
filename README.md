# Echo Assistant

**Computer vision workbench for echocardiography research.**

A local desktop application that brings PyTorch segmentation, interactive mask correction, temporal review, geometric measurements and report generation into one reproducible human-in-the-loop workflow.

> **Research prototype.** Not a medical device or diagnostic tool. Clinical accuracy and measurement reliability have not been established.

> **Non-commercial source-visible project.** Commercial use is prohibited without the copyright holder's prior written permission. See [publication notice](NOTICE.md).

[Русская документация](README.ru.md) · [Architecture](docs/ARCHITECTURE.md) · [Feature validation](docs/FEATURES_RU.md) · [Historical integration report](docs/CLOUD_VALIDATION_RU.md)

## Engineering highlights

- **Safe transfer from still images to video.** A spatial ConvLSTM adds a zero-initialized residual at the pretrained U-Net bottleneck, preserving the original single-frame output at initialization. Each window uses only current and past frames. A historical 100-frame ablation found true-history minus repeated-frame Dice of +0.00055 (patient-bootstrap 95% interval −0.00093 to +0.00217); a reliable benefit from true chronology was not established. [Implementation](src/echo_ai/temporal.py) · [Ablation](docs/TEMPORAL_CONTEXT_DIAGNOSTIC.md).
- **Causal 3D U-Net with 2D weight inflation.** To let temporal information reach high-resolution skip connections, transfer each 2D convolution into the current-frame plane of a 3D kernel and initialize the other planes to zero. Left-only temporal padding and spatial-only pooling retain causality; only last-frame logits are returned. Tests check initial 2D equivalence, future-frame independence and gradients in the new planes; superiority over ConvLSTM is not established. [Implementation](src/echo_ai/unet3d.py) · [Experiment and tests](docs/UNET3D.md).
- **Targeted class loss and compute-aware data selection.** Scale conditional chamber classification loss without scaling the foreground/background component. Rank training examples by segmentation error and chamber confusion, retaining 120 hard and 40 ordinary examples with sequence/patient caps, preserving validation unchanged. The historical preparation reduced cached context from 3,241 to 1,310 frames; it does not establish an accuracy gain. [Loss](src/echo_ai/losses.py) · [Mining](scripts/data/prepare_hard_temporal.py) · [Experiment](docs/CONVLSTM.md#compact-hard-example-experiment-120--40-training-targets).

![Generated geometry: input, seeded mask and normalized mask](docs/demo/synthetic-workflow.png)

*Actual output from the synthetic demo below. No patient data, model prediction or clinical claim.*

The repository contains application code, model architectures, training utilities, documentation and tests. It does **not** contain patient recordings or datasets. Three selected inference-only checkpoints are available separately in the [research model release](https://github.com/timspam556-debug/Echo-Assistant/releases/tag/model-weights-v1); see [models/README.md](models/README.md).

## Try the synthetic demo first

Generate a three-panel preview from four geometric shapes. The demo deliberately introduces a hole and an isolated pixel, then verifies that mask normalization corrects exactly ten pixels without changing the original mask. It uses fictional spacing and no model, weights, patient data, video codec or graphical session.

Start from the repository root with Python 3.12 recommended. With a fresh Python environment for the demo:

```bash
python -m pip install numpy scipy opencv-python-headless
PYTHONPATH=src python -B scripts/demo/synthetic_demo.py --out outputs/demo
```

On Windows (PowerShell):

```powershell
python -m pip install numpy scipy opencv-python-headless
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -B scripts/demo/synthetic_demo.py --out outputs/demo
```

Open `outputs/demo/preview.png` to compare synthetic input, a seeded mask and the normalized mask. The output also contains `demo.npz` and `measurements.json`. Omit `--out outputs/demo` to check in memory; existing output directories are never overwritten. The same example preview is shown above; the command generates a fresh local copy.

The actual workbench also [opens, edits and exports this synthetic example](docs/demo/synthetic-gui-workflow.png). The three screenshots are from the offscreen PySide6 GUI, not illustrations. To reproduce them after installing the full GUI dependencies, run `python -B scripts/demo/synthetic_gui_demo.py --out outputs/gui-demo` from the root. The script exercises a brush click and verifies JSON export locally; reports contain source paths and must not be published without review. No model or patient data is used.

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

Model architectures and training utilities are separated from the desktop application. Batch processing creates a separate session to avoid replacing manual edits in the current work. Newer sessions verify source identity with SHA-256; legacy sessions retain size/time checks.

## Run the desktop application

Python 3.12 is recommended. Run commands from the repository root in an isolated virtual environment. The full application requires a graphical session for a visible GUI.

### Linux, CPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/cloud-tested.txt
python echo_gui.py
```

The dependency file records the main versions used during historical Linux validation; it is not a complete lockfile.

### Windows, CPU (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements/gui.txt -r scripts/echo_dataset_editor/requirements.txt
.\.venv\Scripts\python.exe echo_gui.py
```

Windows CLI and offscreen GUI checks were run with an existing environment; a fresh Windows 3.12 installation and visible GUI/codec compatibility remain to be verified.

### Using the workbench

1. Open a local image or video (select the frame axis for NIfTI when required).
2. Download a selected inference-only `.pt` checkpoint from the [research model release](https://github.com/timspam556-debug/Echo-Assistant/releases/tag/model-weights-v1) and save it under `models/`, or select another trusted compatible checkpoint. The dataset is not supplied.
3. Segment the current frame or a selected range, then inspect and correct the masks.
4. Check spatial calibration before interpreting geometric measurements. Without calibration, values are displayed in pixels.
5. Save a session to a separate directory and preserve its original media and NPZ files.
6. Reopen the session or export selected results.

Do not load checkpoints from untrusted sources. Class indices without explicit checkpoint semantics are not automatically interpreted as cardiac chambers.

## Validation

[Patient-level evaluation protocol and offline scorer](docs/EVALUATION_PROTOCOL.md). Published checkpoints lack complete verified training patient lists and explicit class semantics; independent test-set results are not available.

Software checks on release source revision `72787e8`:

| Suite | Verified result |
| --- | --- |
| Research regression | 103/103 tests in 21 files, plus synthetic demo and source-archive checks |
| Training CPU regressions | 29/29 tests and one synthetic Adam optimization step |
| Windows independent smoke tests | Both GUI entry points opened offscreen; the 103 + 29 tests and Adam step passed |

The two configured GitHub Actions workflows passed for that revision on Ubuntu. These are software checks using local or synthetic fixtures, **not** medical model accuracy measurements. They do not establish clinical readiness.

Run headless regression from the project root after installing the application dependencies:

```bash
python scripts/review/run_regression.py
python -B scripts/review/check_release_tree.py --self-test
```

The regression runner does not launch training. For a focused synthetic integration test:

```bash
python scripts/review/test_cloud_pipeline.py -v
```

It creates temporary video and model fixtures, runs all three architectures, edits a mask, restores a session and checks report exports. Temporary outputs are discarded; expect `OK` when compatible video codecs are available.

For a Git checkout, check tracked release paths with `python -B scripts/review/check_release_tree.py --repo .`. The path checker does not inspect file contents; it is not an anonymization, secrets-scanning or licensing tool.

[Research regression workflow](.github/workflows/regression.yml) · [CPU training workflow](.github/workflows/training-cpu.yml)

## Repository layout

| Path | Role |
| --- | --- |
| `echo_gui.py` | Main desktop entry point |
| `echo_sequence_viewer.py` | Sequence viewer entry point |
| `src/echo_ai/gui/` | Application, inference, media, sessions, measurements and exports |
| `src/echo_ai/models/` | Model architectures |
| `scripts/demo/` | Synthetic demo |
| `scripts/data/` | Dataset preparation |
| `scripts/training/` | Training and experiments |
| `scripts/review/` | Diagnostics and regression tests |
| `scripts/echo_dataset_editor/` | Dataset annotation and review tools |
| `docs/` | Technical and historical documentation |

## Limitations, data handling and licensing

- Model confidence and temporal quality signals are uncalibrated research heuristics, not probabilities of error or clinical findings.
- No automatic anonymization is provided. Reports, images, overlays and sessions may contain identifiers from the original study.
- Clinical validation, EF or volume estimation and automatic cardiac phase detection are outside the verified feature scope.
- Large sequences, compressed DICOM decoding, fresh Windows installations and visible GUI behavior need separate verification.
- Obtain the relevant rights and permissions for any data, checkpoints or example assets before redistribution.
- This is source-visible material for non-commercial research, education and portfolio demonstration. Commercial use is prohibited without the copyright holder's prior written permission. No open-source license or general redistribution permission is granted; see [NOTICE.md](NOTICE.md). External datasets, weights and dependencies remain subject to their own terms.
