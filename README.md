# Edge-Ready Industrial Surface Defect Inspection Pipeline

**FP32 Model Development, TensorFlow Lite Quantization, and Edge
Benchmarking**

An edge-oriented computer vision pipeline for automated steel surface
defect inspection using the **NEU Surface Defect Database**. The project
develops and evaluates a lightweight classifier, then targets efficient
offline inference through TensorFlow Lite quantization and CPU
benchmarking.

The main objective is to balance classification quality with model size,
inference latency, memory usage, and per-class recall.

------------------------------------------------------------------------

## Project at a Glance

-   **Task:** Six-class steel surface defect classification.
-   **Dataset:** NEU Surface Defect Database.
-   **Input:** RGB images resized to 224 × 224.
-   **Baseline:** Three-layer CNN.
-   **Transfer-learning model:** MobileNetV3Small, trained in two
    phases.
-   **Current best FP32 result:** 99.63% test accuracy and 0.9963
    Macro-F1 on the locked 270-image test set.
-   **Phase 4 TFLite FP32/FP16:** Both variants independently achieve
    99.6296% test accuracy and 0.996296 Macro-F1 in the TFLite evaluations.
-   **Deployment direction:** TensorFlow Lite, CPU inference, and an
    interactive inspection application.

## Dataset

**Source:** [NEU Surface Defect Database on
Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)

The dataset contains six defect categories:

1.  Crazing
2.  Inclusion
3.  Patches
4.  Pitted surface
5.  Rolled-in scale
6.  Scratches

The original dataset contains 1,800 images (300 per class). A global MD5
duplicate audit identified one exact duplicate, `patches_105.jpg`,
leaving 1,799 unique images.

### Audited dataset split

| Partition | Images | Notes |
| :--- | ---: | :--- |
| Train | 1,259 | Used for model training |
| Validation | 270 | Used for model selection and monitoring |
| Test | 270 | Locked final evaluation set |
| Calibration | 150 | 25 per class; subset of train, not an additional partition |
| **Unique dataset** | **1,799** | Train + validation + test |

The calibration set is drawn only from the training partition and is
intended for post-training quantization calibration.

### Preprocessing

-   Decode source images and convert them to three-channel RGB.
-   Resize to 224 × 224 pixels.
-   Store processed images as uint8 PNG files.
-   Preserve the pixel range \[0, 255\]; model-specific preprocessing is
    applied in the model pipeline.
-   Create deterministic, stratified manifests.
-   Use MD5 hashes for exact duplicate identification.

The tracked manifests are in `data/manifests/`. The raw and processed
image files are intentionally excluded from GitHub; see [Dataset
Setup](#dataset-setup).

### Dataset audit artifacts

-   [Dataset audit report](data/reports/dataset_audit_report.json)
-   [Duplicate report](data/reports/duplicate_report.csv)
-   [Class distribution](data/reports/class_distribution.png)

## Implementation Workflow

The project is organized into five phases.

| Phase | Work | Status |
| :--- | :--- | :--- |
| 1 | Requirements audit | Completed |
| 2 | Dataset audit and preprocessing | Completed |
| 3 | FP32 model development and evaluation | Completed (reported results) |
| 4 | Model Quantization (TFLite FP32, FP16, Dynamic INT8, Full INT8, MV3Small-Min & INT16×8) | Completed |
| 5 | Edge audit and application | Completed |

### Phase 1 --- Requirements Audit

-   Define the classification task and edge-deployment objectives.
-   Establish model size, CPU latency, memory use, and per-class recall
    as evaluation targets.
-   Define dataset split and test-set isolation requirements before
    model development.

### Phase 2 --- Data Audit and Preprocessing

-   Audit all 1,800 source images across the original train and
    validation directories.
-   Detect and exclude one exact duplicate using MD5.
-   Generate deterministic stratified train, validation, and test
    manifests.
-   Create a 150-image calibration subset from training only.
-   Convert images to RGB and resize to 224 × 224.
-   Save manifests and audit artifacts under `data/`.

### Phase 3 --- FP32 Model Development

The training and evaluation implementation is organized as follows:

| File | Responsibility |
| :--- | :--- |
| `src/dataset.py` | Manifest-driven TensorFlow input pipeline and split-integrity checks |
| `src/train.py` | Three-layer CNN baseline and two-phase MobileNetV3Small training |
| `src/evaluate_fp32.py` | Locked test-set evaluation, confusion matrices, metrics, and misclassification CSV |
| `src/gradcam.py` | Grad-CAM visual audits for selected test samples and errors |

Training uses the training and validation partitions. The final
evaluation script evaluates the saved FP32 models against
`data/manifests/test.csv`.

#### FP32 test-set results

Results recorded in `results/fp32_eval_report.json` on the 270-image
locked test manifest:

| Model | Test accuracy | Macro-F1 | Worst-class recall | Errors |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 3-layer CNN | 90.37% (244/270) | 0.9020 | 73.33% (pitted_surface) | 26 |
| **MobileNetV3Small (two-phase)** | **99.63% (269/270)** | **0.9963** | **97.78% (inclusion)** | **1** |

The single recorded MobileNetV3Small error is `inclusion_283.jpg`,
classified as `scratches` with 90.6% predicted-class confidence.

**Evaluation artifacts**

-   [FP32 evaluation report](results/fp32_eval_report.json)
-   [Misclassified test samples](results/fp32_misclassified.csv)
-   [Baseline CNN confusion
    matrix](results/baseline_cnn_confusion_matrix.png)
-   [MobileNetV3Small confusion
    matrix](results/mobilenetv3_fp32_confusion_matrix.png)
-   [Baseline CNN training curves](results/baseline_cnn_curves.png)
-   [MobileNetV3Small training curves](results/mobilenetv3_curves.png)
-   [Grad-CAM sample audit --- 12 test
    images](results/gradcam_fp32_samples.png)
-   [Grad-CAM error audit](results/gradcam_fp32_errors.png)
-   [Training history and configuration
    summary](results/training_history.json)

> **Reproducibility note:** The metrics above are the values recorded in
> the committed evaluation report. The test set should remain reserved
> for final evaluation; do not use it for model selection or tuning.
> Model checkpoints are generated locally by the training script and are
> not currently tracked in this repository because model artifacts are
> excluded by `.gitignore`.

### Phase 4 --- Model Quantization Scope

Planned model variants:

-   FP32 reference model
-   FP16 TFLite
-   Dynamic-range INT8 TFLite
-   Full-integer INT8 TFLite

The 150-image calibration manifest is reserved for quantization
calibration. It is a subset of training data and must not include
validation or test images.

The quantized variants will be compared against the FP32 reference for:

-   Model file size and compression ratio
-   CPU inference latency (including p50 and p95)
-   Peak RAM usage
-   Accuracy and Macro-F1
-   Per-class precision and recall
-   Prediction changes and failure cases

### Phase 4 --- TFLite FP32 and FP16 (Implemented)

The existing MobileNetV3Small FP32 SavedModel is converted separately:

-   Unquantized FP32 TFLite export from the SavedModel.
-   FP16 post-training weight quantization using `Optimize.DEFAULT` and
    `tf.float16`.
-   FP32 and FP16 remain separate artifacts; the original Keras
    checkpoint and SavedModel are not modified.

#### Independent FP32/FP16 results

The independently evaluated TFLite models use the same locked 270-image
test manifest and preprocessing.

| Metric | FP32 TFLite | FP16 TFLite |
| :--- | ---: | ---: |
| Accuracy | 99.6296% | 99.6296% |
| Macro-F1 | 0.996296 | 0.996296 |
| Errors | 1 | 1 |
| Model size | 3.588 MB (3,762,736 bytes) | 1.849 MB (1,939,016 bytes) |
| Compression ratio | Reference | 1.940539× vs FP32 |
| Average CPU latency | 1.958 ms | 1.884 ms |
| CPU p50 latency | 1.857 ms | 1.805 ms |
| CPU p95 latency | 2.620 ms | 2.448 ms |
| Throughput | 510.692 FPS | 530.829 FPS |
| Peak process RSS | 468.695 MB | 472.902 MB |

The reported FP32 TFLite and FP16 TFLite metrics are close to, but not
assumed to be identical with, the Phase 3 Keras FP32 reference:

| Model | Test accuracy | Macro-F1 |
| :--- | ---: | ---: |
| Phase 3 Keras FP32 reference | 99.63% | 0.9963 |
| TFLite FP32 | 99.6296% | 0.996296 |
| TFLite FP16 | 99.6296% | 0.996296 |

Both TFLite variants predicted 269/270 test images correctly. Direct
prediction auditing found 270/270 identical predicted classes (100%
agreement), with one shared misclassification:
`inclusion_283.jpg`, predicted as `scratches` in both variants. Across
the 270 test samples, the maximum absolute output-score difference was
`0.0366982222` and the mean absolute output-score difference was
`9.23802436e-05`.

FlatBuffer inspection confirmed that the FP16 artifact contains 109
FLOAT16 constant tensors and 109 weight DEQUANTIZE operators, versus 109
FLOAT32 constant tensors in FP32. FP16 is genuine FP16 weight
quantization; FP16 TFLite input and output tensors remain FLOAT32.

External model locations (outside this Git repository):

-   `SIC/model-artifacts/fp32/mobilenetv3_fp32.tflite`
-   `SIC/model-artifacts/fp16/mobilenetv3_fp16.tflite`
-   `SIC/model-artifacts/int8_dynamic/mobilenetv3_int8_dynamic.tflite`
-   Original FP32 artifacts remain under
    `SIC/model-artifacts/fp32/models/`.

Run Phase 4 scripts from `edge-defect-inspector/`:

```text
python src/export_tflite_fp32.py
python src/evaluate_tflite_fp32.py
python src/benchmark_tflite.py --model D:\SIC\model-artifacts\fp32\mobilenetv3_fp32.tflite --output results/fp32/fp32_tflite_benchmark.json --version FP32 --threads 4
python src/quantize_fp16.py
python src/evaluate_fp16.py
python src/benchmark_tflite.py --model D:\SIC\model-artifacts\fp16\mobilenetv3_fp16.tflite --output results/fp16/fp16_benchmark.json --version FP16 --threads 4
python src/compare_fp32_fp16.py
python src/quantize_int8_dynamic.py
python src/evaluate_int8_dynamic.py
python src/benchmark_tflite.py --model D:\SIC\model-artifacts\int8_dynamic\mobilenetv3_int8_dynamic.tflite --output results/int8_dynamic/int8_dynamic_benchmark.json --version INT8_DYNAMIC --threads 4
python src/compare_fp32_fp16_int8_dynamic.py
```

The Dynamic-range INT8 branch uses the original FP32 SavedModel directly,
not FP32 or FP16 TFLite. It uses `Optimize.DEFAULT` without FP16
`supported_types`, a representative dataset, or full-integer INT8
configuration.

FlatBuffer verification found 46 INT8 constant tensors, 63 FLOAT32
constant tensors, and no UINT8 constants. Input and output tensors remain
FLOAT32. The generated model is genuine Dynamic-range INT8 weight
quantization, not full-integer INT8.

Actual Dynamic-range INT8 results:

| Metric | Result |
| :--- | ---: |
| Accuracy | 99.6296% |
| Macro-F1 | 0.996296 |
| Errors | 1 |
| Model size | 1.077 MB (1,129,600 bytes) |
| Compression vs FP32 TFLite | 3.331034× |
| Average CPU latency | 39.317 ms |
| CPU p50 latency | 36.241 ms |
| CPU p95 latency | 72.782 ms |
| Throughput | 25.434 FPS |
| Peak process RSS | 463.781 MB |

Direct prediction comparison found 268/270 agreements with FP32 (99.259%);
2 predictions differ. FP32 and Dynamic-range INT8 had the same accuracy
and Macro-F1, while the worst-class recall changed:

- FP32: inclusion recall 97.7778%; scratches recall 100%.
- Dynamic-range INT8: inclusion recall 100%; scratches recall 97.7778%.

CPU latency excludes image loading and preprocessing and measures
`interpreter.invoke()` for batch size 1. Each benchmark uses 20 warm-up
inferences, the same 270 preloaded test tensors and four interpreter
threads. Memory is profiled in a separate run: process RSS is sampled
with `psutil` every 5 ms so memory monitoring does not affect latency
timing. The benchmark JSON records baseline RSS, peak RSS, CPU/OS/Python/
TensorFlow details and interpreter thread count.

Generated Phase 4 results:

-   `results/fp32/fp32_tflite_eval_report.json`
-   `results/fp32/fp32_tflite_benchmark.json`
-   `results/fp32/fp32_tflite_confusion_matrix.png`
-   `results/fp32/fp32_tflite_misclassified.csv`
-   `results/fp16/fp16_conversion_report.json`
-   `results/fp16/fp16_eval_report.json`
-   `results/fp16/fp16_benchmark.json`
-   `results/fp16/fp16_confusion_matrix.png`
-   `results/fp16/fp16_misclassified.csv`
-   `results/comparison/fp32_vs_fp16.json`
-   `results/comparison/fp32_vs_fp16.csv`
-   `results/comparison/fp32_fp16_prediction_audit.csv`
-   `results/int8_dynamic/int8_dynamic_conversion_report.json`
-   `results/int8_dynamic/int8_dynamic_eval_report.json`
-   `results/int8_dynamic/int8_dynamic_benchmark.json`
-   `results/int8_dynamic/int8_dynamic_confusion_matrix.png`
-   `results/int8_dynamic/int8_dynamic_misclassified.csv`
-   `results/comparison/fp32_fp16_int8_dynamic.json`

### Phase 4 --- Key Discoveries & Error Audit

After evaluating standard `MobileNetV3Small` and `MobileNetV3Small(minimalistic=True)` (Howard et al., 2019 — `ReLU`, no Squeeze-and-Excitation gates, `441,000` backbone params) across all quantization tiers on the locked `test.csv` (`n = 270`, `num_threads=4`, 20 warmup runs):

- **Pareto Champion (`MV3Small-Min — TFLite FP16`):** **`0.896 MB` (`4.20×` smaller than standard TFLite FP32)**, **`0.849 ms` avg / `0.811 ms` p50 (`1,178.2 FPS`)**, **`99.63%` test accuracy**, **`0.9963` Macro-F1**, and **`100.00%` prediction agreement (`0` flips)** vs standard `MV3Small — TFLite FP32`.
- **Root-Cause Diagnosis of Full-INT8 Collapse:** Standard `MV3Small — Full INT8` collapsed to `55.93%` (`inclusion = 0%`, `rolled-in_scale = 0%`) and `108.101 ms` on CPU. Expanding calibration **8.4×** (150 → all 1,259 `train.csv` images) with `float32` I/O moved `val.csv` accuracy by only `+0.37 pp` (`56.30%` → `56.67%`), proving the collapse is structural to `HARD_SWISH` / SE blocks rather than calibration size. Strict `INT16×8` also failed conversion in TF 2.15 due to unsupported `HARD_SWISH` (`×18` ops).
- **`117×` Full-INT8 Speedup (`minimalistic=True`):** Removing `HARD_SWISH` + SE gates dropped `Full INT8` CPU latency from **`108.101 ms` → `0.924 ms`** (executing on fast XNNPACK INT8 kernels) and lifted accuracy from `55.93%` → `72.96%` (`rolled-in_scale` recovered to `44.4%` on `test.csv` / `64.4%` on `val.csv`).
- **Pure-Integer Winner (`MV3Small-Min — Strict INT16×8`, `0` `FLOAT32` tensors):** Removing `HARD_SWISH` unblocked strict `int16` I/O quantization in TF 2.15, achieving **`95.56%` test accuracy (`0.9544` Macro-F1)** at **`0.697 MB` (`5.40×` smaller than standard FP32)**, trading off `68.545 ms` desktop x86 latency where XNNPACK lacks fast `int16×8` kernels.
- **Sample-Level Flip Reduction (`118 → 72 → 12 → 0` vs `MV3Small — TFLite FP32`):** Across `121 / 270` test images with ≥1 disagreement, flips fell monotonically from **`118`** (`Std Full INT8`) → **`72`** (`Min Full INT8`, `48` recovered) → **`12`** (`Min Strict INT16×8`, `61` additional recovered) → **`0`** (`Min TFLite FP16`).

**Phase 4 Visual & Audit Artifacts**

- [Pareto Trade-Off Plot (`pareto_latency_f1.png`)](results/comparison/pareto_latency_f1.png)
- [2×2 Quantized Confusion Matrices (`cm_quantized_grid.png`)](results/comparison/cm_quantized_grid.png)
- [Sample-Level Error & Recovery Audit Plot (`quantization_error_audit.png`)](results/comparison/quantization_error_audit.png)
- [Disagreeing Samples Audit CSV (`quantization_error_audit.csv`)](results/comparison/quantization_error_audit.csv)
- [Unified 9-Variant Benchmark (`all_variants_benchmark.csv` / `.json`)](results/comparison/all_variants_benchmark.csv)

### Phase 5 --- Edge Audit and Application (Completed)

-   Compared FP32 and all quantized variants on the locked 270-image test manifest with per-sample disagreement auditing (`118 → 72 → 12 → 0` flips).
-   Generated Pareto latency/Macro-F1, 2×2 confusion-matrix, and sample-level failure/recovery plots under `results/comparison/`.
-   Built the unified, cached TFLite inference & Grad-CAM wrapper (`src/infer.py`) with dynamic affine `int8` / `int16` / `float32` scaling and pure `interpreter.invoke()` timing.
-   Built and end-to-end tested the Minimalist Bento Grid two-tab **Gradio** (`>=4.0.0`, tested on `6.34.0`) application (`app/app.py`).

#### Live Gradio Demo (`app/app.py`)

Run from the repository root after activating `.venv` and extracting the `models/` artifacts from the `v1.0-complete` GitHub Release:

```powershell
.\.venv\Scripts\python.exe -m app.app
```

*(With `.venv` already activated, `python -m app.app` or `python app/app.py` also works.)* Then open `http://127.0.0.1:7860`.

-   **Tab 1 — Live Side-by-Side Defect Inspector:** Upload any steel surface image (or click one of **7 preloaded `test.csv` examples** covering all 6 defect classes plus `inclusion_283.jpg` and `rolled-in_scale_10.jpg`), select any pair from all **9 `.tflite` variants**, toggle `Grad-CAM` overlays, and inspect live **Prediction Agreement**, **Size Compression (`×`)**, **CPU Speedup (`×`)**, per-class probabilities, and `I/O` dtypes.
-   **Tab 2 — Benchmarks & Quantization Audit:** KPI highlight strip, searchable 9-variant CPU benchmark table (`results/comparison/all_variants_benchmark.csv`), Pareto trade-off frontier plot, 2×2 quantized confusion matrices, sample-level error & recovery audit gallery, and FP32 `Grad-CAM` grid.

## Repository Structure

The following reflects the files currently tracked in the repository.
Raw and processed image directories and locally generated model
checkpoints are not committed.

``` text
edge-defect-inspector/
├── data/
│   ├── manifests/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   └── calibration.csv
│   └── reports/
│       ├── dataset_audit_report.json
│       ├── duplicate_report.csv
│       └── class_distribution.png
├── notebooks/
│   └── 01_data_audit_preprocessing (1).ipynb
├── src/
│   ├── data_split.py
│   ├── dataset.py
│   ├── train.py
│   ├── evaluate_fp32.py
│   ├── gradcam.py
│   ├── export_tflite_fp32.py
│   ├── quantize_fp16.py
│   ├── quantize_int8_dynamic.py
│   ├── quantize_int8_full.py
│   ├── quantize_int8_recovery.py
│   ├── train_and_quantize_mv3_min.py
│   ├── quantize_mv3_min_int16x8.py
│   ├── benchmark_tflite.py
│   ├── benchmark_all.py
│   ├── audit_quantization.py
│   └── infer.py
├── results/
│   ├── training_history.json
│   ├── fp32_eval_report.json
│   ├── fp32_misclassified.csv
│   ├── baseline_cnn_confusion_matrix.png
│   ├── mobilenetv3_fp32_confusion_matrix.png
│   ├── baseline_cnn_curves.png
│   ├── mobilenetv3_curves.png
│   ├── gradcam_fp32_samples.png
│   ├── gradcam_fp32_errors.png
│   ├── int8_full/
│   ├── mobilenetv3_min/
│   └── comparison/
│       ├── all_variants_benchmark.csv
│       ├── all_variants_benchmark.json
│       ├── all_variants_predictions.csv
│       ├── pareto_latency_f1.png
│       ├── cm_quantized_grid.png
│       ├── quantization_error_audit.csv
│       └── quantization_error_audit.png
├── app/
│   └── app.py                   # Two-tab Minimalist Bento Grid Gradio UI
├── requirements.txt
├── .gitignore
└── README.md
```

## Environment Setup

**Recommended Python:** 3.10 or 3.11. The dependency file pins
TensorFlow 2.15.0 and requires NumPy below 2.0.

1.  Clone the repository:

    ``` bash
    git clone https://github.com/ShivaprasadVToggi/edge-defect-inspector.git
    cd edge-defect-inspector
    ```

2.  Create and activate a virtual environment:

    **Windows PowerShell**

    ``` powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```

    **macOS / Linux**

    ``` bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3.  Install dependencies:

    ``` bash
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    ```

## Dataset Setup

The raw and processed image files are excluded from GitHub to keep the
repository lightweight. The CSV manifests are tracked, but the image
files referenced by those manifests must be available locally.

1.  Download the [NEU Surface Defect
    Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database).
2.  Extract it into `data/raw/NEU-DET/`, preserving the expected
    `train/images/` and `validation/images/` class-folder structure.
3.  Generate or obtain the processed images under `data/processed/`
    using the Phase 2 preprocessing workflow.
4.  Confirm that the paths referenced in the manifests exist before
    training or evaluation.

The manifest files contain source paths, class labels, class IDs,
processed paths, and MD5 hashes. They do not contain the image bytes.

## Running the Phase 3 Pipeline

Run commands from the repository root after installing dependencies and
making the dataset available.

**Train the baseline CNN and MobileNetV3Small:**

``` bash
python -m src.train
```

**Evaluate the saved FP32 checkpoints on the locked test manifest:**

``` bash
python -m src.evaluate_fp32
```

**Generate Grad-CAM visual audits:**

``` bash
python -m src.gradcam
```

The training script writes model checkpoints under `models/` and
training metadata under `results/`. The evaluation and Grad-CAM scripts
write their reports and visualizations under `results/`.

## Technology Stack

| Area | Technologies |
| :--- | :--- |
| Language | Python |
| Deep learning | TensorFlow 2.15, Keras |
| Architectures | Custom CNN, MobileNetV3Small |
| Data pipeline | TensorFlow `tf.data`, Pandas |
| Image processing | OpenCV, Pillow, NumPy |
| Evaluation | scikit-learn |
| Explainability | Grad-CAM |
| Edge deployment target | TensorFlow Lite |
| Benchmarking | `time.perf_counter`, psutil |
| Development | Google Colab, Git, GitHub |
| Application | Gradio (`>=4.0.0`, tested on `6.34.0`) |

## Benchmark Results

Unified, apples-to-apples CPU benchmark across all **9 TFLite variants** on the locked `data/manifests/test.csv` (`n = 270`, `batch_size=1`, `num_threads=4`, 20 warmup runs, `time.perf_counter()` strictly around `interpreter.invoke()` on preloaded RAM tensors; reproduced via `python src/benchmark_all.py`).

| Model variant | Size (MB / MiB) | Compression vs Std FP32 | Avg (ms) | CPU p50 (ms) | CPU p95 (ms) | FPS | Peak RSS (MiB)\* | Test Acc | Macro-F1 | Worst-class recall | Agree vs Std FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MV3Small — TFLite FP32 | 3.763 / 3.588 | 1.00× | 1.358 | 1.280 | 1.773 | 736.2 | 680.80 | 99.63% | 0.9963 | 97.78% (`inclusion`) | 100.00% (0) |
| MV3Small — TFLite FP16 | 1.939 / 1.849 | 1.94× | 1.258 | 1.251 | 1.647 | 794.8 | 688.61 | 99.63% | 0.9963 | 97.78% (`inclusion`) | 100.00% (0) |
| MV3Small — Dynamic INT8 | 1.130 / 1.077 | 3.33× | 71.295 | 67.540 | 109.942 | 14.0 | 682.90 | 99.63% | 0.9963 | 97.78% (`scratches`) | 99.26% (2) |
| MV3Small — Full INT8 | 1.237 / 1.180 | 3.04× | 108.101 | 107.247 | 145.516 | 9.3 | 566.69 | 55.93% | 0.4651 | 0.00% (`inclusion`) | 56.30% (118) |
| MV3Small-Min — TFLite FP32 | 1.735 / 1.654 | 2.17× | 0.865 | 0.818 | 1.148 | 1156.1 | 687.76 | 99.63% | 0.9963 | 97.78% (`inclusion`) | 100.00% (0) |
| **MV3Small-Min — TFLite FP16** | **0.896 / 0.854** | **4.20×** | **0.849** | **0.811** | **1.068** | **1178.2** | 693.01 | **99.63%** | **0.9963** | **97.78% (`inclusion`)** | **100.00% (0)** |
| MV3Small-Min — Dynamic INT8 | 0.553 / 0.527 | 6.80× | 40.919 | 40.689 | 75.102 | 24.4 | 692.73 | 98.89% | 0.9888 | 93.33% (`inclusion`) | 99.26% (2) |
| MV3Small-Min — Full INT8 | 0.623 / 0.594 | 6.04× | 0.924 | 0.966 | 1.218 | 1082.2 | 577.03 | 72.96% | 0.6619 | 0.00% (`inclusion`) | 73.33% (72) |
| MV3Small-Min — Strict INT16×8 | 0.697 / 0.665 | 5.40× | 68.545 | 60.386 | 118.555 | 14.6 | 630.04 | 95.56% | 0.9544 | 73.33% (`inclusion`) | 95.56% (12) |

*\*`Peak RSS` reflects the cumulative high-water mark of the single Python process running all 9 variants sequentially (including TensorFlow runtime and preloaded test tensors), not standalone per-model deployment RAM. Earlier independent per-model RSS runs (463.78–472.90 MB) remain preserved under `results/fp32/`, `results/fp16/`, and `results/int8_dynamic/`.*

## Team

**B.Tech Major Project**

-   Kirthi J C
-   Shivaprasad V Toggi
-   Shreya Bilagi
-   Sushmitha

## Current Project Status

**Completed:** **All 5 Phases Completed** — Requirements audit (Phase 1), dataset audit and preprocessing (Phase 2), FP32 model development and Grad-CAM audits (Phase 3), full TFLite quantization, INT8 recovery experiments, unified 9-variant CPU benchmarking, Pareto plotting, and error auditing (Phase 4), and unified inference wrapper + live two-tab Gradio inspection application (Phase 5).

**Current best recorded model (Pareto champion):** `MV3Small-Min — TFLite FP16` (`0.896 MB`, `4.20×` smaller than standard FP32, `0.849 ms` avg CPU latency, `1,178.2 FPS`, `99.63%` test accuracy, `0.9963` Macro-F1, `0` prediction flips vs FP32). Best pure-integer variant: `MV3Small-Min — Strict INT16×8` (`0.697 MB`, `5.40×` smaller, `0` `FLOAT32` tensors, `95.56%` test accuracy).

**Release:** Extract `models_v1.0.zip` from the `v1.0-complete` GitHub Release into the repo root to run the live demo immediately via `.\.venv\Scripts\python.exe -m app.app`.
