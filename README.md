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
| 4 | FP32 TFLite, FP16, and Dynamic-range INT8 conversion | Completed |
| 5 | Edge audit and application | Upcoming |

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

### Phase 5 --- Edge Audit and Application (Upcoming)

-   Compare FP32 and quantized model predictions.
-   Audit samples whose predictions change after quantization.
-   Measure CPU latency and memory usage on a documented test
    environment.
-   Generate a benchmark report.
-   Build an interactive application for image upload, defect
    prediction, and model comparison (planned with Streamlit or Gradio).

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
│   └── gradcam.py
├── results/
│   ├── training_history.json
│   ├── fp32_eval_report.json
│   ├── fp32_misclassified.csv
│   ├── baseline_cnn_confusion_matrix.png
│   ├── mobilenetv3_fp32_confusion_matrix.png
│   ├── baseline_cnn_curves.png
│   ├── mobilenetv3_curves.png
│   ├── gradcam_fp32_samples.png
│   └── gradcam_fp32_errors.png
├── app/                         # Application implementation planned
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
| Planned application | Streamlit or Gradio |

## Benchmark Results

Phase 4 FP32 TFLite, FP16 TFLite, and Dynamic-range INT8 TFLite CPU
measurements are recorded below. Full-integer INT8 remains pending future
work.

| Model variant | Size (MB) | Compression | CPU p50 (ms) | CPU p95 (ms) | Peak RAM (MB) | Macro-F1 | Worst-class recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 TFLite | 3.588 | Reference | 1.857 | 2.620 | 468.695 | 0.996296 | 0.977778 |
| FP16 TFLite | 1.849 | 1.940539× | 1.805 | 2.448 | 472.902 | 0.996296 | 0.977778 |
| Dynamic-range INT8 TFLite | 1.077 | 3.331034× | 36.241 | 72.782 | 463.781 | 0.996296 | 0.977778 |
| Full Integer INT8 TFLite | --- | --- | --- | --- | --- | --- | --- |

The FP32, FP16, and Dynamic-range INT8 classification metrics above are
from independent TFLite evaluations on the locked 270-image test set.
Dynamic-range INT8 quantizes weights to INT8 while activations remain
floating-point for this graph; it is distinct from full-integer INT8,
which requires activation/input integer quantization. The Phase 3 Keras
FP32 reference is 99.63% accuracy and 0.9963 Macro-F1.

## Team

**B.Tech Major Project**

-   Kirthi J C
-   Shivaprasad V Toggi
-   Shreya Bilagi
-   Sushmitha

## Current Project Status

**Completed:** Requirements audit, dataset audit and preprocessing, FP32
model development/evaluation, FP32 TFLite export, FP16 TFLite conversion,
independent FP32/FP16 evaluation, Dynamic-range INT8 conversion/evaluation,
and CPU benchmarking.

**Current best recorded model:** Two-phase MobileNetV3Small with 99.63%
test accuracy and 0.9963 Macro-F1 on the locked 270-image test set.

**Next milestone:** Phase 5 --- edge audit and application work, and
future full-integer INT8 variant.
