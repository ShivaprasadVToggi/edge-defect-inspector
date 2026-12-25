# Edge-Ready Industrial Surface Defect Inspection Pipeline

**Fine-Tuning and INT8 Quantization Benchmarking using MobileNetV3 and TensorFlow Lite**

An edge-ready computer vision pipeline for automated steel surface defect inspection. This project focuses on developing lightweight deep learning models and evaluating their performance on CPU-constrained devices through model quantization, latency benchmarking, and explainable AI.

## Project Overview

Manual steel surface inspection can be time-consuming and prone to human error. Cloud-based AI solutions introduce network latency, recurring costs, and data privacy concerns.

This project aims to build an efficient, offline-capable inspection system that identifies steel surface defects while balancing classification accuracy, model size, CPU inference latency, and per-class recall.

## Dataset

**NEU Surface Defect Database**

Dataset source: [NEU Surface Defect Database – Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)

The dataset contains six categories of steel surface defects:

1. Crazing
2. Inclusion
3. Patches
4. Pitted Surface
5. Rolled-in Scale
6. Scratches

The original dataset contains 1,800 images, with 300 images per class.

## Project Objectives

- Audit and preprocess the complete NEU dataset while preventing data leakage.
- Develop a 3-layer CNN baseline model.
- Implement two-phase MobileNetV3 transfer learning and fine-tuning.
- Generate Grad-CAM heatmaps for model explainability.
- Convert trained models into FP32, FP16, Dynamic INT8, and Full Integer INT8 formats.
- Benchmark model size, CPU latency, RAM usage, and per-class recall.
- Build an interactive application for side-by-side FP32 and INT8 inspection.

## Implementation Workflow

The project follows five lifecycle phases.

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Requirements Audit | Completed |
| Phase 2 | Data Audit and Preprocessing | Completed |
| Phase 3 | FP32 Model Development | Completed |
| Phase 4 | Model Quantization | Upcoming |
| Phase 5 | Audit and Application | Upcoming |

### Phase 1 – Requirements Audit

- Define edge deployment requirements.
- Identify model size, CPU latency, and per-class recall as evaluation targets.
- Establish leakage-prevention rules before dataset splitting.

### Phase 2 – Data Audit and Preprocessing

The complete dataset was audited using both the training and validation image directories.

Implemented operations:

- Scan and audit all 1,800 original images.
- Perform MD5-based duplicate detection across the complete dataset.
- Identify and exclude exact duplicate images.
- Convert grayscale images into three-channel RGB.
- Resize images to 224 × 224 pixels.
- Preserve the pixel range of [0, 255] using uint8 representation.
- Generate deterministic stratified 70/15/15 train, validation, and test splits.
- Generate a 150-image calibration set exclusively from the training partition.

**Verified Dataset Statistics**

| Metric | Count |
|---|---:|
| Original images audited | 1,800 |
| Exact duplicates removed | 1 |
| Unique images retained | 1,799 |
| Training images | 1,259 |
| Validation images | 270 |
| Testing images | 270 |
| Calibration images | 150 |

**Class Distribution**

Each of the six classes originally contained 300 images. One exact duplicate (`patches_105.jpg`) was identified and excluded.

The resulting dataset contains 1,799 unique images.

The calibration set contains 25 images per class and is selected exclusively from the training partition. It is a subset of training and is not counted as an additional split.

**Preprocessing and Validation**

- All retained images were converted to RGB.
- All processed images were resized to 224 × 224 pixels.
- Images were stored as uint8 PNG files.
- MD5 hashes were used for exact duplicate identification.
- Train, validation, and test splits were verified for disjointness.
- Calibration subset membership was verified.
- Manifest schemas and processed image availability were checked.

All seven reported automated validation checks passed.

The updated manifests, duplicate report, audit report, and class distribution visualization were synchronized with the GitHub repository.

### Phase 3 – FP32 Model Development

Completed implementation:

- TensorFlow `tf.data` input pipeline (`src/dataset.py`) reading strictly from `data/manifests/*.csv`.
- 3-layer CNN baseline (no BatchNorm) and two-phase `MobileNetV3Small` FP32 fine-tuning (`src/train.py`, keeping all 34 backbone BatchNorm layers frozen during Phase 2).
- Locked `test.csv` evaluation and confusion matrices (`src/evaluate_fp32.py`).
- Grad-CAM explainability audits for correct samples and failed predictions (`src/gradcam.py`).

**Phase 3 (`FP32` Test Set) Results (`test.csv`, n = 270)**

| Model (`FP32`) | Test Accuracy | Macro-F1 | Worst-Class Recall | Errors |
| :--- | :---: | :---: | :---: | :---: |
| Baseline 3-Layer CNN | `90.37%` (244/270) | `0.9020` | `73.33%` (`pitted_surface`) | 26 |
| `MobileNetV3Small` (2-Phase) | **`99.63%`** (269/270) | **`0.9963`** | **`97.78%`** (`inclusion`) | 1 (`inclusion_283.jpg` → `scratches`, 90.6%) |

### Phase 4 – Model Quantization

Planned model variants:

- FP32
- FP16
- Dynamic INT8
- Full Integer INT8

The quantization process will use the calibration dataset from the training partition and explicit scale/zero-point mapping for integer input and output tensors.

### Phase 5 – Audit and Application

- Compare FP32 and Full INT8 predictions.
- Inspect sample-level failure cases.
- Measure CPU inference latency and RAM usage.
- Generate per-class performance and benchmark reports.
- Develop a unified inference interface.
- Build a two-tab Streamlit or Gradio application.

## Repository Structure

```text
edge-defect-inspector/
│
├── data/
│   ├── raw/                  # Original dataset (not tracked)
│   ├── processed/            # Preprocessed images (not tracked)
│   │
│   ├── manifests/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   ├── test.csv
│   │   └── calibration.csv
│   │
│   └── reports/
│       ├── dataset_audit_report.json
│       ├── duplicate_report.csv
│       └── class_distribution.png
│
├── notebooks/
│   └── 01_data_audit_preprocessing.ipynb   # (planned / Colab)
│
├── src/
│   └── data_split.py
│
├── models/                   # Saved Keras / SavedModel / TFLite artifacts (not tracked)
├── results/                  # Benchmark CSVs, plots, and evaluation reports
├── app/                      # Side-by-side Streamlit comparison app
├── requirements.txt
├── README.md
└── .gitignore
```

Additional model development, quantization, benchmarking, and application modules will be added as their respective phases are implemented.

## Environment Setup

> **Python Requirement:** Use **Python 3.10 or 3.11**. This project pins `tensorflow==2.15.0` and `numpy<2.0` for TensorFlow Lite stability, which are incompatible with Python 3.12+.

1. **Clone the repository**

   ```bash
   git clone https://github.com/ShivaprasadVToggi/edge-defect-inspector.git
   cd edge-defect-inspector
   ```

2. **Create a virtual environment (`.venv`)**

   - Using standard Python 3.10/3.11:
     ```bash
     python -m venv .venv
     ```
   - Or using `uv` (recommended if Python 3.12+ is your system default):
     ```bash
     uv python install 3.11
     uv venv --python 3.11 --seed .venv
     ```

3. **Activate the virtual environment**

   - **Windows (PowerShell):**
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```

4. **Install dependencies**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Dataset Setup

The original and processed image files are intentionally excluded from GitHub to keep the repository lightweight.

To reproduce the preprocessing pipeline:

1. Download the NEU Surface Defect Database from Kaggle.
2. Place the extracted dataset in `data/raw/NEU-DET/`, preserving the `train/images` and `validation/images` directory structure.
3. Open `notebooks/01_data_audit_preprocessing.ipynb` in Google Colab.
4. Execute the notebook to audit, deduplicate, split, and preprocess the complete dataset.
5. Verify the generated manifests and audit reports.

The CSV manifests retain the original and processed relative file paths, class labels, class IDs, and MD5 hashes.

**Important:** Processed images must be generated locally or in Colab before running the model training pipeline. The CSV manifests do not contain the image files themselves.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.10 / 3.11 |
| Deep Learning | TensorFlow 2.15, Keras |
| Model Architecture | CNN, MobileNetV3 |
| Edge Optimization | TensorFlow Lite |
| Image Processing | OpenCV, NumPy, Pillow |
| Evaluation | scikit-learn |
| Explainable AI | Grad-CAM |
| Benchmarking | perf_counter, psutil |
| Development | Google Colab, Git, GitHub |
| Application | Streamlit / Gradio |

## Evaluation Metrics

The final pipeline will be evaluated using:

- Classification accuracy and macro F1-score.
- Per-class precision, recall, and F1-score.
- Model size and compression ratio.
- CPU inference latency.
- Peak RAM usage.
- FP32 versus INT8 performance differences.
- Sample-level failure analysis and Grad-CAM visualizations.

All benchmark values will be reported from actual experimental runs.

### Benchmark Results

`[Pending CPU benchmark runs]`

| Model Variant | Size (MB) | Compression | CPU p50 Latency (ms) | p95 Latency (ms) | Peak RAM (MB) | Macro-F1 | Worst-Class Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 (Keras / TFLite) | — | — | — | — | — | — | — |
| FP16 (TFLite) | — | — | — | — | — | — | — |
| Dynamic INT8 (TFLite) | — | — | — | — | — | — | — |
| Full Integer INT8 (TFLite) | — | — | — | — | — | — | — |

## Team

**B.Tech Major Project**

- Kirthi J C
- Shivaprasad V Toggi
- Shreya Bilagi
- Sushmitha

## Project Status

**Current milestone:** Requirements Audit, Data Audit, and Phase 3 FP32 Model Development completed.

The complete 1,800-image dataset has been audited (1,799 unique images after deduplication), and both the Baseline CNN (`90.37%` test accuracy) and two-phase `MobileNetV3Small` FP32 (`99.63%` test accuracy, `0.9963` Macro-F1) models have been trained, evaluated on locked `test.csv`, and audited with Grad-CAM.

**Next milestone:** Phase 4 – TFLite Model Quantization (FP32, FP16, Dynamic INT8, Full Integer INT8) and CPU benchmarking.
