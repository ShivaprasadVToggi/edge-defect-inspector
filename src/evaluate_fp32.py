"""Phase 3: Evaluate saved FP32 models on the locked test.csv manifest.

Evaluates:
- models/baseline_cnn_fp32.keras
- models/mobilenetv3_fp32.keras

Saves:
- results/fp32_eval_report.json
- results/baseline_cnn_confusion_matrix.png
- results/mobilenetv3_fp32_confusion_matrix.png
- results/fp32_misclassified.csv (MobileNetV3Small FP32 errors)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, NUM_CLASSES, build_dataset, load_manifest

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
BATCH_SIZE = 32


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: tuple[str, ...],
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sample Count")

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{int(cm[i, j])}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    model_path: Path,
    test_ds: tf.data.Dataset,
    y_true: np.ndarray,
    class_names: tuple[str, ...],
    cm_title: str,
    cm_out_path: Path,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model = tf.keras.models.load_model(model_path, compile=False)
    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1).astype(np.int32)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )

    per_class = {}
    worst_recall = 1.0
    worst_class = class_names[0]
    for name in class_names:
        stats = report_dict[name]
        recall_val = float(stats["recall"])
        per_class[name] = {
            "precision": float(stats["precision"]),
            "recall": recall_val,
            "f1": float(stats["f1-score"]),
            "support": int(stats["support"]),
        }
        if recall_val < worst_recall:
            worst_recall = recall_val
            worst_class = name

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plot_confusion_matrix(cm, class_names, cm_title, cm_out_path)

    metrics = {
        "model_path": str(model_path.relative_to(PROJECT_ROOT)),
        "num_test_samples": int(len(y_true)),
        "test_accuracy": acc,
        "macro_f1": macro_f1,
        "worst_class_recall": worst_recall,
        "worst_recall_class": worst_class,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_out_path.relative_to(PROJECT_ROOT)),
    }
    return metrics, probs, y_pred


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_test = load_manifest("test")
    if len(df_test) != 270:
        raise ValueError(f"Expected 270 rows in test.csv, got {len(df_test)}")

    # Verify manifest class_id -> class mapping matches CLASS_NAMES order
    for class_id, class_name in enumerate(CLASS_NAMES):
        matched = df_test.loc[df_test["class_id"] == class_id, "class"].unique().tolist()
        if matched and matched != [class_name]:
            raise ValueError(
                f"Class mapping mismatch for id={class_id}: expected {class_name!r}, got {matched}"
            )

    test_ds = build_dataset("test", batch_size=BATCH_SIZE, shuffle=False, augment=False)
    y_true = df_test["class_id"].to_numpy(dtype=np.int32)

    print("=== Evaluating Baseline CNN (FP32) on test.csv (270 images) ===")
    baseline_metrics, _, _ = evaluate_model(
        model_path=MODELS_DIR / "baseline_cnn_fp32.keras",
        test_ds=test_ds,
        y_true=y_true,
        class_names=CLASS_NAMES,
        cm_title="Baseline 3-Layer CNN (FP32) — Test Confusion Matrix (n=270)",
        cm_out_path=RESULTS_DIR / "baseline_cnn_confusion_matrix.png",
    )
    print(
        f"  Accuracy: {baseline_metrics['test_accuracy']:.4f} | "
        f"Macro-F1: {baseline_metrics['macro_f1']:.4f} | "
        f"Worst-Class Recall: {baseline_metrics['worst_class_recall']:.4f} "
        f"({baseline_metrics['worst_recall_class']})"
    )

    print("\n=== Evaluating MobileNetV3Small (FP32) on test.csv (270 images) ===")
    mbv3_metrics, mbv3_probs, mbv3_pred = evaluate_model(
        model_path=MODELS_DIR / "mobilenetv3_fp32.keras",
        test_ds=test_ds,
        y_true=y_true,
        class_names=CLASS_NAMES,
        cm_title="MobileNetV3Small (FP32) — Test Confusion Matrix (n=270)",
        cm_out_path=RESULTS_DIR / "mobilenetv3_fp32_confusion_matrix.png",
    )
    print(
        f"  Accuracy: {mbv3_metrics['test_accuracy']:.4f} | "
        f"Macro-F1: {mbv3_metrics['macro_f1']:.4f} | "
        f"Worst-Class Recall: {mbv3_metrics['worst_class_recall']:.4f} "
        f"({mbv3_metrics['worst_recall_class']})"
    )

    # Log MobileNetV3Small FP32 misclassified test samples
    error_rows = []
    for idx in range(len(df_test)):
        t_id = int(y_true[idx])
        p_id = int(mbv3_pred[idx])
        if t_id != p_id:
            row = df_test.iloc[idx]
            error_rows.append(
                {
                    "file_path": row["file_path"],
                    "processed_file_path": row["processed_file_path"],
                    "true_class_id": t_id,
                    "true_class": CLASS_NAMES[t_id],
                    "pred_class_id": p_id,
                    "pred_class": CLASS_NAMES[p_id],
                    "confidence": float(mbv3_probs[idx, p_id]),
                    "true_class_prob": float(mbv3_probs[idx, t_id]),
                }
            )

    misclassified_cols = [
        "file_path",
        "processed_file_path",
        "true_class_id",
        "true_class",
        "pred_class_id",
        "pred_class",
        "confidence",
        "true_class_prob",
    ]
    df_errors = pd.DataFrame(error_rows, columns=misclassified_cols)
    errors_path = RESULTS_DIR / "fp32_misclassified.csv"
    df_errors.to_csv(errors_path, index=False)
    print(f"\nLogged {len(df_errors)} MobileNetV3Small FP32 misclassified sample(s) to {errors_path}")
    if not df_errors.empty:
        print(df_errors.to_string(index=False))

    eval_report = {
        "test_manifest": "data/manifests/test.csv",
        "num_classes": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "baseline_cnn_fp32": baseline_metrics,
        "mobilenetv3_fp32": mbv3_metrics,
        "mobilenetv3_misclassified_count": int(len(df_errors)),
        "mobilenetv3_misclassified_csv": str(errors_path.relative_to(PROJECT_ROOT)),
    }
    report_path = RESULTS_DIR / "fp32_eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)
    print(f"Saved evaluation report to {report_path}")


if __name__ == "__main__":
    main()
