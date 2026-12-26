"""Evaluate the unquantized FP32 TFLite model on the locked test manifest."""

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
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, load_manifest

SIC_ROOT = PROJECT_ROOT.parent
MODEL_PATH = SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite"
RESULTS_DIR = PROJECT_ROOT / "results" / "fp32"


def load_preprocessed_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax).set_label("Sample Count")
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        xlabel="Predicted Label",
        ylabel="True Label",
        title="MobileNetV3Small (TFLite FP32) - Test Confusion Matrix (n=270)",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
    threshold = cm.max() / 2 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_manifest("test")
    if len(df) != 270:
        raise ValueError(f"Expected 270 test rows, got {len(df)}")

    interpreter = tf.lite.Interpreter(model_path=str(MODEL_PATH))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_dtype = np.dtype(input_details[0]["dtype"])
    output_dtype = np.dtype(output_details[0]["dtype"])

    y_true = df["class_id"].to_numpy(dtype=np.int32)
    y_pred = []
    probabilities = []
    for path in df["resolved_path"]:
        tensor = load_preprocessed_image(path)
        if input_dtype != np.float32:
            tensor = tensor.astype(input_dtype)
        interpreter.set_tensor(input_details[0]["index"], tensor[np.newaxis])
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0]
        probabilities.append(output.astype(np.float32))
        y_pred.append(int(np.argmax(output)))

    y_pred_np = np.asarray(y_pred, dtype=np.int32)
    probs = np.asarray(probabilities, dtype=np.float32)
    accuracy = float(accuracy_score(y_true, y_pred_np))
    macro_f1 = float(f1_score(y_true, y_pred_np, average="macro"))
    report = classification_report(
        y_true, y_pred_np, labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES), output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred_np, labels=list(range(len(CLASS_NAMES))))

    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }
    macro_precision = float(report["macro avg"]["precision"])
    macro_recall = float(report["macro avg"]["recall"])

    cm_path = RESULTS_DIR / "fp32_tflite_confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)

    error_rows = []
    for index, (true_id, pred_id) in enumerate(zip(y_true, y_pred_np)):
        if true_id != pred_id:
            row = df.iloc[index]
            error_rows.append({
                "file_path": row["file_path"],
                "processed_file_path": row["processed_file_path"],
                "true_class_id": int(true_id),
                "true_class": CLASS_NAMES[int(true_id)],
                "pred_class_id": int(pred_id),
                "pred_class": CLASS_NAMES[int(pred_id)],
                "confidence": float(probs[index, pred_id]),
                "true_class_prob": float(probs[index, true_id]),
            })
    misclassified_path = RESULTS_DIR / "fp32_tflite_misclassified.csv"
    pd.DataFrame(error_rows).to_csv(misclassified_path, index=False)

    eval_report = {
        "model_type": "TFLite FP32",
        "model_path": str(MODEL_PATH),
        "test_manifest": "data/manifests/test.csv",
        "num_test_samples": int(len(df)),
        "class_names": list(CLASS_NAMES),
        "input_tensor": {
            "shape": input_details[0]["shape"].tolist(),
            "dtype": str(input_details[0]["dtype"]),
        },
        "output_tensor": {
            "shape": output_details[0]["shape"].tolist(),
            "dtype": str(output_details[0]["dtype"]),
        },
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_plot": str(cm_path.relative_to(PROJECT_ROOT)),
        "misclassified_count": len(error_rows),
        "misclassified_csv": str(misclassified_path.relative_to(PROJECT_ROOT)),
        "keras_fp32_reference": {
            "accuracy": 0.9963,
            "macro_f1": 0.9963,
        },
    }
    report_path = RESULTS_DIR / "fp32_tflite_eval_report.json"
    report_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()
