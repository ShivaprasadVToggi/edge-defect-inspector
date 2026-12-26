"""Evaluate the Dynamic-range INT8 TFLite model on the locked test manifest."""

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
MODEL_PATH = SIC_ROOT / "model-artifacts" / "int8_dynamic" / "mobilenetv3_int8_dynamic.tflite"
RESULTS_DIR = PROJECT_ROOT / "results" / "int8_dynamic"


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax).set_label("Sample Count")
    ax.set(xticks=np.arange(6), yticks=np.arange(6), xticklabels=CLASS_NAMES,
           yticklabels=CLASS_NAMES, xlabel="Predicted Label", ylabel="True Label",
           title="MobileNetV3Small (Dynamic INT8) - Test Confusion Matrix (n=270)")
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

    y_true = df["class_id"].to_numpy(dtype=np.int32)
    y_pred = []
    probabilities = []
    for path in df["resolved_path"]:
        image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        tensor = np.asarray(image, dtype=np.float32).astype(np.dtype(input_details[0]["dtype"]))
        interpreter.set_tensor(input_details[0]["index"], tensor[np.newaxis])
        interpreter.invoke()
        output = interpreter.get_tensor(output_details[0]["index"])[0].astype(np.float32)
        probabilities.append(output)
        y_pred.append(int(np.argmax(output)))

    y_pred_np = np.asarray(y_pred, dtype=np.int32)
    probs = np.asarray(probabilities)
    accuracy = float(accuracy_score(y_true, y_pred_np))
    macro_f1 = float(f1_score(y_true, y_pred_np, average="macro"))
    report = classification_report(
        y_true, y_pred_np, labels=list(range(6)), target_names=list(CLASS_NAMES),
        output_dict=True, zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred_np, labels=list(range(6)))
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
            "support": int(report[name]["support"]),
        }
        for name in CLASS_NAMES
    }

    cm_path = RESULTS_DIR / "int8_dynamic_confusion_matrix.png"
    plot_confusion_matrix(cm, cm_path)
    errors = []
    for index, (true_id, pred_id) in enumerate(zip(y_true, y_pred_np)):
        if true_id != pred_id:
            row = df.iloc[index]
            errors.append({
                "file_path": row["file_path"],
                "processed_file_path": row["processed_file_path"],
                "true_class_id": int(true_id),
                "true_class": CLASS_NAMES[int(true_id)],
                "pred_class_id": int(pred_id),
                "pred_class": CLASS_NAMES[int(pred_id)],
                "confidence": float(probs[index, pred_id]),
                "true_class_prob": float(probs[index, true_id]),
            })
    misclassified_path = RESULTS_DIR / "int8_dynamic_misclassified.csv"
    pd.DataFrame(errors).to_csv(misclassified_path, index=False)

    worst_class = min(CLASS_NAMES, key=lambda name: per_class[name]["recall"])
    eval_report = {
        "model_type": "TFLite Dynamic-range INT8",
        "model_path": str(MODEL_PATH),
        "test_manifest": "data/manifests/test.csv",
        "num_test_samples": int(len(df)),
        "class_names": list(CLASS_NAMES),
        "input_tensor": {"shape": input_details[0]["shape"].tolist(), "dtype": str(input_details[0]["dtype"])},
        "output_tensor": {"shape": output_details[0]["shape"].tolist(), "dtype": str(output_details[0]["dtype"])},
        "accuracy": accuracy,
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": macro_f1,
        "worst_class_recall": per_class[worst_class]["recall"],
        "worst_recall_class": worst_class,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "misclassified_count": len(errors),
        "misclassified_csv": str(misclassified_path.relative_to(PROJECT_ROOT)),
        "confusion_matrix_plot": str(cm_path.relative_to(PROJECT_ROOT)),
    }
    (RESULTS_DIR / "int8_dynamic_eval_report.json").write_text(
        json.dumps(eval_report, indent=2), encoding="utf-8"
    )
    print(json.dumps(eval_report, indent=2))


if __name__ == "__main__":
    main()
