"""Train MobileNetV3Small (minimalistic=True, ReLU, no SE) and export 4 TFLite tiers.

Strictly keeps ``data/manifests/test.csv`` locked (trains on ``train.csv``,
monitors/validates on ``val.csv``, calibrates Full INT8 on ``calibration.csv``).
All existing standard MobileNetV3Small artifacts remain untouched.

Outputs (models/ gitignored):
- models/mobilenetv3_min_fp32.keras
- models/mobilenetv3_min_fp32_savedmodel/
- models/mobilenetv3_min_fp32.tflite
- models/mobilenetv3_min_fp16.tflite
- models/mobilenetv3_min_dynamic_int8.tflite
- models/mobilenetv3_min_full_int8.tflite

Tracked outputs:
- results/mobilenetv3_min/mobilenetv3_min_curves.png
- results/mobilenetv3_min/mobilenetv3_min_val_report.json
"""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    CLASS_NAMES,
    DEFAULT_SEED,
    IMAGE_SIZE,
    NUM_CLASSES,
    build_dataset,
    load_manifest,
)
from src.quantize_int8_full import _rel, _tensor_detail_dict, inspect_flatbuffer

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "mobilenetv3_min"
BATCH_SIZE = 32
INPUT_SHAPE = (*IMAGE_SIZE, 3)

KERAS_PATH = MODELS_DIR / "mobilenetv3_min_fp32.keras"
SAVEDMODEL_PATH = MODELS_DIR / "mobilenetv3_min_fp32_savedmodel"
FP32_TFLITE_PATH = MODELS_DIR / "mobilenetv3_min_fp32.tflite"
FP16_TFLITE_PATH = MODELS_DIR / "mobilenetv3_min_fp16.tflite"
DYN_INT8_TFLITE_PATH = MODELS_DIR / "mobilenetv3_min_dynamic_int8.tflite"
FULL_INT8_TFLITE_PATH = MODELS_DIR / "mobilenetv3_min_full_int8.tflite"
CURVES_PATH = RESULTS_DIR / "mobilenetv3_min_curves.png"
REPORT_PATH = RESULTS_DIR / "mobilenetv3_min_val_report.json"


def _load_rgb_float32(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 255.0)


def build_mv3_minimalistic(
    input_shape=INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV3Small(minimalistic=True) expecting [0, 255] float32 inputs."""
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        minimalistic=True,
        include_preprocessing=True,
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="input_rgb_0_255")
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv3_min_fp32")
    return model, backbone


def configure_phase2_fine_tuning(backbone: tf.keras.Model, unfreeze_fraction: float = 0.30) -> dict:
    """Unfreeze top ~30% of backbone layers while keeping ALL BatchNorm layers frozen."""
    backbone.trainable = True
    total_layers = len(backbone.layers)
    freeze_until = int(round(total_layers * (1.0 - unfreeze_fraction)))

    unfrozen_non_bn = 0
    frozen_bn = 0
    for idx, layer in enumerate(backbone.layers):
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
            frozen_bn += 1
        elif idx < freeze_until:
            layer.trainable = False
        else:
            layer.trainable = True
            unfrozen_non_bn += 1

    return {
        "total_backbone_layers": total_layers,
        "freeze_until_index": freeze_until,
        "unfrozen_non_bn_layers": unfrozen_non_bn,
        "frozen_bn_layers": frozen_bn,
    }


def _to_serializable_history(history_dict: dict) -> dict:
    return {k: [float(v) for v in vals] for k, vals in history_dict.items()}


def _best_metrics(history_dict: dict) -> dict:
    val_losses = [float(x) for x in history_dict["val_loss"]]
    val_accs = [float(x) for x in history_dict["val_accuracy"]]
    best_loss_idx = int(np.argmin(val_losses))
    best_acc_idx = int(np.argmax(val_accs))
    return {
        "epochs_run": len(val_losses),
        "best_val_loss": val_losses[best_loss_idx],
        "best_val_loss_epoch": best_loss_idx + 1,
        "val_accuracy_at_best_loss": val_accs[best_loss_idx],
        "best_val_accuracy": val_accs[best_acc_idx],
        "best_val_accuracy_epoch": best_acc_idx + 1,
    }


def plot_curves(history_p1: dict, history_p2: dict, out_path: Path) -> None:
    p1_len = len(history_p1["loss"])
    loss = history_p1["loss"] + history_p2["loss"]
    val_loss = history_p1["val_loss"] + history_p2["val_loss"]
    acc = history_p1["accuracy"] + history_p2["accuracy"]
    val_acc = history_p1["val_accuracy"] + history_p2["val_accuracy"]
    epochs = list(range(1, len(loss) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].plot(epochs, loss, label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", markersize=3)
    axes[0].axvline(x=p1_len + 0.5, color="crimson", linestyle="--", linewidth=1.2, label="Phase 2 Start")
    axes[0].set_title("MobileNetV3Small-Minimalistic (FP32) — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Crossentropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, acc, label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs, val_acc, label="Val Accuracy", marker="s", markersize=3)
    axes[1].axvline(x=p1_len + 0.5, color="crimson", linestyle="--", linewidth=1.2, label="Phase 2 Start")
    axes[1].set_title("MobileNetV3Small-Minimalistic (FP32) — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _compute_val_metrics(preds: list[int], y_true: np.ndarray) -> dict:
    preds_np = np.asarray(preds, dtype=np.int32)
    correct = int((preds_np == y_true).sum())
    total = int(len(y_true))
    per_class_recall = {}
    for cid, name in enumerate(CLASS_NAMES):
        mask = y_true == cid
        cls_total = int(mask.sum())
        cls_correct = int((preds_np[mask] == cid).sum())
        per_class_recall[name] = round(cls_correct / cls_total, 6) if cls_total else 0.0
    worst_class = min(per_class_recall, key=per_class_recall.get)
    pred_counts = {CLASS_NAMES[k]: int(v) for k, v in sorted(Counter(preds).items())}
    return {
        "manifest": "data/manifests/val.csv",
        "num_samples": total,
        "correct": correct,
        "val_accuracy": round(correct / total, 6),
        "per_class_recall": per_class_recall,
        "worst_class_recall": per_class_recall[worst_class],
        "worst_recall_class": worst_class,
        "predicted_class_distribution": pred_counts,
    }


def evaluate_keras_val(model: tf.keras.Model, val_images: list[np.ndarray], y_val: np.ndarray) -> dict:
    batch = np.stack(val_images, axis=0)
    probs = model.predict(batch, batch_size=BATCH_SIZE, verbose=0)
    preds = [int(x) for x in np.argmax(probs, axis=1)]
    return _compute_val_metrics(preds, y_val)


def evaluate_tflite_val(model_path: Path, val_images: list[np.ndarray], y_val: np.ndarray) -> dict:
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    in_dtype = np.dtype(in_detail["dtype"])
    in_scale, in_zp = in_detail["quantization"]
    out_dtype = np.dtype(out_detail["dtype"])
    out_scale, out_zp = out_detail["quantization"]

    preds = []
    for x in val_images:
        if np.issubdtype(in_dtype, np.integer):
            info = np.iinfo(in_dtype)
            inp = np.clip(np.round(x / in_scale + in_zp), info.min, info.max).astype(in_dtype)
        else:
            inp = x.astype(in_dtype)

        interpreter.set_tensor(in_detail["index"], inp[np.newaxis, ...])
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_detail["index"])[0]

        if np.issubdtype(out_dtype, np.integer) and out_scale not in (0, 0.0):
            probs = (raw_out.astype(np.float32) - out_zp) * out_scale
        else:
            probs = raw_out.astype(np.float32)

        preds.append(int(np.argmax(probs)))

    metrics = _compute_val_metrics(preds, y_val)
    metrics["input_details"] = [_tensor_detail_dict(d) for d in interpreter.get_input_details()]
    metrics["output_details"] = [_tensor_detail_dict(d) for d in interpreter.get_output_details()]
    return metrics


def main() -> None:
    tf.keras.utils.set_random_seed(DEFAULT_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Load Datasets (train.csv & val.csv ONLY; test.csv locked) ===")
    train_ds = build_dataset("train", batch_size=BATCH_SIZE, seed=DEFAULT_SEED)
    val_ds = build_dataset("val", batch_size=BATCH_SIZE, seed=DEFAULT_SEED)

    df_val = load_manifest("val")
    df_cal = load_manifest("calibration")
    if len(df_val) != 270 or len(df_cal) != 150:
        raise ValueError(f"Unexpected manifest sizes: val={len(df_val)}, cal={len(df_cal)}")

    val_images = [_load_rgb_float32(p) for p in df_val["resolved_path"]]
    y_val = df_val["class_id"].to_numpy(dtype=np.int32)
    cal_images = [_load_rgb_float32(p) for p in df_cal["resolved_path"]]

    # -------------------------------------------------------------------------
    # Step 2: Build & Two-Phase Train MobileNetV3Small (minimalistic=True)
    # -------------------------------------------------------------------------
    print("\n=== Step 2: Build & Phase 1 Head Warmup (MobileNetV3Small minimalistic=True) ===")
    model, backbone = build_mv3_minimalistic()
    backbone_ops = sorted({l.__class__.__name__ for l in backbone.layers})
    print(f"Backbone params: {backbone.count_params():,} | layer types: {backbone_ops}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    p1_fit = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
            )
        ],
        verbose=2,
    )
    p1_hist = _to_serializable_history(p1_fit.history)
    p1_summary = _best_metrics(p1_hist)
    print(f"Phase 1 summary: {p1_summary}")

    print("\n=== Step 3: Phase 2 Selective Fine-Tuning (top ~30%, all BN frozen) ===")
    ft_info = configure_phase2_fine_tuning(backbone, unfreeze_fraction=0.30)
    trainable_bns = [
        l.name for l in backbone.layers if isinstance(l, tf.keras.layers.BatchNormalization) and l.trainable
    ]
    assert not trainable_bns, f"BatchNorm layers must stay frozen: {trainable_bns}"
    print(f"Fine-tuning config: {ft_info}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    p2_fit = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
            ),
        ],
        verbose=2,
    )
    p2_hist = _to_serializable_history(p2_fit.history)
    p2_summary = _best_metrics(p2_hist)
    print(f"Phase 2 summary: {p2_summary}")

    model.save(KERAS_PATH)
    model.save(SAVEDMODEL_PATH, save_format="tf")
    plot_curves(p1_hist, p2_hist, CURVES_PATH)
    print(f"Saved {_rel(KERAS_PATH)}, {_rel(SAVEDMODEL_PATH)}, and {_rel(CURVES_PATH)}")

    # -------------------------------------------------------------------------
    # Step 4: Export all 4 TFLite variants
    # -------------------------------------------------------------------------
    print("\n=== Step 4: Exporting 4 TFLite Variants ===")

    # FP32 TFLite
    c_fp32 = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_PATH))
    c_fp32.optimizations = []
    FP32_TFLITE_PATH.write_bytes(c_fp32.convert())

    # FP16 TFLite
    c_fp16 = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_PATH))
    c_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
    c_fp16.target_spec.supported_types = [tf.float16]
    FP16_TFLITE_PATH.write_bytes(c_fp16.convert())

    # Dynamic INT8 TFLite
    c_dyn = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_PATH))
    c_dyn.optimizations = [tf.lite.Optimize.DEFAULT]
    DYN_INT8_TFLITE_PATH.write_bytes(c_dyn.convert())

    # Full Integer INT8 TFLite (150 calibration.csv images, strict int8 I/O)
    def representative_dataset():
        for img in cal_images:
            yield [img[np.newaxis, ...]]

    c_full = tf.lite.TFLiteConverter.from_saved_model(str(SAVEDMODEL_PATH))
    c_full.optimizations = [tf.lite.Optimize.DEFAULT]
    c_full.representative_dataset = representative_dataset
    c_full.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c_full.inference_input_type = tf.int8
    c_full.inference_output_type = tf.int8
    FULL_INT8_TFLITE_PATH.write_bytes(c_full.convert())

    # -------------------------------------------------------------------------
    # Step 5: Evaluate all 5 variants strictly on val.csv
    # -------------------------------------------------------------------------
    print("\n=== Step 5: Evaluating All 5 Variants on val.csv (n=270) ===")
    fp32_bytes = FP32_TFLITE_PATH.stat().st_size

    keras_val = evaluate_keras_val(model, val_images, y_val)
    print(
        f"  Keras FP32    : {keras_val['correct']}/270 ({keras_val['val_accuracy']*100:.2f}%) | "
        f"inclusion={keras_val['per_class_recall']['inclusion']*100:.1f}% | "
        f"rolled-in_scale={keras_val['per_class_recall']['rolled-in_scale']*100:.1f}%"
    )

    variants = {}
    for key, label, path in [
        ("fp32_tflite", "TFLite FP32", FP32_TFLITE_PATH),
        ("fp16_tflite", "TFLite FP16", FP16_TFLITE_PATH),
        ("dynamic_int8_tflite", "Dynamic INT8", DYN_INT8_TFLITE_PATH),
        ("full_int8_tflite", "Full INT8", FULL_INT8_TFLITE_PATH),
    ]:
        sz = path.stat().st_size
        fb = inspect_flatbuffer(path)
        ev = evaluate_tflite_val(path, val_images, y_val)
        ratio = round(fp32_bytes / sz, 6)
        red_pct = round((1.0 - sz / fp32_bytes) * 100.0, 3)
        variants[key] = {
            "label": label,
            "model_path": _rel(path),
            "size_bytes": sz,
            "size_mb": round(sz / 1_000_000, 3),
            "size_mib": round(sz / (1024 * 1024), 3),
            "compression_ratio_vs_fp32_tflite": ratio,
            "size_reduction_percent": red_pct,
            "flatbuffer_verification": fb,
            "val_evaluation": ev,
        }
        print(
            f"  {label:14s}: {sz:,} B ({sz/1e6:.3f} MB / {sz/(1024*1024):.3f} MiB, {ratio:.2f}x) | "
            f"f32_tensors={fb['float32_tensor_count']} | "
            f"val={ev['correct']}/270 ({ev['val_accuracy']*100:.2f}%) | "
            f"inclusion={ev['per_class_recall']['inclusion']*100:.1f}% | "
            f"rolled-in_scale={ev['per_class_recall']['rolled-in_scale']*100:.1f}% | "
            f"worst={ev['worst_class_recall']*100:.1f}% ({ev['worst_recall_class']})"
        )

    report = {
        "architecture": "MobileNetV3Small (minimalistic=True, ReLU, no SE)",
        "reference": "Howard et al., 2019 — Searching for MobileNetV3",
        "seed": DEFAULT_SEED,
        "batch_size": BATCH_SIZE,
        "image_size": list(IMAGE_SIZE),
        "num_classes": NUM_CLASSES,
        "backbone_params": int(backbone.count_params()),
        "backbone_layer_types": backbone_ops,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "evaluation_split": "data/manifests/val.csv (test.csv remains locked)",
        "calibration_manifest": "data/manifests/calibration.csv",
        "calibration_samples": len(cal_images),
        "artifacts": {
            "keras_fp32": _rel(KERAS_PATH),
            "savedmodel_fp32": _rel(SAVEDMODEL_PATH),
            "curves_plot": _rel(CURVES_PATH),
        },
        "training": {
            "phase1_summary": p1_summary,
            "phase1_history": p1_hist,
            "phase2_fine_tuning_config": ft_info,
            "phase2_summary": p2_summary,
            "phase2_history": p2_hist,
        },
        "keras_fp32_val": keras_val,
        "tflite_variants": variants,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report to {_rel(REPORT_PATH)}")
    print("Note: test.csv was NOT evaluated (remains locked).")


if __name__ == "__main__":
    main()
