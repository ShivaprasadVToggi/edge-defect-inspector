"""Part 2: Train Baseline 3-Layer CNN and Two-Phase MobileNetV3Small (FP32).

Trains deterministically on ``train.csv`` and ``val.csv`` ONLY.
``test.csv`` remains locked until Part 3 evaluation & quantization benchmarking.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (
    DEFAULT_SEED,
    IMAGE_SIZE,
    NUM_CLASSES,
    build_dataset,
    verify_manifests,
)

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
BATCH_SIZE = 32
INPUT_SHAPE = (*IMAGE_SIZE, 3)


def build_baseline_cnn(input_shape=INPUT_SHAPE, num_classes: int = NUM_CLASSES) -> tf.keras.Model:
    """Build 3-layer custom Baseline CNN with internal [0, 255] -> [0, 1] rescaling."""
    layers = [tf.keras.layers.Rescaling(1.0 / 255.0, input_shape=input_shape, name="rescale_0_1")]

    for idx, filters in enumerate((32, 64, 128), start=1):
        layers.extend(
            [
                tf.keras.layers.Conv2D(
                    filters,
                    kernel_size=3,
                    padding="same",
                    name=f"conv_{idx}",
                ),
                tf.keras.layers.ReLU(name=f"relu_{idx}"),
                tf.keras.layers.MaxPooling2D(pool_size=2, name=f"pool_{idx}"),
            ]
        )

    layers.extend(
        [
            tf.keras.layers.GlobalAveragePooling2D(name="gap"),
            tf.keras.layers.Dropout(0.3, name="dropout"),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions"),
        ]
    )

    return tf.keras.Sequential(layers, name="baseline_cnn_fp32")


def build_mobilenetv3_small(
    input_shape=INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Build MobileNetV3Small classifier (expects [0, 255] float32 inputs)."""
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="input_rgb_0_255")
    x = backbone(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv3_small_fp32")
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


def plot_baseline_curves(history: dict, out_path: Path) -> None:
    epochs = list(range(1, len(history["loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3)
    axes[0].set_title("Baseline CNN — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Crossentropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["accuracy"], label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Accuracy", marker="s", markersize=3)
    axes[1].set_title("Baseline CNN — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_mobilenetv3_curves(history_p1: dict, history_p2: dict, out_path: Path) -> None:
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
    axes[0].set_title("MobileNetV3Small (FP32) — Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Sparse Categorical Crossentropy")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, acc, label="Train Accuracy", marker="o", markersize=3)
    axes[1].plot(epochs, val_acc, label="Val Accuracy", marker="s", markersize=3)
    axes[1].axvline(x=p1_len + 0.5, color="crimson", linestyle="--", linewidth=1.2, label="Phase 2 Start")
    axes[1].set_title("MobileNetV3Small (FP32) — Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Baseline CNN and/or MobileNetV3Small (FP32).")
    parser.add_argument(
        "--baseline-only",
        action="store_true",
        help="Retrain only the 3-layer Baseline CNN and preserve existing MobileNetV3Small artifacts/history.",
    )
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(DEFAULT_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Verify Manifests ===")
    manifest_summary = verify_manifests(require_processed=True)
    for split_name, info in manifest_summary.items():
        print(
            f"  {split_name}: {info['count']}/{info['expected']} rows | "
            f"missing_processed={info['missing_processed']} | missing_both={info['missing_both']}"
        )

    print("\n=== Step 2: Build tf.data Pipelines (train & val ONLY) ===")
    train_ds = build_dataset("train", batch_size=BATCH_SIZE, seed=DEFAULT_SEED)
    val_ds = build_dataset("val", batch_size=BATCH_SIZE, seed=DEFAULT_SEED)

    # -------------------------------------------------------------------------
    # Model 1: 3-Layer Custom Baseline CNN (without BatchNormalization)
    # -------------------------------------------------------------------------
    print("\n=== Step 3: Train Model 1 — Baseline 3-Layer CNN ===")
    tf.keras.utils.set_random_seed(DEFAULT_SEED)
    baseline_model = build_baseline_cnn()
    baseline_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    baseline_model.summary()

    baseline_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    baseline_fit = baseline_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=35,
        callbacks=baseline_callbacks,
        verbose=2,
    )
    baseline_hist = _to_serializable_history(baseline_fit.history)
    baseline_summary = _best_metrics(baseline_hist)

    baseline_path = MODELS_DIR / "baseline_cnn_fp32.keras"
    baseline_model.save(baseline_path)
    plot_baseline_curves(baseline_hist, RESULTS_DIR / "baseline_cnn_curves.png")
    print(f"Saved Baseline CNN to {baseline_path}")
    print(f"Baseline CNN summary: {baseline_summary}")

    history_path = RESULTS_DIR / "training_history.json"
    baseline_entry = {
        "summary": baseline_summary,
        "history": baseline_hist,
        "model_path": str(baseline_path.relative_to(PROJECT_ROOT)),
    }

    if args.baseline_only:
        if history_path.is_file():
            with open(history_path, "r", encoding="utf-8") as f:
                combined_report = json.load(f)
        else:
            combined_report = {
                "seed": DEFAULT_SEED,
                "batch_size": BATCH_SIZE,
                "image_size": list(IMAGE_SIZE),
                "num_classes": NUM_CLASSES,
                "manifest_verification": manifest_summary,
            }
        combined_report["baseline_cnn"] = baseline_entry
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(combined_report, f, indent=2)
        print(f"\nUpdated ONLY baseline_cnn section in {history_path}")
        print("Existing MobileNetV3Small artifacts and history left untouched.")
        print("Note: test.csv was NOT evaluated (kept locked until Part 3).")
        return

    # -------------------------------------------------------------------------
    # Model 2: Two-Phase MobileNetV3Small (FP32)
    # -------------------------------------------------------------------------
    print("\n=== Step 4: Train Model 2 — MobileNetV3Small (Phase 1: Head Warmup) ===")
    tf.keras.utils.set_random_seed(DEFAULT_SEED)
    mbv3_model, backbone = build_mobilenetv3_small()
    mbv3_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    mbv3_model.summary()

    p1_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    p1_fit = mbv3_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=p1_callbacks,
        verbose=2,
    )
    p1_hist = _to_serializable_history(p1_fit.history)
    p1_summary = _best_metrics(p1_hist)
    print(f"MobileNetV3Small Phase 1 summary: {p1_summary}")

    print("\n=== Step 5: Train Model 2 — MobileNetV3Small (Phase 2: Fine-Tuning) ===")
    ft_info = configure_phase2_fine_tuning(backbone, unfreeze_fraction=0.30)
    print(f"Fine-tuning layer configuration: {ft_info}")

    # Verify explicitly that zero BatchNormalization layers are trainable
    trainable_bns = [
        l.name for l in backbone.layers if isinstance(l, tf.keras.layers.BatchNormalization) and l.trainable
    ]
    assert not trainable_bns, f"BatchNorm layers must remain frozen, found trainable: {trainable_bns}"

    mbv3_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    p2_callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    p2_fit = mbv3_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=p2_callbacks,
        verbose=2,
    )
    p2_hist = _to_serializable_history(p2_fit.history)
    p2_summary = _best_metrics(p2_hist)
    print(f"MobileNetV3Small Phase 2 summary: {p2_summary}")

    mbv3_keras_path = MODELS_DIR / "mobilenetv3_fp32.keras"
    mbv3_savedmodel_path = MODELS_DIR / "mobilenetv3_fp32_savedmodel"
    mbv3_model.save(mbv3_keras_path)
    mbv3_model.save(mbv3_savedmodel_path, save_format="tf")
    plot_mobilenetv3_curves(p1_hist, p2_hist, RESULTS_DIR / "mobilenetv3_curves.png")
    print(f"Saved MobileNetV3Small Keras model to {mbv3_keras_path}")
    print(f"Saved MobileNetV3Small SavedModel to {mbv3_savedmodel_path}")

    # -------------------------------------------------------------------------
    # Save training history & summaries
    # -------------------------------------------------------------------------
    combined_report = {
        "seed": DEFAULT_SEED,
        "batch_size": BATCH_SIZE,
        "image_size": list(IMAGE_SIZE),
        "num_classes": NUM_CLASSES,
        "manifest_verification": manifest_summary,
        "baseline_cnn": {
            "summary": baseline_summary,
            "history": baseline_hist,
            "model_path": str(baseline_path.relative_to(PROJECT_ROOT)),
        },
        "mobilenetv3_small": {
            "phase1_summary": p1_summary,
            "phase1_history": p1_hist,
            "phase2_fine_tuning_config": ft_info,
            "phase2_summary": p2_summary,
            "phase2_history": p2_hist,
            "keras_path": str(mbv3_keras_path.relative_to(PROJECT_ROOT)),
            "savedmodel_path": str(mbv3_savedmodel_path.relative_to(PROJECT_ROOT)),
        },
    }

    history_path = RESULTS_DIR / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(combined_report, f, indent=2)
    print(f"\nSaved training history JSON to {history_path}")
    print("Note: test.csv was NOT evaluated (kept locked until Part 3).")


if __name__ == "__main__":
    main()
