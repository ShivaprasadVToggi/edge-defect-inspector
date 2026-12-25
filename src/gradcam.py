"""Phase 3: Generate Grad-CAM visual audits for MobileNetV3Small (FP32).

Handles the nested MobileNetV3Small backbone by calling ``backbone(x, training=False)``
inside ``tf.GradientTape`` and watching its final 4D convolutional feature tensor
through the classification head (avoiding ``Graph disconnected`` errors).

Saves:
- results/gradcam_fp32_samples.png  (2 test images per class = 12 samples, Original | Overlay)
- results/gradcam_fp32_errors.png   (all misclassified test samples, if any)
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, IMAGE_SIZE, load_manifest

MODEL_PATH = PROJECT_ROOT / "models" / "mobilenetv3_fp32.keras"
RESULTS_DIR = PROJECT_ROOT / "results"
MISCLASSIFIED_CSV = RESULTS_DIR / "fp32_misclassified.csv"


def load_rgb_image_0_255(path: str | Path) -> np.ndarray:
    """Load an image as float32 RGB in [0, 255] resized to 224x224."""
    img_bytes = tf.io.read_file(str(path))
    img = tf.io.decode_image(img_bytes, channels=3, expand_animations=False)
    img = tf.ensure_shape(img, [None, None, 3])
    img = tf.image.resize(img, IMAGE_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.clip_by_value(tf.cast(img, tf.float32), 0.0, 255.0)
    return img.numpy()


def extract_backbone_and_head(model: tf.keras.Model) -> tuple[tf.keras.Model, list[tf.keras.layers.Layer]]:
    """Separate the nested MobileNetV3Small backbone from the top classification head."""
    backbone_idx = None
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model):
            backbone_idx = idx
            break
    if backbone_idx is None:
        raise ValueError("Could not locate nested backbone sub-model inside Keras model.")

    backbone = model.layers[backbone_idx]
    head_layers = model.layers[backbone_idx + 1 :]
    if not head_layers:
        raise ValueError("No classification head layers found after nested backbone.")
    if len(backbone.output_shape) != 4:
        raise ValueError(f"Expected 4D spatial output from backbone, got shape {backbone.output_shape}")
    return backbone, head_layers


def compute_gradcam(
    backbone: tf.keras.Model,
    head_layers: list[tf.keras.layers.Layer],
    img_rgb_0_255: np.ndarray,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute normalized Grad-CAM heatmap (224x224 in [0, 1]) for a single RGB image."""
    img_batch = tf.convert_to_tensor(img_rgb_0_255[None, ...], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_maps = backbone(img_batch, training=False)
        tape.watch(conv_maps)

        x = conv_maps
        for layer in head_layers:
            if isinstance(layer, tf.keras.layers.Dropout):
                x = layer(x, training=False)
            else:
                x = layer(x)
        preds = x

        pred_idx = int(tf.argmax(preds[0]).numpy())
        confidence = float(preds[0, pred_idx].numpy())
        cls_idx = pred_idx if target_class is None else int(target_class)
        class_score = preds[:, cls_idx]

    grads = tape.gradient(class_score, conv_maps)
    if grads is None:
        raise RuntimeError("Gradient computation returned None — check backbone/head connectivity.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_maps[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0).numpy()

    max_val = float(heatmap.max())
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)

    heatmap_resized = cv2.resize(
        heatmap.astype(np.float32),
        (IMAGE_SIZE[1], IMAGE_SIZE[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return heatmap_resized, pred_idx, confidence


def overlay_gradcam(img_rgb_0_255: np.ndarray, heatmap_0_1: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend JET Grad-CAM heatmap onto the original uint8 RGB image."""
    base_u8 = np.clip(img_rgb_0_255, 0, 255).astype(np.uint8)
    heat_u8 = np.clip(heatmap_0_1 * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(base_u8, 1.0 - alpha, colored_rgb, alpha, 0)
    return blended


def render_pair_grid(records: list[dict], title: str, out_path: Path, pairs_per_row: int = 2) -> None:
    """Render Original | Grad-CAM Overlay side-by-side pairs in a clean grid."""
    n = len(records)
    rows = int(np.ceil(n / pairs_per_row))
    cols = pairs_per_row * 2
    fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=(cols * 3.1, rows * 3.3))

    for idx in range(rows * pairs_per_row):
        r = idx // pairs_per_row
        c = (idx % pairs_per_row) * 2
        ax_orig = axes[r, c]
        ax_cam = axes[r, c + 1]

        if idx >= n:
            ax_orig.axis("off")
            ax_cam.axis("off")
            continue

        rec = records[idx]
        is_correct = rec["true_class"] == rec["pred_class"]
        title_color = "darkgreen" if is_correct else "crimson"

        ax_orig.imshow(np.clip(rec["image"], 0, 255).astype(np.uint8))
        ax_orig.set_title(
            f"Original\nTrue: {rec['true_class']}",
            fontsize=8.5,
        )
        ax_orig.axis("off")

        ax_cam.imshow(rec["overlay"])
        ax_cam.set_title(
            f"Grad-CAM\nPred: {rec['pred_class']} ({rec['confidence'] * 100:.1f}%)",
            fontsize=8.5,
            color=title_color,
        )
        ax_cam.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    backbone, head_layers = extract_backbone_and_head(model)
    print(f"Loaded {MODEL_PATH.name} | backbone='{backbone.name}' output_shape={backbone.output_shape}")

    df_test = load_manifest("test")

    # 1. Select 2 deterministic test samples per defect class (12 total)
    sample_records = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        subset = df_test[df_test["class_id"] == class_id].sort_values("processed_file_path").head(2)
        for _, row in subset.iterrows():
            img = load_rgb_image_0_255(row["resolved_path"])
            heatmap, pred_idx, conf = compute_gradcam(backbone, head_layers, img, target_class=None)
            sample_records.append(
                {
                    "image": img,
                    "overlay": overlay_gradcam(img, heatmap),
                    "true_class": class_name,
                    "pred_class": CLASS_NAMES[pred_idx],
                    "confidence": conf,
                }
            )

    samples_out = RESULTS_DIR / "gradcam_fp32_samples.png"
    render_pair_grid(
        sample_records,
        title="MobileNetV3Small (FP32) — Grad-CAM Audit (2 Test Samples / Class)",
        out_path=samples_out,
        pairs_per_row=2,
    )
    print(f"Saved 12-sample Grad-CAM grid to {samples_out}")

    # 2. Generate error Grad-CAM grid if fp32_misclassified.csv has any rows
    if MISCLASSIFIED_CSV.is_file():
        df_err = pd.read_csv(MISCLASSIFIED_CSV)
        if not df_err.empty:
            error_records = []
            for _, row in df_err.iterrows():
                proc_path = PROJECT_ROOT / str(row["processed_file_path"]).strip()
                raw_path = PROJECT_ROOT / str(row["file_path"]).strip()
                img_path = proc_path if proc_path.is_file() else raw_path
                img = load_rgb_image_0_255(img_path)
                heatmap, pred_idx, conf = compute_gradcam(backbone, head_layers, img, target_class=None)
                error_records.append(
                    {
                        "image": img,
                        "overlay": overlay_gradcam(img, heatmap),
                        "true_class": str(row["true_class"]),
                        "pred_class": CLASS_NAMES[pred_idx],
                        "confidence": conf,
                    }
                )

            errors_out = RESULTS_DIR / "gradcam_fp32_errors.png"
            render_pair_grid(
                error_records,
                title=f"MobileNetV3Small (FP32) — Grad-CAM on Misclassified Test Samples (n={len(error_records)})",
                out_path=errors_out,
                pairs_per_row=1 if len(error_records) == 1 else 2,
            )
            print(f"Saved {len(error_records)} misclassified Grad-CAM image(s) to {errors_out}")
        else:
            print("No misclassified FP32 test samples found — skipping gradcam_fp32_errors.png.")
    else:
        print(f"{MISCLASSIFIED_CSV} not found — run src/evaluate_fp32.py first to generate error Grad-CAM.")


if __name__ == "__main__":
    main()
