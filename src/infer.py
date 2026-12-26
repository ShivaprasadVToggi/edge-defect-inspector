"""Unified TFLite inference & Grad-CAM wrapper for the Edge Defect Inspector.

Designed to be called directly by ``app/app.py`` (Gradio) or CLI smoke tests.
Features:
- Registry for all 9 TFLite variants + mapped Keras checkpoints for Grad-CAM
- Deterministic class-label loading directly from ``data/manifests/train.csv``
  (fallback: ``results/fp32_eval_report.json``)
- Module-level caching of ``tf.lite.Interpreter`` (``num_threads=4``) and
  Keras Grad-CAM backbones (with per-interpreter thread lock for Gradio safety)
- Safe RGB sanitization (grayscale, RGBA, PIL, numpy, or path) -> ``(1, 224, 224, 3)``
  ``float32`` in ``[0.0, 255.0]``
- Dynamic affine ``int8`` / ``int16`` / ``float32`` quantization & dequantization
- Pure ``interpreter.invoke()`` timing via ``time.perf_counter()`` (excluding
  image preprocessing and Grad-CAM generation)
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gradcam import compute_gradcam, extract_backbone_and_head, overlay_gradcam

IMAGE_SIZE = (224, 224)
NUM_THREADS = 4
MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_TRAIN = PROJECT_ROOT / "data" / "manifests" / "train.csv"
FP32_EVAL_JSON = PROJECT_ROOT / "results" / "fp32_eval_report.json"

DEFAULT_LEFT_KEY = "MV3Small — TFLite FP32"
DEFAULT_RIGHT_KEY = "MV3Small-Min — TFLite FP16"

# Clean human-readable registry covering all 9 TFLite variants
MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "MV3Small — TFLite FP32": {
        "tflite_path": MODELS_DIR / "mobilenetv3_fp32.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_fp32.keras",
        "family": "standard",
        "description": "Standard MobileNetV3Small unquantized FP32 reference (3.76 MB)",
    },
    "MV3Small — TFLite FP16": {
        "tflite_path": MODELS_DIR / "mobilenetv3_fp16.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_fp32.keras",
        "family": "standard",
        "description": "Standard MobileNetV3Small FP16 weight quantization (1.94 MB)",
    },
    "MV3Small — Dynamic INT8": {
        "tflite_path": MODELS_DIR / "mobilenetv3_int8_dynamic.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_fp32.keras",
        "family": "standard",
        "description": "Standard MobileNetV3Small dynamic-range INT8 (1.13 MB)",
    },
    "MV3Small — Full INT8": {
        "tflite_path": MODELS_DIR / "mobilenetv3_full_int8.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_fp32.keras",
        "family": "standard",
        "description": "Standard MobileNetV3Small Full INT8 PTQ baseline (1.24 MB, Hard-Swish collapse)",
    },
    "MV3Small-Min — TFLite FP32": {
        "tflite_path": MODELS_DIR / "mobilenetv3_min_fp32.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_min_fp32.keras",
        "family": "minimalistic",
        "description": "Minimalistic MobileNetV3Small (ReLU, no SE) FP32 (1.73 MB)",
    },
    "MV3Small-Min — TFLite FP16": {
        "tflite_path": MODELS_DIR / "mobilenetv3_min_fp16.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_min_fp32.keras",
        "family": "minimalistic",
        "description": "Pareto Winner — Minimalistic FP16 (0.90 MB, ~0.85 ms, 99.63% acc)",
    },
    "MV3Small-Min — Dynamic INT8": {
        "tflite_path": MODELS_DIR / "mobilenetv3_min_dynamic_int8.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_min_fp32.keras",
        "family": "minimalistic",
        "description": "Minimalistic dynamic-range INT8 (0.55 MB)",
    },
    "MV3Small-Min — Full INT8": {
        "tflite_path": MODELS_DIR / "mobilenetv3_min_full_int8.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_min_fp32.keras",
        "family": "minimalistic",
        "description": "Minimalistic Full INT8 (0.62 MB, ~0.92 ms, 117x faster than std Full INT8)",
    },
    "MV3Small-Min — Strict INT16×8": {
        "tflite_path": MODELS_DIR / "mobilenetv3_min_int16x8.tflite",
        "keras_path": MODELS_DIR / "mobilenetv3_min_fp32.keras",
        "family": "minimalistic",
        "description": "Pure-Integer Winner — Strict INT16x8 int16 I/O (0.70 MB, 0 float32 tensors, 95.56% acc)",
    },
}

# Module-level caches
_CLASS_NAMES_CACHE: tuple[str, ...] | None = None
_INTERPRETER_CACHE: dict[str, dict[str, Any]] = {}
_GRADCAM_CACHE: dict[Path, tuple[tf.keras.Model, list[tf.keras.layers.Layer]]] = {}
_CACHE_LOCK = threading.Lock()


def load_class_names() -> tuple[str, ...]:
    """Load class names deterministically in class_id order (0..5)."""
    global _CLASS_NAMES_CACHE
    if _CLASS_NAMES_CACHE is not None:
        return _CLASS_NAMES_CACHE

    if MANIFEST_TRAIN.is_file():
        df = pd.read_csv(MANIFEST_TRAIN, usecols=["class_id", "class"])
        mapping = (
            df.drop_duplicates(subset=["class_id"])
            .sort_values("class_id")
            .reset_index(drop=True)
        )
        ids = mapping["class_id"].astype(int).tolist()
        if ids != list(range(len(ids))):
            raise ValueError(f"Non-contiguous class_ids in {MANIFEST_TRAIN}: {ids}")
        _CLASS_NAMES_CACHE = tuple(mapping["class"].astype(str).tolist())
        return _CLASS_NAMES_CACHE

    if FP32_EVAL_JSON.is_file():
        report = json.loads(FP32_EVAL_JSON.read_text(encoding="utf-8"))
        _CLASS_NAMES_CACHE = tuple(str(x) for x in report["class_names"])
        return _CLASS_NAMES_CACHE

    raise FileNotFoundError(
        f"Cannot load class names: neither {MANIFEST_TRAIN} nor {FP32_EVAL_JSON} exists."
    )


def list_available_models() -> list[str]:
    """Return registry keys whose .tflite artifact exists locally."""
    return [k for k, meta in MODEL_REGISTRY.items() if Path(meta["tflite_path"]).is_file()]


def get_model_size_mb(model_key: str) -> float:
    path = Path(MODEL_REGISTRY[model_key]["tflite_path"])
    return round(path.stat().st_size / 1_000_000, 3)


def preprocess_pil(image: Image.Image | str | Path | np.ndarray) -> np.ndarray:
    """Sanitize input image into a (1, 224, 224, 3) float32 tensor in [0.0, 255.0].

    Handles ``PIL.Image``, file paths, and ``np.ndarray`` inputs including
    grayscale (L / 2D) and RGBA/LA images safely.
    """
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image)
    elif isinstance(image, Image.Image):
        pil_img = image
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            pil_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        elif arr.ndim == 3:
            if arr.dtype != np.uint8:
                if float(arr.max()) <= 1.0 and float(arr.min()) >= 0.0:
                    arr = np.round(arr * 255.0).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr)
        else:
            raise ValueError(f"Unsupported numpy image shape: {arr.shape}")
    else:
        raise TypeError(f"Unsupported image input type: {type(image)!r}")

    rgb = pil_img.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr_f32 = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 255.0)
    return arr_f32[np.newaxis, ...]


def _get_cached_interpreter(model_key: str) -> dict[str, Any]:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model key {model_key!r}. Valid keys: {list(MODEL_REGISTRY.keys())}"
        )

    with _CACHE_LOCK:
        if model_key in _INTERPRETER_CACHE:
            return _INTERPRETER_CACHE[model_key]

        meta = MODEL_REGISTRY[model_key]
        tflite_path = Path(meta["tflite_path"])
        if not tflite_path.is_file():
            raise FileNotFoundError(f"TFLite model missing for {model_key!r}: {tflite_path}")

        interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=NUM_THREADS)
        interpreter.allocate_tensors()
        in_detail = interpreter.get_input_details()[0]
        out_detail = interpreter.get_output_details()[0]
        size_bytes = tflite_path.stat().st_size

        entry = {
            "interpreter": interpreter,
            "in_detail": in_detail,
            "out_detail": out_detail,
            "lock": threading.Lock(),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / 1_000_000, 3),
            "size_mib": round(size_bytes / (1024 * 1024), 3),
            "io_dtype": f"in={np.dtype(in_detail['dtype'])}, out={np.dtype(out_detail['dtype'])}",
        }
        _INTERPRETER_CACHE[model_key] = entry
        return entry


def _get_cached_gradcam(keras_path: Path) -> tuple[tf.keras.Model, list[tf.keras.layers.Layer]] | None:
    if not keras_path.is_file():
        return None
    resolved = keras_path.resolve()
    with _CACHE_LOCK:
        if resolved in _GRADCAM_CACHE:
            return _GRADCAM_CACHE[resolved]
        model = tf.keras.models.load_model(resolved, compile=False)
        backbone, head_layers = extract_backbone_and_head(model)
        _GRADCAM_CACHE[resolved] = (backbone, head_layers)
        return _GRADCAM_CACHE[resolved]


def _quantize_input(batch_f32: np.ndarray, in_detail: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(in_detail["dtype"])
    if np.issubdtype(dtype, np.integer):
        scale, zp = in_detail["quantization"]
        info = np.iinfo(dtype)
        return np.clip(np.round(batch_f32 / scale + zp), info.min, info.max).astype(dtype)
    return batch_f32.astype(dtype)


def _dequantize_output(raw_out: np.ndarray, out_detail: dict[str, Any]) -> np.ndarray:
    dtype = np.dtype(out_detail["dtype"])
    if np.issubdtype(dtype, np.integer):
        scale, zp = out_detail["quantization"]
        if scale not in (0, 0.0):
            return (raw_out.astype(np.float32) - zp) * scale
    return raw_out.astype(np.float32)


def predict_single(
    image: Image.Image | str | Path | np.ndarray,
    model_key: str,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Run TFLite inference (with optional Grad-CAM) on a single image."""
    class_names = load_class_names()
    batch_f32 = preprocess_pil(image)
    bundle = _get_cached_interpreter(model_key)

    inp = _quantize_input(batch_f32, bundle["in_detail"])
    in_idx = bundle["in_detail"]["index"]
    out_idx = bundle["out_detail"]["index"]
    interpreter: tf.lite.Interpreter = bundle["interpreter"]

    # Time ONLY interpreter.invoke() (excludes preprocessing & Grad-CAM)
    with bundle["lock"]:
        interpreter.set_tensor(in_idx, inp)
        start = time.perf_counter()
        interpreter.invoke()
        latency_ms = (time.perf_counter() - start) * 1000.0
        raw_out = interpreter.get_tensor(out_idx)[0].copy()

    probs = _dequantize_output(raw_out, bundle["out_detail"])
    probs = np.clip(probs, 0.0, None)
    prob_sum = float(probs.sum())
    if prob_sum > 1e-8:
        probs_display = probs / prob_sum
    else:
        probs_display = np.full(len(class_names), 1.0 / len(class_names), dtype=np.float32)

    pred_id = int(np.argmax(probs))
    pred_class = class_names[pred_id]
    confidence = float(probs_display[pred_id])
    prob_dict = {class_names[i]: float(probs_display[i]) for i in range(len(class_names))}

    gradcam_overlay: np.ndarray | None = None
    if include_gradcam:
        keras_path = Path(MODEL_REGISTRY[model_key]["keras_path"])
        gradcam_bundle = _get_cached_gradcam(keras_path)
        if gradcam_bundle is not None:
            backbone, head_layers = gradcam_bundle
            heatmap, _, _ = compute_gradcam(backbone, head_layers, batch_f32[0], target_class=pred_id)
            gradcam_overlay = overlay_gradcam(batch_f32[0], heatmap, alpha=0.4)

    return {
        "model_key": model_key,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_dict,
        "latency_ms": round(latency_ms, 3),
        "model_size_bytes": bundle["size_bytes"],
        "model_size_mb": bundle["size_mb"],
        "model_size_mib": bundle["size_mib"],
        "io_dtype": bundle["io_dtype"],
        "gradcam_overlay": gradcam_overlay,
    }


def compare_models(
    image: Image.Image | str | Path | np.ndarray,
    left_key: str = DEFAULT_LEFT_KEY,
    right_key: str = DEFAULT_RIGHT_KEY,
    include_gradcam: bool = True,
) -> dict[str, Any]:
    """Run two TFLite models side by side on the same input image."""
    left = predict_single(image, left_key, include_gradcam=include_gradcam)
    right = predict_single(image, right_key, include_gradcam=include_gradcam)

    speedup_factor = (
        round(left["latency_ms"] / right["latency_ms"], 3)
        if right["latency_ms"] > 0
        else None
    )
    size_reduction_factor = (
        round(left["model_size_bytes"] / right["model_size_bytes"], 3)
        if right["model_size_bytes"] > 0
        else None
    )
    agreement = left["predicted_class"] == right["predicted_class"]

    return {
        "left": left,
        "right": right,
        "speedup_factor": speedup_factor,
        "size_reduction_factor": size_reduction_factor,
        "agreement": agreement,
    }


if __name__ == "__main__":
    print("Loaded class names:", load_class_names())
    print("Available models:", list_available_models())
