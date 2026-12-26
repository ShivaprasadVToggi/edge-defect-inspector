"""Strict INT16x8 quantization (16-bit activations, 8-bit weights) for MobileNetV3Small-Minimalistic.

Because ``MobileNetV3Small(minimalistic=True)`` replaces ``HARD_SWISH`` and SE gates
with plain ``ReLU``, strict ``EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8``
conversion (with zero ``TFLITE_BUILTINS`` float-op fallback) is unblocked in TF 2.15.

Strictly keeps ``data/manifests/test.csv`` locked (evaluates ``val.csv`` ONLY).

Outputs:
- models/mobilenetv3_min_int16x8.tflite                              (gitignored)
- results/mobilenetv3_min/mobilenetv3_min_int16x8_val_report.json    (repo-relative)
"""

from __future__ import annotations

import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, IMAGE_SIZE, load_manifest
from src.quantize_int8_full import _rel, _tensor_detail_dict, inspect_flatbuffer

SOURCE_SAVED_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_min_fp32_savedmodel"
MIN_FP32_TFLITE = PROJECT_ROOT / "models" / "mobilenetv3_min_fp32.tflite"
STD_FP32_TFLITE = PROJECT_ROOT / "models" / "mobilenetv3_fp32.tflite"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_min_int16x8.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "mobilenetv3_min" / "mobilenetv3_min_int16x8_val_report.json"


def _load_rgb_float32(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 255.0)


def evaluate_on_val(model_path: Path, val_images: list[np.ndarray], y_val: np.ndarray) -> dict:
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()

    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    in_dtype = np.dtype(in_detail["dtype"])
    out_dtype = np.dtype(out_detail["dtype"])
    in_scale, in_zp = in_detail["quantization"]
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

    preds_np = np.asarray(preds, dtype=np.int32)
    correct = int((preds_np == y_val).sum())
    total = int(len(y_val))

    per_class_recall = {}
    for cid, name in enumerate(CLASS_NAMES):
        mask = y_val == cid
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
        "input_details": [_tensor_detail_dict(d) for d in interpreter.get_input_details()],
        "output_details": [_tensor_detail_dict(d) for d in interpreter.get_output_details()],
    }


def main() -> None:
    if not SOURCE_SAVED_MODEL.is_dir():
        raise FileNotFoundError(f"SavedModel not found: {SOURCE_SAVED_MODEL}")

    df_cal = load_manifest("calibration")
    df_val = load_manifest("val")
    if len(df_cal) != 150 or len(df_val) != 270:
        raise ValueError(f"Unexpected manifest sizes: cal={len(df_cal)}, val={len(df_val)}")

    cal_images = [_load_rgb_float32(p) for p in df_cal["resolved_path"]]
    val_images = [_load_rgb_float32(p) for p in df_val["resolved_path"]]
    y_val = df_val["class_id"].to_numpy(dtype=np.int32)
    print(f"Loaded {len(cal_images)} calibration.csv images and {len(val_images)} val.csv images (test.csv locked).")

    def representative_dataset():
        for img in cal_images:
            yield [img[np.newaxis, ...]]

    io_mode = "int16_io"
    int16_io_error = None

    print("\nAttempting strict INT16x8 conversion with tf.int16 input/output...")
    try:
        converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
        ]
        converter.inference_input_type = tf.int16
        converter.inference_output_type = tf.int16
        tflite_model = converter.convert()
    except Exception as exc:
        int16_io_error = str(exc).strip()
        io_mode = "float32_io"
        print(f"  int16 I/O rejected ({int16_io_error.splitlines()[0]}).")
        print("  Retrying strict INT16x8 with default float32 I/O (NO TFLITE_BUILTINS fallback)...")
        converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
        ]
        tflite_model = converter.convert()

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MODEL.write_bytes(tflite_model)
    size_bytes = OUTPUT_MODEL.stat().st_size

    inspection = inspect_flatbuffer(OUTPUT_MODEL)
    val_eval = evaluate_on_val(OUTPUT_MODEL, val_images, y_val)

    min_fp32_bytes = MIN_FP32_TFLITE.stat().st_size if MIN_FP32_TFLITE.is_file() else None
    std_fp32_bytes = STD_FP32_TFLITE.stat().st_size if STD_FP32_TFLITE.is_file() else None

    ratio_vs_min_fp32 = round(min_fp32_bytes / size_bytes, 6) if min_fp32_bytes else None
    red_vs_min_fp32 = round((1.0 - size_bytes / min_fp32_bytes) * 100.0, 3) if min_fp32_bytes else None
    ratio_vs_std_fp32 = round(std_fp32_bytes / size_bytes, 6) if std_fp32_bytes else None
    red_vs_std_fp32 = round((1.0 - size_bytes / std_fp32_bytes) * 100.0, 3) if std_fp32_bytes else None

    report = {
        "success": True,
        "quantization_type": "Strict INT16x8 (16-bit integer activations, 8-bit weights)",
        "architecture": "MobileNetV3Small (minimalistic=True, ReLU, no SE)",
        "io_mode": io_mode,
        "int16_io_error": int16_io_error,
        "source_saved_model": _rel(SOURCE_SAVED_MODEL),
        "output_model": _rel(OUTPUT_MODEL),
        "calibration_manifest": "data/manifests/calibration.csv",
        "calibration_samples": len(cal_images),
        "evaluation_split": "data/manifests/val.csv (test.csv remains locked)",
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "settings": {
            "optimizations": ["Optimize.DEFAULT"],
            "supported_ops": ["EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8"],
            "float_op_fallback": False,
            "representative_dataset": True,
            "inference_input_type": "tf.int16" if io_mode == "int16_io" else "tf.float32 (default)",
            "inference_output_type": "tf.int16" if io_mode == "int16_io" else "tf.float32 (default)",
        },
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1_000_000, 3),
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "min_fp32_tflite_size_bytes": min_fp32_bytes,
        "compression_ratio_vs_min_fp32": ratio_vs_min_fp32,
        "size_reduction_percent_vs_min_fp32": red_vs_min_fp32,
        "std_fp32_tflite_size_bytes": std_fp32_bytes,
        "compression_ratio_vs_std_fp32": ratio_vs_std_fp32,
        "size_reduction_percent_vs_std_fp32": red_vs_std_fp32,
        "flatbuffer_verification": inspection,
        "val_evaluation": val_eval,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Strict INT16x8 (MobileNetV3Small-Minimalistic) Summary ===")
    print(f"I/O mode:                 {io_mode}")
    print(f"Output model:             {_rel(OUTPUT_MODEL)}")
    print(f"Size:                     {size_bytes:,} bytes ({report['size_mb']} MB / {report['size_mib']} MiB)")
    if ratio_vs_min_fp32 is not None:
        print(f"Compression vs min FP32:  {ratio_vs_min_fp32:.3f}x ({red_vs_min_fp32:.2f}% smaller)")
    if ratio_vs_std_fp32 is not None:
        print(f"Compression vs std FP32:  {ratio_vs_std_fp32:.3f}x ({red_vs_std_fp32:.2f}% smaller)")
    print(f"Input details:            {val_eval['input_details']}")
    print(f"Output details:           {val_eval['output_details']}")
    print(f"Tensor dtypes:            {inspection['tensor_counts']}")
    print(f"Constant dtypes:          {inspection['constant_counts']}")
    print(f"FLOAT32 tensors:          {inspection['float32_tensor_count']}")
    print(f"val.csv accuracy:         {val_eval['correct']}/{val_eval['num_samples']} ({val_eval['val_accuracy']*100:.2f}%)")
    print(f"inclusion recall:         {val_eval['per_class_recall']['inclusion']*100:.2f}%")
    print(f"rolled-in_scale recall:   {val_eval['per_class_recall']['rolled-in_scale']*100:.2f}%")
    print(f"Worst-class recall:       {val_eval['worst_class_recall']*100:.2f}% ({val_eval['worst_recall_class']})")
    print(f"Per-class recall:         {val_eval['per_class_recall']}")
    print(f"Saved report to:          {_rel(REPORT_PATH)}")


if __name__ == "__main__":
    main()
