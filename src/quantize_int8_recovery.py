"""Phase 4 Recovery Experiments: Full-train calibration INT8 vs INT16x8 on val.csv.

Keeps ``models/mobilenetv3_full_int8.tflite`` intact as the naive PTQ baseline
and keeps ``data/manifests/test.csv`` strictly locked (evaluates ``val.csv`` ONLY).

Candidates:
- Candidate A: Full INT8 with all 1,259 train.csv images + float32 I/O boundary
               -> models/mobilenetv3_full_int8_cal1259.tflite
- Candidate B: INT16x8 (16-bit integer activations, 8-bit weights) with 150
               calibration.csv images
               -> models/mobilenetv3_int16x8.tflite

Outputs:
- results/int8_full/int8_recovery_val_report.json  (repo-relative paths only)
"""

from __future__ import annotations

import importlib.util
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

SOURCE_SAVED_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_fp32_savedmodel"
FP32_TFLITE_REF = PROJECT_ROOT / "models" / "mobilenetv3_fp32.tflite"
BASELINE_INT8_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_full_int8.tflite"
CANDIDATE_A_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_full_int8_cal1259.tflite"
CANDIDATE_B_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_int16x8.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "int8_full" / "int8_recovery_val_report.json"


def _load_rgb_float32(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(img, dtype=np.float32), 0.0, 255.0)


def _quantize_input(x_f32: np.ndarray, detail: dict) -> np.ndarray:
    dtype = np.dtype(detail["dtype"])
    if dtype == np.float32:
        return x_f32.astype(np.float32)
    scale, zp = detail["quantization"]
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.round(x_f32 / scale + zp), info.min, info.max).astype(dtype)
    return x_f32.astype(dtype)


def _dequantize_output(q_out: np.ndarray, detail: dict) -> np.ndarray:
    dtype = np.dtype(detail["dtype"])
    if dtype == np.float32:
        return q_out.astype(np.float32)
    scale, zp = detail["quantization"]
    if np.issubdtype(dtype, np.integer) and scale not in (0, 0.0):
        return (q_out.astype(np.float32) - zp) * scale
    return q_out.astype(np.float32)


def evaluate_on_val(model_path: Path, val_images: list[np.ndarray], y_true: np.ndarray) -> dict:
    """Evaluate a TFLite model strictly on preloaded data/manifests/val.csv images."""
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=4)
    interpreter.allocate_tensors()

    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]

    preds = []
    for x in val_images:
        inp = _quantize_input(x, in_detail)
        interpreter.set_tensor(in_detail["index"], inp[np.newaxis, ...])
        interpreter.invoke()
        raw_out = interpreter.get_tensor(out_detail["index"])[0]
        probs = _dequantize_output(raw_out, out_detail)
        preds.append(int(np.argmax(probs)))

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
        "input_details": [_tensor_detail_dict(d) for d in interpreter.get_input_details()],
        "output_details": [_tensor_detail_dict(d) for d in interpreter.get_output_details()],
    }


def summarize_artifact(
    name: str,
    model_path: Path,
    fp32_bytes: int,
    val_images: list[np.ndarray],
    y_true: np.ndarray,
    config: dict,
) -> dict:
    size_bytes = model_path.stat().st_size
    inspection = inspect_flatbuffer(model_path)
    val_eval = evaluate_on_val(model_path, val_images, y_true)
    ratio = round(fp32_bytes / size_bytes, 6)
    reduction_pct = round((1.0 - size_bytes / fp32_bytes) * 100.0, 3)

    entry = {
        "name": name,
        "model_path": _rel(model_path),
        "config": config,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / 1_000_000, 3),
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "compression_ratio_vs_fp32_tflite": ratio,
        "size_reduction_percent": reduction_pct,
        "flatbuffer_verification": inspection,
        "val_evaluation": val_eval,
    }

    print(f"\n=== {name} ===")
    print(f"  Path:           {_rel(model_path)}")
    print(f"  Size:           {size_bytes:,} bytes ({entry['size_mb']} MB / {entry['size_mib']} MiB)")
    print(f"  Compression:    {ratio:.3f}x ({reduction_pct:.2f}% smaller vs FP32 TFLite)")
    print(f"  Tensor dtypes:  {inspection['tensor_counts']}")
    print(f"  Const dtypes:   {inspection['constant_counts']}")
    print(f"  FLOAT32 tensors:{inspection['float32_tensor_count']}")
    print(f"  Input detail:   {val_eval['input_details'][0]}")
    print(f"  Output detail:  {val_eval['output_details'][0]}")
    print(f"  val.csv acc:    {val_eval['correct']}/{val_eval['num_samples']} ({val_eval['val_accuracy'] * 100:.2f}%)")
    print(f"  Per-class rec:  {val_eval['per_class_recall']}")
    print(f"  Worst recall:   {val_eval['worst_class_recall'] * 100:.2f}% ({val_eval['worst_recall_class']})")
    print(f"  Pred counts:    {val_eval['predicted_class_distribution']}")
    return entry


def check_tfmot_availability() -> dict:
    """Read-only check for tensorflow-model-optimization (QAT) compatibility."""
    spec = importlib.util.find_spec("tensorflow_model_optimization")
    installed = spec is not None
    version = None
    if installed:
        import tensorflow_model_optimization as tfmot  # type: ignore

        version = getattr(tfmot, "__version__", "unknown")
    return {
        "package": "tensorflow-model-optimization",
        "installed": installed,
        "version": version,
        "note": (
            "Package installed."
            if installed
            else (
                "Not installed in .venv. Additionally, standard tfmot.quantization.keras.quantize_model "
                "does not natively support MobileNetV3Small's built-in Rescaling, Hard-Swish (relu/mul/add), "
                "or Squeeze-and-Excitation Multiply layers in TF 2.15 without custom QuantizeConfig wrappers."
            )
        ),
    }


def main() -> None:
    if not SOURCE_SAVED_MODEL.is_dir():
        raise FileNotFoundError(f"SavedModel not found: {SOURCE_SAVED_MODEL}")
    if not FP32_TFLITE_REF.is_file():
        raise FileNotFoundError(f"FP32 TFLite reference not found: {FP32_TFLITE_REF}")
    if not BASELINE_INT8_MODEL.is_file():
        raise FileNotFoundError(f"Baseline Full INT8 model not found: {BASELINE_INT8_MODEL}")

    fp32_bytes = FP32_TFLITE_REF.stat().st_size

    # Preload val.csv once (strictly val — test.csv remains locked)
    df_val = load_manifest("val")
    if len(df_val) != 270:
        raise ValueError(f"Expected 270 rows in val.csv, got {len(df_val)}")
    val_images = [_load_rgb_float32(p) for p in df_val["resolved_path"]]
    y_val = df_val["class_id"].to_numpy(dtype=np.int32)
    print(f"Preloaded {len(val_images)} val.csv images (test.csv remains locked).")

    # Preload train.csv (1,259 images) for Candidate A calibration
    df_train = load_manifest("train")
    if len(df_train) != 1259:
        raise ValueError(f"Expected 1259 rows in train.csv, got {len(df_train)}")
    train_images = [_load_rgb_float32(p) for p in df_train["resolved_path"]]
    print(f"Preloaded {len(train_images)} train.csv images for Candidate A calibration.")

    # Preload calibration.csv (150 images) for Candidate B calibration
    df_cal = load_manifest("calibration")
    if len(df_cal) != 150:
        raise ValueError(f"Expected 150 rows in calibration.csv, got {len(df_cal)}")
    cal_images = [_load_rgb_float32(p) for p in df_cal["resolved_path"]]
    print(f"Preloaded {len(cal_images)} calibration.csv images for Candidate B calibration.")

    # -------------------------------------------------------------------------
    # Candidate A: Full INT8 with 1,259 train.csv calibration + float32 I/O
    # -------------------------------------------------------------------------
    if CANDIDATE_A_MODEL.is_file():
        print(f"\nReusing existing Candidate A model: {_rel(CANDIDATE_A_MODEL)}")
    else:
        def rep_ds_train():
            for img in train_images:
                yield [img[np.newaxis, ...]]

        print("\nConverting Candidate A (Full INT8, cal=1259 train.csv, float32 I/O)...")
        conv_a = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
        conv_a.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_a.representative_dataset = rep_ds_train
        conv_a.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        # Leave inference_input_type / inference_output_type as default float32
        tflite_a = conv_a.convert()
        CANDIDATE_A_MODEL.write_bytes(tflite_a)

    # -------------------------------------------------------------------------
    # Candidate B: INT16x8 (16-bit activations, 8-bit weights), cal=150
    # -------------------------------------------------------------------------
    def rep_ds_cal():
        for img in cal_images:
            yield [img[np.newaxis, ...]]

    print("Converting Candidate B (strict INT16x8, cal=150 calibration.csv)...")
    candidate_b_strict_error = None
    candidate_b_entry = None
    conv_b = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
    conv_b.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_b.representative_dataset = rep_ds_cal
    conv_b.target_spec.supported_ops = [
        tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8
    ]
    try:
        tflite_b = conv_b.convert()
        CANDIDATE_B_MODEL.write_bytes(tflite_b)
        candidate_b_mode = "strict_int16x8"
    except Exception as exc:
        candidate_b_strict_error = str(exc).strip()
        print(f"  Strict INT16x8 failed as expected in TF {tf.__version__}:\n  {candidate_b_strict_error.splitlines()[0]}")
        print("  Retrying INT16x8 with TFLITE_BUILTINS float fallback for unsupported ops (e.g. HARD_SWISH)...")
        conv_b_fb = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
        conv_b_fb.optimizations = [tf.lite.Optimize.DEFAULT]
        conv_b_fb.representative_dataset = rep_ds_cal
        conv_b_fb.target_spec.supported_ops = [
            tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        try:
            tflite_b_fb = conv_b_fb.convert()
            CANDIDATE_B_MODEL.write_bytes(tflite_b_fb)
            candidate_b_mode = "int16x8_with_float_fallback"
        except Exception as exc2:
            candidate_b_mode = "unsupported"
            candidate_b_entry = {
                "name": "Candidate B — INT16x8 (cal=150 calibration.csv)",
                "conversion_success": False,
                "strict_error": candidate_b_strict_error,
                "fallback_error": str(exc2).strip(),
            }
            print(f"  Fallback INT16x8 also failed: {str(exc2).strip().splitlines()[0]}")

    # -------------------------------------------------------------------------
    # Evaluate baseline + both recovery candidates strictly on val.csv
    # -------------------------------------------------------------------------
    baseline_entry = summarize_artifact(
        name="Baseline Full INT8 PTQ (cal=150, int8 I/O)",
        model_path=BASELINE_INT8_MODEL,
        fp32_bytes=fp32_bytes,
        val_images=val_images,
        y_true=y_val,
        config={
            "calibration_manifest": "data/manifests/calibration.csv",
            "calibration_samples": 150,
            "supported_ops": ["TFLITE_BUILTINS_INT8"],
            "inference_input_type": "tf.int8",
            "inference_output_type": "tf.int8",
        },
    )

    candidate_a_entry = summarize_artifact(
        name="Candidate A — Full INT8 (cal=1259 train.csv, float32 I/O)",
        model_path=CANDIDATE_A_MODEL,
        fp32_bytes=fp32_bytes,
        val_images=val_images,
        y_true=y_val,
        config={
            "calibration_manifest": "data/manifests/train.csv",
            "calibration_samples": 1259,
            "supported_ops": ["TFLITE_BUILTINS_INT8"],
            "inference_input_type": "tf.float32 (default)",
            "inference_output_type": "tf.float32 (default)",
        },
    )

    if candidate_b_entry is None:
        supported_ops = [
            "EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8"
        ]
        if candidate_b_mode == "int16x8_with_float_fallback":
            supported_ops.append("TFLITE_BUILTINS")
        candidate_b_entry = summarize_artifact(
            name=f"Candidate B — INT16x8 ({candidate_b_mode}, cal=150 calibration.csv)",
            model_path=CANDIDATE_B_MODEL,
            fp32_bytes=fp32_bytes,
            val_images=val_images,
            y_true=y_val,
            config={
                "mode": candidate_b_mode,
                "calibration_manifest": "data/manifests/calibration.csv",
                "calibration_samples": 150,
                "supported_ops": supported_ops,
                "inference_input_type": "tf.float32 (default)",
                "inference_output_type": "tf.float32 (default)",
                "strict_error": candidate_b_strict_error,
            },
        )

    qat_check = check_tfmot_availability()
    print(f"\n=== QAT Compatibility Check ===\n  {qat_check}")

    report = {
        "evaluation_split": "data/manifests/val.csv (test.csv remains locked)",
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "source_saved_model": _rel(SOURCE_SAVED_MODEL),
        "fp32_tflite_reference": _rel(FP32_TFLITE_REF),
        "fp32_tflite_size_bytes": fp32_bytes,
        "experiments": {
            "baseline_full_int8_cal150": baseline_entry,
            "candidate_a_full_int8_cal1259_f32io": candidate_a_entry,
            "candidate_b_int16x8_cal150": candidate_b_entry,
        },
        "qat_check": qat_check,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved recovery report to {_rel(REPORT_PATH)}")


if __name__ == "__main__":
    main()
