"""Unified, apples-to-apples CPU benchmark and locked test.csv evaluation for all 9 TFLite variants.

Follows the exact measurement protocol of ``src/benchmark_tflite.py``:
- ``num_threads=4``, ``batch_size=1``
- 20 warmup inferences on sample 0
- Preloaded (and pre-quantized) tensors in RAM before timing
- ``time.perf_counter()`` wraps strictly ``interpreter.invoke()``
- Separate ``psutil`` RSS memory profiling run polling every 5 ms

Does NOT overwrite any existing files under ``results/fp32/``, ``results/fp16/``,
``results/int8_dynamic/``, or ``results/comparison/fp32_*``.

Outputs:
- results/comparison/all_variants_benchmark.json
- results/comparison/all_variants_benchmark.csv
- results/comparison/all_variants_predictions.csv
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, IMAGE_SIZE, load_manifest
from src.quantize_int8_full import _rel, _tensor_detail_dict, inspect_flatbuffer

RESULTS_DIR = PROJECT_ROOT / "results" / "comparison"
NUM_THREADS = 4
WARMUP_RUNS = 20
MIB = 1024 * 1024

MODELS: list[tuple[str, str, Path]] = [
    ("mv3_fp32", "MV3Small — TFLite FP32", PROJECT_ROOT / "models" / "mobilenetv3_fp32.tflite"),
    ("mv3_fp16", "MV3Small — TFLite FP16", PROJECT_ROOT / "models" / "mobilenetv3_fp16.tflite"),
    ("mv3_dyn_int8", "MV3Small — Dynamic INT8", PROJECT_ROOT / "models" / "mobilenetv3_int8_dynamic.tflite"),
    ("mv3_full_int8", "MV3Small — Full INT8", PROJECT_ROOT / "models" / "mobilenetv3_full_int8.tflite"),
    ("mv3_min_fp32", "MV3Small-Min — TFLite FP32", PROJECT_ROOT / "models" / "mobilenetv3_min_fp32.tflite"),
    ("mv3_min_fp16", "MV3Small-Min — TFLite FP16", PROJECT_ROOT / "models" / "mobilenetv3_min_fp16.tflite"),
    ("mv3_min_dyn_int8", "MV3Small-Min — Dynamic INT8", PROJECT_ROOT / "models" / "mobilenetv3_min_dynamic_int8.tflite"),
    ("mv3_min_full_int8", "MV3Small-Min — Full INT8", PROJECT_ROOT / "models" / "mobilenetv3_min_full_int8.tflite"),
    ("mv3_min_int16x8", "MV3Small-Min — Strict INT16x8", PROJECT_ROOT / "models" / "mobilenetv3_min_int16x8.tflite"),
]


def _load_test_tensors(df: pd.DataFrame) -> list[np.ndarray]:
    tensors = []
    for path in df["resolved_path"]:
        img = Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
        tensors.append(np.clip(np.asarray(img, dtype=np.float32), 0.0, 255.0))
    return tensors


def _prepare_inputs(tensors_f32: list[np.ndarray], in_detail: dict) -> list[np.ndarray]:
    dtype = np.dtype(in_detail["dtype"])
    scale, zp = in_detail["quantization"]
    prepared = []
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        for x in tensors_f32:
            q = np.clip(np.round(x / scale + zp), info.min, info.max).astype(dtype)
            prepared.append(q[np.newaxis, ...])
    else:
        for x in tensors_f32:
            prepared.append(x.astype(dtype)[np.newaxis, ...])
    return prepared


def _dequantize_output(raw_out: np.ndarray, out_detail: dict) -> np.ndarray:
    dtype = np.dtype(out_detail["dtype"])
    scale, zp = out_detail["quantization"]
    if np.issubdtype(dtype, np.integer) and scale not in (0, 0.0):
        return (raw_out.astype(np.float32) - zp) * scale
    return raw_out.astype(np.float32)


def benchmark_single_model(
    key: str,
    label: str,
    model_path: Path,
    tensors_f32: list[np.ndarray],
    y_true: np.ndarray,
    ref_fp32_bytes: int,
    ref_fp32_preds: np.ndarray | None,
) -> tuple[dict, np.ndarray]:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    size_bytes = model_path.stat().st_size
    inspection = inspect_flatbuffer(model_path)

    # 1. Latency + accuracy run (memory polling intentionally disabled during timing)
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=NUM_THREADS)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    prepared_inputs = _prepare_inputs(tensors_f32, in_detail)

    for _ in range(WARMUP_RUNS):
        interpreter.set_tensor(in_detail["index"], prepared_inputs[0])
        interpreter.invoke()

    latencies_ms = []
    preds = []
    for inp in prepared_inputs:
        interpreter.set_tensor(in_detail["index"], inp)
        start = time.perf_counter()
        interpreter.invoke()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)
        raw_out = interpreter.get_tensor(out_detail["index"])[0]
        probs = _dequantize_output(raw_out, out_detail)
        preds.append(int(np.argmax(probs)))

    # 2. Separate RSS memory profiling run (5 ms polling interval)
    mem_interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=NUM_THREADS)
    mem_interpreter.allocate_tensors()
    mem_in = mem_interpreter.get_input_details()[0]
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss
    peak_rss = baseline_rss
    stop_event = threading.Event()

    def _poll_rss() -> None:
        nonlocal peak_rss
        while not stop_event.is_set():
            peak_rss = max(peak_rss, process.memory_info().rss)
            time.sleep(0.005)

    monitor = threading.Thread(target=_poll_rss, daemon=True)
    monitor.start()
    try:
        for inp in prepared_inputs:
            mem_interpreter.set_tensor(mem_in["index"], inp)
            mem_interpreter.invoke()
        peak_rss = max(peak_rss, process.memory_info().rss)
    finally:
        stop_event.set()
        monitor.join()

    # 3. Compute metrics
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    avg_ms = float(lat_arr.mean())
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))
    min_ms = float(lat_arr.min())
    max_ms = float(lat_arr.max())
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    y_pred = np.asarray(preds, dtype=np.int32)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    per_class_recall = {
        name: round(float(cls_report[name]["recall"]), 6) for name in CLASS_NAMES
    }
    worst_class = min(per_class_recall, key=per_class_recall.get)

    if ref_fp32_preds is None:
        agreement_pct = 100.0
        flips = 0
    else:
        flips = int(np.sum(y_pred != ref_fp32_preds))
        agreement_pct = round(float(np.mean(y_pred == ref_fp32_preds)) * 100.0, 3)

    entry = {
        "key": key,
        "label": label,
        "model_path": _rel(model_path),
        "size_bytes": int(size_bytes),
        "size_mb": round(size_bytes / 1_000_000, 3),
        "size_mib": round(size_bytes / MIB, 3),
        "compression_ratio_vs_std_fp32": round(ref_fp32_bytes / size_bytes, 4),
        "float32_tensor_count": inspection["float32_tensor_count"],
        "tensor_counts": inspection["tensor_counts"],
        "input_details": _tensor_detail_dict(in_detail),
        "output_details": _tensor_detail_dict(out_detail),
        "avg_ms": round(avg_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "min_ms": round(min_ms, 3),
        "max_ms": round(max_ms, 3),
        "fps": round(fps, 3),
        "baseline_rss_mb": round(baseline_rss / MIB, 3),
        "peak_rss_mb": round(peak_rss / MIB, 3),
        "peak_rss_increase_mb": round(max(0, peak_rss - baseline_rss) / MIB, 3),
        "test_accuracy": round(acc, 6),
        "correct": int(np.sum(y_pred == y_true)),
        "total": int(len(y_true)),
        "macro_f1": round(macro_f1, 6),
        "worst_class_recall": per_class_recall[worst_class],
        "worst_recall_class": worst_class,
        "per_class_recall": per_class_recall,
        "agreement_vs_std_fp32_pct": agreement_pct,
        "flips_vs_std_fp32": flips,
    }
    return entry, y_pred


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df_test = load_manifest("test")
    if len(df_test) != 270:
        raise ValueError(f"Expected 270 rows in test.csv, got {len(df_test)}")

    print("Preloading 270 locked test.csv images into RAM...")
    tensors_f32 = _load_test_tensors(df_test)
    y_true = df_test["class_id"].to_numpy(dtype=np.int32)

    ref_path = MODELS[0][2]
    ref_bytes = ref_path.stat().st_size
    ref_preds: np.ndarray | None = None

    env_info = {
        "cpu_name": platform.processor() or "Unknown",
        "cpu_architecture": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "operating_system": platform.platform(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "tflite_interpreter": "tf.lite.Interpreter",
        "num_threads": NUM_THREADS,
        "batch_size": 1,
        "warmup_inferences": WARMUP_RUNS,
        "measured_inferences": len(tensors_f32),
        "timing_method": "time.perf_counter() strictly around interpreter.invoke() on preloaded RAM tensors",
        "memory_method": "Separate process-RSS profiling run; psutil Process.memory_info().rss polled every 5 ms",
    }

    results = []
    pred_table = pd.DataFrame(
        {
            "file_path": df_test["file_path"],
            "processed_file_path": df_test["processed_file_path"],
            "true_class_id": y_true,
            "true_class": [CLASS_NAMES[int(i)] for i in y_true],
        }
    )

    for idx, (key, label, path) in enumerate(MODELS, start=1):
        print(f"[{idx}/{len(MODELS)}] Benchmarking {label} ({_rel(path)})...")
        entry, y_pred = benchmark_single_model(
            key=key,
            label=label,
            model_path=path,
            tensors_f32=tensors_f32,
            y_true=y_true,
            ref_fp32_bytes=ref_bytes,
            ref_fp32_preds=ref_preds,
        )
        if ref_preds is None:
            ref_preds = y_pred
        results.append(entry)
        pred_table[f"pred_{key}"] = [CLASS_NAMES[int(i)] for i in y_pred]
        print(
            f"   size={entry['size_mb']:.3f} MB ({entry['compression_ratio_vs_std_fp32']:.2f}x) | "
            f"avg={entry['avg_ms']:.3f} ms | p50={entry['p50_ms']:.3f} | p95={entry['p95_ms']:.3f} | "
            f"rss={entry['peak_rss_mb']:.1f} MiB | acc={entry['test_accuracy']*100:.2f}% | "
            f"f1={entry['macro_f1']:.4f} | worst={entry['worst_class_recall']*100:.2f}% ({entry['worst_recall_class']}) | "
            f"agree={entry['agreement_vs_std_fp32_pct']:.2f}% ({entry['flips_vs_std_fp32']} flips)"
        )

    # Save JSON
    json_path = RESULTS_DIR / "all_variants_benchmark.json"
    json_payload = {
        "test_manifest": "data/manifests/test.csv",
        "num_test_samples": len(y_true),
        "class_names": list(CLASS_NAMES),
        "environment": env_info,
        "variants": results,
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    # Save flat CSV
    csv_rows = []
    for r in results:
        row = {
            "key": r["key"],
            "label": r["label"],
            "model_path": r["model_path"],
            "size_bytes": r["size_bytes"],
            "size_mb": r["size_mb"],
            "size_mib": r["size_mib"],
            "compression_ratio_vs_std_fp32": r["compression_ratio_vs_std_fp32"],
            "float32_tensor_count": r["float32_tensor_count"],
            "avg_ms": r["avg_ms"],
            "p50_ms": r["p50_ms"],
            "p95_ms": r["p95_ms"],
            "min_ms": r["min_ms"],
            "max_ms": r["max_ms"],
            "fps": r["fps"],
            "peak_rss_mb": r["peak_rss_mb"],
            "peak_rss_increase_mb": r["peak_rss_increase_mb"],
            "test_accuracy": r["test_accuracy"],
            "macro_f1": r["macro_f1"],
            "worst_class_recall": r["worst_class_recall"],
            "worst_recall_class": r["worst_recall_class"],
            "agreement_vs_std_fp32_pct": r["agreement_vs_std_fp32_pct"],
            "flips_vs_std_fp32": r["flips_vs_std_fp32"],
        }
        for cname in CLASS_NAMES:
            row[f"recall_{cname}"] = r["per_class_recall"][cname]
        csv_rows.append(row)

    csv_path = RESULTS_DIR / "all_variants_benchmark.csv"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Save per-image predictions CSV
    preds_path = RESULTS_DIR / "all_variants_predictions.csv"
    pred_table.to_csv(preds_path, index=False)

    print("\n=== Unified 9-Variant Markdown Comparison Table (test.csv, n=270) ===")
    print(
        "| Model Variant | Size (MB / MiB) | Ratio vs Std FP32 | Avg (ms) | p50 (ms) | p95 (ms) | FPS | Peak RSS (MiB) | Test Acc | Macro-F1 | Worst Recall | Agree vs Std FP32 |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['label']} | {r['size_mb']:.3f} / {r['size_mib']:.3f} | {r['compression_ratio_vs_std_fp32']:.2f}x | "
            f"{r['avg_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | {r['fps']:.1f} | "
            f"{r['peak_rss_mb']:.2f} | {r['test_accuracy']*100:.2f}% | {r['macro_f1']:.4f} | "
            f"{r['worst_class_recall']*100:.2f}% ({r['worst_recall_class']}) | "
            f"{r['agreement_vs_std_fp32_pct']:.2f}% ({r['flips_vs_std_fp32']}) |"
        )

    print(f"\nSaved:\n  {_rel(json_path)}\n  {_rel(csv_path)}\n  {_rel(preds_path)}")


if __name__ == "__main__":
    main()
