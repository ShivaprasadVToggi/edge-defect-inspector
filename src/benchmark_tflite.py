"""Benchmark a TFLite model for CPU latency and process memory."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_manifest

SIC_ROOT = PROJECT_ROOT.parent
MB = 1024 * 1024


def load_tensors() -> list[np.ndarray]:
    df = load_manifest("test")
    tensors = []
    for path in df["resolved_path"]:
        image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        tensors.append(np.asarray(image, dtype=np.float32))
    return tensors


def create_interpreter(model_path: Path, threads: int):
    interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=threads)
    interpreter.allocate_tensors()
    return interpreter


def mb(value: int) -> float:
    return round(value / MB, 3)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    model_path = Path(args.model)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = load_tensors()
    interpreter = create_interpreter(model_path, args.threads)
    input_detail = interpreter.get_input_details()[0]

    def run_inferences() -> list[float]:
        latencies = []
        for _ in range(20):
            tensor = tensors[0].astype(np.dtype(input_detail["dtype"]))
            interpreter.set_tensor(input_detail["index"], tensor[np.newaxis])
            interpreter.invoke()
        for tensor in tensors:
            tensor = tensor.astype(np.dtype(input_detail["dtype"]))
            interpreter.set_tensor(input_detail["index"], tensor[np.newaxis])
            start = time.perf_counter()
            interpreter.invoke()
            latencies.append((time.perf_counter() - start) * 1000)
        return latencies

    latencies = run_inferences()

    # Memory profiling is a separate run so monitoring does not distort timing.
    memory_interpreter = create_interpreter(model_path, args.threads)
    memory_input = memory_interpreter.get_input_details()[0]
    process = psutil.Process(os.getpid())
    baseline_rss = process.memory_info().rss
    peak_rss = baseline_rss
    stop_event = threading.Event()

    def monitor_memory() -> None:
        nonlocal peak_rss
        while not stop_event.is_set():
            peak_rss = max(peak_rss, process.memory_info().rss)
            time.sleep(0.005)

    monitor = threading.Thread(target=monitor_memory)
    monitor.start()
    for tensor in tensors:
        tensor = tensor.astype(np.dtype(memory_input["dtype"]))
        memory_interpreter.set_tensor(memory_input["index"], tensor[np.newaxis])
        memory_interpreter.invoke()
    peak_rss = max(peak_rss, process.memory_info().rss)
    stop_event.set()
    monitor.join()

    latencies_np = np.asarray(latencies)
    report = {
        "model_version": args.version,
        "model_path": str(model_path),
        "model_size_bytes": model_path.stat().st_size,
        "model_size_mb": mb(model_path.stat().st_size),
        "batch_size": 1,
        "warmup_inferences": 20,
        "measured_inferences": len(latencies),
        "average_latency_ms": round(float(latencies_np.mean()), 3),
        "median_latency_p50_ms": round(float(np.percentile(latencies_np, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_np, 95)), 3),
        "minimum_latency_ms": round(float(latencies_np.min()), 3),
        "maximum_latency_ms": round(float(latencies_np.max()), 3),
        "throughput_fps": round(1000 / float(latencies_np.mean()), 3),
        "memory": {
            "method": "Separate process-RSS profiling run; psutil Process.memory_info().rss polled every 5 ms; latency run is not monitored.",
            "baseline_rss_mb": mb(baseline_rss),
            "peak_rss_mb": mb(peak_rss),
            "peak_rss_increase_mb": mb(max(0, peak_rss - baseline_rss)),
        },
        "environment": {
            "cpu_name": platform.processor() or "Unknown",
            "cpu_architecture": platform.machine(),
            "operating_system": platform.platform(),
            "python_version": platform.python_version(),
            "tensorflow_version": tf.__version__,
            "tflite_interpreter": "tf.lite.Interpreter",
            "thread_count": args.threads,
        },
    }
    if args.version.upper() in {"INT8_DYNAMIC", "INT8-DYNAMIC", "DYNAMIC_INT8"}:
        fp32_reference = SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite"
        if fp32_reference.is_file():
            report["fp32_tflite_reference"] = str(fp32_reference)
            report["compression_ratio_fp32_over_model"] = round(
                fp32_reference.stat().st_size / model_path.stat().st_size, 6
            )
            report["model_size_reduction_percent"] = round(
                100 * (fp32_reference.stat().st_size - model_path.stat().st_size)
                / fp32_reference.stat().st_size,
                3,
            )
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
