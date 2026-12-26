"""Build the structured FP32-versus-FP16 Phase 4 comparison."""

import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FP32_EVAL = PROJECT_ROOT / "results" / "fp32" / "fp32_tflite_eval_report.json"
FP32_BENCH = PROJECT_ROOT / "results" / "fp32" / "fp32_tflite_benchmark.json"
FP16_EVAL = PROJECT_ROOT / "results" / "fp16" / "fp16_eval_report.json"
FP16_BENCH = PROJECT_ROOT / "results" / "fp16" / "fp16_benchmark.json"
FP16_CONVERSION = PROJECT_ROOT / "results" / "fp16" / "fp16_conversion_report.json"
OUT_DIR = PROJECT_ROOT / "results" / "comparison"


def main() -> None:
    fp32_eval = json.loads(FP32_EVAL.read_text(encoding="utf-8"))
    fp32_bench = json.loads(FP32_BENCH.read_text(encoding="utf-8"))
    fp16_eval = json.loads(FP16_EVAL.read_text(encoding="utf-8"))
    fp16_bench = json.loads(FP16_BENCH.read_text(encoding="utf-8"))
    conversion = json.loads(FP16_CONVERSION.read_text(encoding="utf-8"))

    comparison = {
        "keras_fp32_reference": {
            "accuracy": 0.9963,
            "macro_f1": 0.9963,
            "source": "Phase 3 reported MobileNetV3Small result",
        },
        "fp32_tflite": {
            "accuracy": fp32_eval["accuracy"],
            "macro_f1": fp32_eval["macro_f1"],
            "per_class_recall": {name: fp32_eval["per_class"][name]["recall"] for name in fp32_eval["class_names"]},
            "model_size_bytes": fp32_bench["model_size_bytes"],
            "average_latency_ms": fp32_bench["average_latency_ms"],
            "p50_latency_ms": fp32_bench["median_latency_p50_ms"],
            "p95_latency_ms": fp32_bench["p95_latency_ms"],
            "throughput_fps": fp32_bench["throughput_fps"],
            "peak_ram_mb": fp32_bench["memory"]["peak_rss_mb"],
        },
        "fp16_tflite": {
            "accuracy": fp16_eval["accuracy"],
            "macro_f1": fp16_eval["macro_f1"],
            "per_class_recall": {name: fp16_eval["per_class"][name]["recall"] for name in fp16_eval["class_names"]},
            "model_size_bytes": fp16_bench["model_size_bytes"],
            "compression_ratio_fp32_over_fp16": conversion["compression_ratio_fp32_over_fp16"],
            "average_latency_ms": fp16_bench["average_latency_ms"],
            "p50_latency_ms": fp16_bench["median_latency_p50_ms"],
            "p95_latency_ms": fp16_bench["p95_latency_ms"],
            "throughput_fps": fp16_bench["throughput_fps"],
            "peak_ram_mb": fp16_bench["memory"]["peak_rss_mb"],
        },
        "selection_note": "No winner should be selected from accuracy alone; compare size, latency, RAM, and per-class recall.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fp32_vs_fp16.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    rows = [
        ("accuracy", comparison["fp32_tflite"]["accuracy"], comparison["fp16_tflite"]["accuracy"]),
        ("macro_f1", comparison["fp32_tflite"]["macro_f1"], comparison["fp16_tflite"]["macro_f1"]),
        ("model_size_bytes", comparison["fp32_tflite"]["model_size_bytes"], comparison["fp16_tflite"]["model_size_bytes"]),
        ("average_latency_ms", comparison["fp32_tflite"]["average_latency_ms"], comparison["fp16_tflite"]["average_latency_ms"]),
        ("p50_latency_ms", comparison["fp32_tflite"]["p50_latency_ms"], comparison["fp16_tflite"]["p50_latency_ms"]),
        ("p95_latency_ms", comparison["fp32_tflite"]["p95_latency_ms"], comparison["fp16_tflite"]["p95_latency_ms"]),
        ("throughput_fps", comparison["fp32_tflite"]["throughput_fps"], comparison["fp16_tflite"]["throughput_fps"]),
        ("peak_ram_mb", comparison["fp32_tflite"]["peak_ram_mb"], comparison["fp16_tflite"]["peak_ram_mb"]),
    ]
    with (OUT_DIR / "fp32_vs_fp16.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "fp32", "fp16"])
        writer.writerows(rows)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
