"""Compare FP32, FP16, and Dynamic-range INT8 TFLite artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES, load_manifest

SIC_ROOT = PROJECT_ROOT.parent
MODELS = {
    "fp32": SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite",
    "fp16": SIC_ROOT / "model-artifacts" / "fp16" / "mobilenetv3_fp16.tflite",
    "int8_dynamic": SIC_ROOT / "model-artifacts" / "int8_dynamic" / "mobilenetv3_int8_dynamic.tflite",
}
EVAL_REPORTS = {
    "fp32": PROJECT_ROOT / "results" / "fp32" / "fp32_tflite_eval_report.json",
    "fp16": PROJECT_ROOT / "results" / "fp16" / "fp16_eval_report.json",
    "int8_dynamic": PROJECT_ROOT / "results" / "int8_dynamic" / "int8_dynamic_eval_report.json",
}
BENCHMARKS = {
    "fp32": PROJECT_ROOT / "results" / "fp32" / "fp32_tflite_benchmark.json",
    "fp16": PROJECT_ROOT / "results" / "fp16" / "fp16_benchmark.json",
    "int8_dynamic": PROJECT_ROOT / "results" / "int8_dynamic" / "int8_dynamic_benchmark.json",
}
OUT_PATH = PROJECT_ROOT / "results" / "comparison" / "fp32_fp16_int8_dynamic.json"


def predict(model_path: Path, df) -> tuple[np.ndarray, np.ndarray]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    predictions = []
    scores = []
    for path in df["resolved_path"]:
        image = Image.open(path).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        tensor = np.asarray(image, dtype=np.float32).astype(np.dtype(input_detail["dtype"]))
        interpreter.set_tensor(input_detail["index"], tensor[np.newaxis])
        interpreter.invoke()
        score = interpreter.get_tensor(output_detail["index"])[0].astype(np.float32)
        scores.append(score)
        predictions.append(int(np.argmax(score)))
    return np.asarray(predictions), np.asarray(scores)


def main() -> None:
    eval_reports = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in EVAL_REPORTS.items()}
    benchmarks = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in BENCHMARKS.items()}
    df = load_manifest("test")
    predictions = {name: predict(path, df)[0] for name, path in MODELS.items()}
    _, fp32_scores = predict(MODELS["fp32"], df)
    _, fp16_scores = predict(MODELS["fp16"], df)
    _, int8_scores = predict(MODELS["int8_dynamic"], df)

    fp32_size = benchmarks["fp32"]["model_size_bytes"]
    comparison = {
        "fp32_tflite": {
            "accuracy": eval_reports["fp32"]["accuracy"],
            "macro_f1": eval_reports["fp32"]["macro_f1"],
            "per_class_recall": {name: eval_reports["fp32"]["per_class"][name]["recall"] for name in CLASS_NAMES},
            "model_size_bytes": benchmarks["fp32"]["model_size_bytes"],
            "average_latency_ms": benchmarks["fp32"]["average_latency_ms"],
            "p50_latency_ms": benchmarks["fp32"]["median_latency_p50_ms"],
            "p95_latency_ms": benchmarks["fp32"]["p95_latency_ms"],
            "throughput_fps": benchmarks["fp32"]["throughput_fps"],
            "peak_ram_mb": benchmarks["fp32"]["memory"]["peak_rss_mb"],
        },
        "fp16_tflite": {
            "accuracy": eval_reports["fp16"]["accuracy"],
            "macro_f1": eval_reports["fp16"]["macro_f1"],
            "per_class_recall": {name: eval_reports["fp16"]["per_class"][name]["recall"] for name in CLASS_NAMES},
            "model_size_bytes": benchmarks["fp16"]["model_size_bytes"],
            "average_latency_ms": benchmarks["fp16"]["average_latency_ms"],
            "p50_latency_ms": benchmarks["fp16"]["median_latency_p50_ms"],
            "p95_latency_ms": benchmarks["fp16"]["p95_latency_ms"],
            "throughput_fps": benchmarks["fp16"]["throughput_fps"],
            "peak_ram_mb": benchmarks["fp16"]["memory"]["peak_rss_mb"],
        },
        "int8_dynamic_tflite": {
            "accuracy": eval_reports["int8_dynamic"]["accuracy"],
            "macro_f1": eval_reports["int8_dynamic"]["macro_f1"],
            "per_class_recall": {name: eval_reports["int8_dynamic"]["per_class"][name]["recall"] for name in CLASS_NAMES},
            "model_size_bytes": benchmarks["int8_dynamic"]["model_size_bytes"],
            "compression_ratio_fp32_over_int8_dynamic": round(fp32_size / benchmarks["int8_dynamic"]["model_size_bytes"], 6),
            "model_size_reduction_percent": round(100 * (fp32_size - benchmarks["int8_dynamic"]["model_size_bytes"]) / fp32_size, 3),
            "average_latency_ms": benchmarks["int8_dynamic"]["average_latency_ms"],
            "p50_latency_ms": benchmarks["int8_dynamic"]["median_latency_p50_ms"],
            "p95_latency_ms": benchmarks["int8_dynamic"]["p95_latency_ms"],
            "throughput_fps": benchmarks["int8_dynamic"]["throughput_fps"],
            "peak_ram_mb": benchmarks["int8_dynamic"]["memory"]["peak_rss_mb"],
        },
    }

    def versus_fp32(name: str) -> dict:
        diff = predictions[name] != predictions["fp32"]
        scores = {"fp16": fp16_scores, "int8_dynamic": int8_scores}[name]
        absolute_diff = np.abs(scores - fp32_scores)
        return {
            "prediction_agreement_percent": round(100 * (1 - diff.mean()), 3),
            "different_predicted_classes": int(diff.sum()),
            "accuracy_difference": comparison[name + "_tflite"]["accuracy"] - comparison["fp32_tflite"]["accuracy"],
            "macro_f1_difference": comparison[name + "_tflite"]["macro_f1"] - comparison["fp32_tflite"]["macro_f1"],
            "max_absolute_output_score_difference": float(absolute_diff.max()),
            "mean_absolute_output_score_difference": float(absolute_diff.mean()),
            "per_class_recall_difference": {
                class_name: comparison[name + "_tflite"]["per_class_recall"][class_name]
                - comparison["fp32_tflite"]["per_class_recall"][class_name]
                for class_name in CLASS_NAMES
            },
        }

    report = {
        **comparison,
        "versus_fp32": {
            "fp16_tflite": versus_fp32("fp16"),
            "int8_dynamic_tflite": versus_fp32("int8_dynamic"),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
