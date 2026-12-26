"""Convert the existing MobileNetV3Small SavedModel to FP16 TFLite."""

import json
import platform
from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIC_ROOT = PROJECT_ROOT.parent
SOURCE_SAVED_MODEL = SIC_ROOT / "model-artifacts" / "fp32" / "models" / "mobilenetv3_fp32_savedmodel"
FP32_MODEL = SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite"
OUTPUT_MODEL = SIC_ROOT / "model-artifacts" / "fp16" / "mobilenetv3_fp16.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "fp16" / "fp16_conversion_report.json"


def main() -> None:
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    OUTPUT_MODEL.write_bytes(tflite_model)
    fp32_size = FP32_MODEL.stat().st_size
    fp16_size = OUTPUT_MODEL.stat().st_size
    report = {
        "success": True,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "source_saved_model": str(SOURCE_SAVED_MODEL),
        "output_model": str(OUTPUT_MODEL),
        "fp32_tflite_reference": str(FP32_MODEL),
        "settings": {
            "optimizations": ["Optimize.DEFAULT"],
            "target_spec_supported_types": ["tf.float16"],
        },
        "fp32_tflite_size_bytes": fp32_size,
        "fp16_tflite_size_bytes": fp16_size,
        "compression_ratio_fp32_over_fp16": round(fp32_size / fp16_size, 6),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
