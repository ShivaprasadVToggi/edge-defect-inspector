"""Export an unquantized FP32 MobileNetV3Small TensorFlow Lite model."""

from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIC_ROOT = PROJECT_ROOT.parent
SOURCE_SAVED_MODEL = SIC_ROOT / "model-artifacts" / "fp32" / "models" / "mobilenetv3_fp32_savedmodel"
OUTPUT_MODEL = SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite"


def main() -> None:
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
    converter.optimizations = []
    tflite_model = converter.convert()
    OUTPUT_MODEL.write_bytes(tflite_model)
    print(f"Exported {OUTPUT_MODEL} ({len(tflite_model)} bytes)")


if __name__ == "__main__":
    main()
