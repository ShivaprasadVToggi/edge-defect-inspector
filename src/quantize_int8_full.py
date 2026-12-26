"""Convert the FP32 MobileNetV3Small SavedModel to Full Integer INT8 TFLite.

Uses ``data/manifests/calibration.csv`` (150 train-only images) strictly for
activation calibration and validates quantization sanity on ``data/manifests/val.csv``
ONLY (keeping ``test.csv`` untouched for ``src/evaluate_int8_full.py``).

Outputs:
- models/mobilenetv3_full_int8.tflite              (gitignored)
- results/int8_full/int8_full_conversion_report.json (repo-relative paths)
"""

from __future__ import annotations

import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import IMAGE_SIZE, load_manifest

SOURCE_SAVED_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_fp32_savedmodel"
FP32_TFLITE_REF = PROJECT_ROOT / "models" / "mobilenetv3_fp32.tflite"
OUTPUT_MODEL = PROJECT_ROOT / "models" / "mobilenetv3_full_int8.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "int8_full" / "int8_full_conversion_report.json"


def _rel(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def _load_rgb_float32(path: str | Path) -> np.ndarray:
    """Decode image to RGB, resize to 224x224 (bilinear), float32 in [0.0, 255.0]."""
    img = Image.open(path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    return np.clip(arr, 0.0, 255.0)


def load_tflite_schema():
    tf_package = Path(tf.__file__).resolve().parent
    schema_path = tf_package / "lite" / "python" / "schema_py_generated.py"
    spec = importlib.util.spec_from_file_location("tflite_schema_int8_full", schema_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load TFLite schema from {schema_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect_flatbuffer(model_path: Path) -> dict:
    """Inspect all tensor dtypes, constant counts, and operators inside the flatbuffer."""
    schema = load_tflite_schema()
    data = model_path.read_bytes()
    model = schema.Model.GetRootAsModel(data, 0)

    type_names = {
        0: "FLOAT32",
        1: "FLOAT16",
        2: "INT32",
        3: "UINT8",
        4: "INT64",
        5: "STRING",
        6: "BOOL",
        7: "INT16",
        8: "COMPLEX64",
        9: "INT8",
    }
    builtin_names = {
        getattr(schema.BuiltinOperator, name): name
        for name in dir(schema.BuiltinOperator)
        if name.isupper() and isinstance(getattr(schema.BuiltinOperator, name), int)
    }

    tensor_counts: dict[str, int] = {}
    constant_counts: dict[str, int] = {}
    operator_counts: dict[str, int] = {}

    for subgraph_idx in range(model.SubgraphsLength()):
        subgraph = model.Subgraphs(subgraph_idx)
        for tensor_idx in range(subgraph.TensorsLength()):
            tensor = subgraph.Tensors(tensor_idx)
            t_name = type_names.get(tensor.Type(), f"UNKNOWN_{tensor.Type()}")
            tensor_counts[t_name] = tensor_counts.get(t_name, 0) + 1

            buf_idx = tensor.Buffer()
            if buf_idx > 0:
                buf = model.Buffers(buf_idx)
                buf_len = buf.DataLength() if hasattr(buf, "DataLength") else 0
                if buf_len > 0:
                    constant_counts[t_name] = constant_counts.get(t_name, 0) + 1

        for op_idx in range(subgraph.OperatorsLength()):
            op = subgraph.Operators(op_idx)
            opcode = model.OperatorCodes(op.OpcodeIndex())
            op_name = builtin_names.get(opcode.BuiltinCode(), f"UNKNOWN_{opcode.BuiltinCode()}")
            operator_counts[op_name] = operator_counts.get(op_name, 0) + 1

    return {
        "tensor_counts": dict(sorted(tensor_counts.items())),
        "constant_counts": dict(sorted(constant_counts.items())),
        "operator_counts": dict(sorted(operator_counts.items())),
        "float32_tensor_count": int(tensor_counts.get("FLOAT32", 0)),
        "int8_tensor_count": int(tensor_counts.get("INT8", 0)),
        "int32_tensor_count": int(tensor_counts.get("INT32", 0)),
    }


def _tensor_detail_dict(detail: dict) -> dict:
    scale, zero_point = detail["quantization"]
    return {
        "name": detail["name"],
        "shape": [int(x) for x in detail["shape"].tolist()],
        "dtype": str(np.dtype(detail["dtype"])),
        "scale": float(scale),
        "zero_point": int(zero_point),
    }


def run_val_sanity_check(model_path: Path) -> dict:
    """Run affine INT8 input/output sanity check strictly on data/manifests/val.csv."""
    df_val = load_manifest("val")
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()

    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    in_scale, in_zp = in_detail["quantization"]
    out_scale, out_zp = out_detail["quantization"]

    correct = 0
    for _, row in df_val.iterrows():
        x = _load_rgb_float32(row["resolved_path"])
        q_in = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
        interpreter.set_tensor(in_detail["index"], q_in[np.newaxis, ...])
        interpreter.invoke()
        q_out = interpreter.get_tensor(out_detail["index"])[0]
        probs = (q_out.astype(np.float32) - out_zp) * out_scale
        pred_id = int(np.argmax(probs))
        if pred_id == int(row["class_id"]):
            correct += 1

    total = len(df_val)
    return {
        "manifest": "data/manifests/val.csv",
        "num_samples": int(total),
        "correct": int(correct),
        "val_accuracy": round(correct / total, 6),
        "quantization_formula_input": "np.clip(np.round(x / scale + zero_point), -128, 127).astype(np.int8)",
        "dequantization_formula_output": "(q_out.astype(np.float32) - out_zp) * out_scale",
    }


def main() -> None:
    if not SOURCE_SAVED_MODEL.is_dir():
        raise FileNotFoundError(f"SavedModel source not found: {SOURCE_SAVED_MODEL}")

    df_cal = load_manifest("calibration")
    if len(df_cal) != 150:
        raise ValueError(f"Expected 150 rows in calibration.csv, got {len(df_cal)}")

    # Preload calibration samples strictly from calibration.csv (float32 [0.0, 255.0])
    cal_images = [_load_rgb_float32(p) for p in df_cal["resolved_path"]]
    print(f"Loaded {len(cal_images)} calibration images strictly from data/manifests/calibration.csv")

    def representative_dataset():
        for img in cal_images:
            yield [img[np.newaxis, ...]]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    print("Converting SavedModel to Full Integer INT8 TFLite...")
    tflite_model = converter.convert()

    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MODEL.write_bytes(tflite_model)
    int8_bytes = OUTPUT_MODEL.stat().st_size

    interpreter = tf.lite.Interpreter(model_path=str(OUTPUT_MODEL))
    interpreter.allocate_tensors()
    input_details = [_tensor_detail_dict(d) for d in interpreter.get_input_details()]
    output_details = [_tensor_detail_dict(d) for d in interpreter.get_output_details()]

    inspection = inspect_flatbuffer(OUTPUT_MODEL)
    val_sanity = run_val_sanity_check(OUTPUT_MODEL)

    fp32_bytes = FP32_TFLITE_REF.stat().st_size if FP32_TFLITE_REF.is_file() else None
    compression_ratio = round(fp32_bytes / int8_bytes, 6) if fp32_bytes else None
    size_reduction_pct = round((1.0 - int8_bytes / fp32_bytes) * 100.0, 3) if fp32_bytes else None

    report = {
        "success": True,
        "quantization_type": "Full Integer INT8",
        "source_saved_model": _rel(SOURCE_SAVED_MODEL),
        "fp32_tflite_reference": _rel(FP32_TFLITE_REF) if fp32_bytes else None,
        "output_model": _rel(OUTPUT_MODEL),
        "calibration_manifest": "data/manifests/calibration.csv",
        "calibration_samples": int(len(cal_images)),
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "settings": {
            "optimizations": ["Optimize.DEFAULT"],
            "supported_ops": ["TFLITE_BUILTINS_INT8"],
            "representative_dataset": True,
            "inference_input_type": "tf.int8",
            "inference_output_type": "tf.int8",
            "full_integer_int8": True,
        },
        "int8_full_size_bytes": int8_bytes,
        "int8_full_size_mb": round(int8_bytes / 1_000_000, 3),
        "int8_full_size_mib": round(int8_bytes / (1024 * 1024), 3),
        "fp32_tflite_size_bytes": fp32_bytes,
        "fp32_tflite_size_mib": round(fp32_bytes / (1024 * 1024), 3) if fp32_bytes else None,
        "compression_ratio_fp32_over_int8_full": compression_ratio,
        "model_size_reduction_percent": size_reduction_pct,
        "input_details": input_details,
        "output_details": output_details,
        "flatbuffer_verification": inspection,
        "val_sanity_check": val_sanity,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Full Integer INT8 Conversion Summary ===")
    print(f"Output model:      {_rel(OUTPUT_MODEL)}")
    print(f"Size:              {int8_bytes:,} bytes ({report['int8_full_size_mb']} MB / {report['int8_full_size_mib']} MiB)")
    if compression_ratio is not None:
        print(f"Compression vs FP32 TFLite: {compression_ratio:.3f}x ({size_reduction_pct:.2f}% smaller)")
    print(f"Input details:     {input_details}")
    print(f"Output details:    {output_details}")
    print(f"Tensor dtypes:     {inspection['tensor_counts']}")
    print(f"Constant dtypes:   {inspection['constant_counts']}")
    print(f"FLOAT32 tensors:   {inspection['float32_tensor_count']} (expected 0)")
    print(f"Val sanity check:  {val_sanity['correct']}/{val_sanity['num_samples']} ({val_sanity['val_accuracy'] * 100:.2f}%)")
    print(f"Saved report to:   {_rel(REPORT_PATH)}")


if __name__ == "__main__":
    main()
