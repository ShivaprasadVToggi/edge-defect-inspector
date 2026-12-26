"""Convert the FP32 MobileNetV3Small SavedModel to dynamic-range INT8 TFLite."""

from __future__ import annotations

import importlib.util
import json
import platform
import argparse
from pathlib import Path

import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SIC_ROOT = PROJECT_ROOT.parent
SOURCE_SAVED_MODEL = SIC_ROOT / "model-artifacts" / "fp32" / "models" / "mobilenetv3_fp32_savedmodel"
FP32_TFLITE = SIC_ROOT / "model-artifacts" / "fp32" / "mobilenetv3_fp32.tflite"
OUTPUT_MODEL = SIC_ROOT / "model-artifacts" / "int8_dynamic" / "mobilenetv3_int8_dynamic.tflite"
REPORT_PATH = PROJECT_ROOT / "results" / "int8_dynamic" / "int8_dynamic_conversion_report.json"


def load_schema():
    tf_package = Path(tf.__file__).resolve().parent
    schema_path = tf_package / "lite" / "python" / "schema_py_generated.py"
    spec = importlib.util.spec_from_file_location("tflite_schema_int8_dynamic", schema_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load TFLite schema from {schema_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_name(tensor) -> str:
    value = tensor.Name()
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def tensor_shape(tensor) -> list[int] | None:
    if tensor.ShapeIsNone():
        return None
    return [tensor.Shape(i) for i in range(tensor.ShapeLength())]


def inspect_flatbuffer(model_path: Path) -> dict:
    schema = load_schema()
    data = model_path.read_bytes()
    model = schema.Model.GetRootAsModel(data, 0)
    type_names = {
        0: "FLOAT32", 1: "FLOAT16", 2: "INT32", 3: "UINT8", 4: "INT64",
        5: "STRING", 6: "BOOL", 7: "INT16", 8: "COMPLEX64", 9: "INT8",
    }
    constant_counts = {"INT8": 0, "UINT8": 0, "FLOAT32": 0, "FLOAT16": 0}
    constants = []
    tensor_counts = {name: 0 for name in type_names.values()}
    builtin_names = {}
    for name in dir(schema.BuiltinOperator):
        value = getattr(schema.BuiltinOperator, name)
        if name.isupper() and isinstance(value, int):
            builtin_names[value] = name

    operator_counts = {}
    for subgraph_index in range(model.SubgraphsLength()):
        subgraph = model.Subgraphs(subgraph_index)
        for tensor_index in range(subgraph.TensorsLength()):
            tensor = subgraph.Tensors(tensor_index)
            type_name = type_names.get(tensor.Type(), f"UNKNOWN_{tensor.Type()}")
            tensor_counts[type_name] = tensor_counts.get(type_name, 0) + 1
            buffer_index = tensor.Buffer()
            if buffer_index > 0:
                buffer = model.Buffers(buffer_index)
                buffer_size = buffer.DataLength() if hasattr(buffer, "DataLength") else 0
                if buffer_size:
                    constants.append({
                        "name": tensor_name(tensor),
                        "shape": tensor_shape(tensor),
                        "type": type_name,
                        "buffer_bytes": buffer_size,
                    })
                    if type_name in constant_counts:
                        constant_counts[type_name] += 1
        for operator_index in range(subgraph.OperatorsLength()):
            operator = subgraph.Operators(operator_index)
            opcode = model.OperatorCodes(operator.OpcodeIndex())
            operator_name = builtin_names.get(opcode.BuiltinCode(), f"UNKNOWN_{opcode.BuiltinCode()}")
            operator_counts[operator_name] = operator_counts.get(operator_name, 0) + 1

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    inputs = [{"shape": d["shape"].tolist(), "dtype": str(d["dtype"])} for d in interpreter.get_input_details()]
    outputs = [{"shape": d["shape"].tolist(), "dtype": str(d["dtype"])} for d in interpreter.get_output_details()]
    quantized_weight_operators = sorted(
        name for name in operator_counts
        if name in {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
    )
    return {
        "tensor_counts": tensor_counts,
        "constant_counts": constant_counts,
        "constants": constants,
        "operator_counts": operator_counts,
        "quantized_weight_operators": quantized_weight_operators,
        "unquantized_or_float32_operators": {
            name: count for name, count in operator_counts.items()
            if name not in quantized_weight_operators
        },
        "dynamic_activation_quantization_supported": False,
        "activation_quantization": "none; activations remain FLOAT32",
        "inputs": inputs,
        "outputs": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    if args.inspect_only:
        if not OUTPUT_MODEL.is_file():
            raise FileNotFoundError(f"Dynamic INT8 model not found: {OUTPUT_MODEL}")
        inspection = inspect_flatbuffer(OUTPUT_MODEL)
        int8_constants = inspection["constant_counts"]["INT8"]
        fp32_size = FP32_TFLITE.stat().st_size
        int8_size = OUTPUT_MODEL.stat().st_size
        report = {
            "success": int8_constants > 0,
            "quantization_type": "Dynamic-range INT8",
            "source_saved_model": str(SOURCE_SAVED_MODEL),
            "fp32_tflite_reference": str(FP32_TFLITE),
            "output_model": str(OUTPUT_MODEL),
            "tensorflow_version": tf.__version__,
            "python_version": platform.python_version(),
            "settings": {
                "optimizations": ["Optimize.DEFAULT"],
                "supported_types": None,
                "representative_dataset": False,
                "full_integer_int8": False,
            },
            "fp32_tflite_size_bytes": fp32_size,
            "int8_dynamic_size_bytes": int8_size,
            "compression_ratio_fp32_over_int8_dynamic": round(fp32_size / int8_size, 6),
            "flatbuffer_verification": inspection,
            "genuine_int8_weight_quantization": int8_constants > 0,
        }
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if OUTPUT_MODEL.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing Dynamic INT8 model: {OUTPUT_MODEL}"
        )
    if not SOURCE_SAVED_MODEL.is_dir():
        raise FileNotFoundError(f"SavedModel source not found: {SOURCE_SAVED_MODEL}")
    if not FP32_TFLITE.is_file():
        raise FileNotFoundError(f"FP32 TFLite reference not found: {FP32_TFLITE}")

    converter = tf.lite.TFLiteConverter.from_saved_model(str(SOURCE_SAVED_MODEL))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    OUTPUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_MODEL.write_bytes(tflite_model)

    inspection = inspect_flatbuffer(OUTPUT_MODEL)
    int8_constants = inspection["constant_counts"]["INT8"]
    if int8_constants == 0:
        raise RuntimeError(
            "Dynamic-range INT8 verification failed: no INT8 constant tensors found"
        )

    fp32_size = FP32_TFLITE.stat().st_size
    int8_size = OUTPUT_MODEL.stat().st_size
    report = {
        "success": True,
        "quantization_type": "Dynamic-range INT8",
        "source_saved_model": str(SOURCE_SAVED_MODEL),
        "fp32_tflite_reference": str(FP32_TFLITE),
        "output_model": str(OUTPUT_MODEL),
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "settings": {
            "optimizations": ["Optimize.DEFAULT"],
            "supported_types": None,
            "representative_dataset": False,
            "full_integer_int8": False,
        },
        "fp32_tflite_size_bytes": fp32_size,
        "int8_dynamic_size_bytes": int8_size,
        "compression_ratio_fp32_over_int8_dynamic": round(fp32_size / int8_size, 6),
        "flatbuffer_verification": inspection,
        "genuine_int8_weight_quantization": int8_constants > 0,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
