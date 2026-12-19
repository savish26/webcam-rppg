"""Capture actual ONNX graph metadata in the exporting environment."""

import hashlib
import json
from importlib.metadata import version

import onnx

from app.core.onnx_rppg import CONTRACT


def write_manifest(path):
    payload = path.read_bytes()
    model = onnx.load_model_from_string(payload)
    onnx.checker.check_model(model, full_check=True)
    tensors = {}
    for key, values in (("input", model.graph.input), ("output", model.graph.output)):
        (value,) = values
        spec = value.type.tensor_type
        tensors[key] = dict(
            name=value.name,
            shape=[dim.dim_value for dim in spec.shape.dim],
            dtype=str(onnx.helper.tensor_dtype_to_np_dtype(spec.elem_type)),
        )
    if tensors != CONTRACT:
        raise ValueError("Unexpected export contract")
    (opset,) = [op.version for op in model.opset_import if op.domain in ("", "ai.onnx")]
    versions = {name: version(name) for name in ("torch", "onnx", "onnxruntime")}
    data = dict(
        filename=path.name,
        bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        versions=dict(**versions, opset=opset),
        **tensors,
    )
    sidecar = path.with_suffix(".onnx.json")
    temporary = sidecar.with_suffix(".json.part")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(sidecar)
    return data
