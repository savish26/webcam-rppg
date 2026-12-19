"""Generate an independent, non-physiological random RGB projection for app tests."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from benchmark.dl.manifest import write_manifest


def main():
    weights = np.random.default_rng(8431).normal(size=(1, 3, 1, 1)).astype("float32")
    graph = helper.make_graph(
        [
            helper.make_node("Conv", ["frames", "w"], ["map"], kernel_shape=[1, 1]),
            helper.make_node("ReduceMean", ["map"], ["diff"], axes=[2, 3], keepdims=0),
        ],
        "random_projection_test_only",
        [helper.make_tensor_value_info("frames", TensorProto.FLOAT, [180, 3, 72, 72])],
        [helper.make_tensor_value_info("diff", TensorProto.FLOAT, [180, 1])],
        [numpy_helper.from_array(weights, "w")],
    )
    fixture = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(fixture)
    path = Path(__file__).resolve().parents[2] / "app/tests/fixtures/random.onnx"
    onnx.save(fixture, path)
    write_manifest(path)


if __name__ == "__main__":
    main()
