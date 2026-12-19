"""Local FP32 export of the pinned, digest-verified PURE EfficientPhys release."""

import json
from pathlib import Path

import onnx
import torch
from torch import nn

from benchmark.dl.manifest import write_manifest
from benchmark.phase5.models import MANIFEST, Predictor, sha

ROOT = Path(__file__).resolve().parents[2]
FP32 = ROOT / "app/models/efficientphys_pure_fp32.onnx"


def reference():
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    (entry,) = [x for x in entries if x["name"] == "EfficientPhys"]
    return Predictor(entry, "cpu")


def shift(x):
    """b7500b8 TSM without in-place assignments or ScatterND."""
    _, c, h, w = x.shape
    z = x.reshape(18, 10, c, h, w)
    k = c // 3
    blank = z[:, :1, :k] * 0.0
    left = torch.cat([z[:, 1:, :k], blank], dim=1)
    right = torch.cat([blank, z[:, :-1, k : 2 * k]], dim=1)
    return torch.cat([left, right, z[:, :, 2 * k :]], dim=2).reshape_as(x)


class FixedChunk(nn.Module):
    """Use the original eval-mode layers with exportable difference and shift ops."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, frames):
        n = self.net
        padded = torch.cat([frames, frames[-1:]], dim=0)
        x = n.batch_norm(padded[1:] - padded[:-1])
        x = torch.tanh(n.motion_conv1(shift(x)))
        x = torch.tanh(n.motion_conv2(shift(x)))
        x = n.avg_pooling_1(x * n.attn_mask_1(torch.sigmoid(n.apperance_att_conv1(x))))
        x = torch.tanh(n.motion_conv3(shift(x)))
        x = torch.tanh(n.motion_conv4(shift(x)))
        x = n.avg_pooling_3(x * n.attn_mask_2(torch.sigmoid(n.apperance_att_conv2(x))))
        return n.final_dense_2(torch.tanh(n.final_dense_1(x.flatten(1))))


def main():
    torch.set_num_threads(4)
    graph = FixedChunk(reference().net).eval()
    FP32.parent.mkdir(exist_ok=True)
    temp = FP32.with_suffix(".onnx.part")
    with torch.inference_mode():
        torch.onnx.export(
            graph,
            torch.zeros(180, 3, 72, 72),
            str(temp),
            input_names=["frames"],
            output_names=["diff"],
            opset_version=17,
            dynamo=False,
            external_data=False,
        )
    model = onnx.load(temp)
    onnx.checker.check_model(model, full_check=True)
    for value, shape in [
        (model.graph.input[0], [180, 3, 72, 72]),
        (model.graph.output[0], [180, 1]),
    ]:
        if [d.dim_value for d in value.type.tensor_type.shape.dim] != shape:
            raise ValueError("Unexpected or dynamic graph shape")
    temp.replace(FP32)
    write_manifest(FP32)
    print(FP32.name, FP32.stat().st_size, sha(FP32))


if __name__ == "__main__":
    main()
