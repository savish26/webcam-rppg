"""Compare the fixed graph to the unmodified pinned CPU model, before quantization."""

import numpy as np
import torch

from app.core import onnx_rppg as scan
from benchmark.dl.export_onnx import FP32, reference
from benchmark.dl.tuning import clips
from benchmark.phase5.signals import bvp_welch_4096


def check():
    torch.set_num_threads(4)
    model = reference()
    ort = scan.load_session(FP32)
    rng = np.random.default_rng(20261218)
    _, real, _, t, grid = next(clips(1, 20))
    results = {}
    for name, rgb in [
        ("random_180", rng.standard_normal((180, 72, 72, 3), dtype=np.float32)),
        ("random_600", rng.standard_normal((600, 72, 72, 3), dtype=np.float32)),
        ("subject1_20s", real),
    ]:
        ref = model.raw(rgb)
        raw = scan.predict_raw(ort, scan.prepare(rgb))
        np.testing.assert_allclose(raw, ref, atol=1e-3, rtol=0)
        a, b = (np.cumsum(v, dtype=float) for v in (ref, raw))
        correlation = float(np.corrcoef(a, b)[0, 1])
        if not correlation >= 0.999:
            raise ValueError("Reconstruction parity failed")
        row = dict(
            raw_max_abs=float(abs(raw - ref).max()),
            cumsum_max_abs=float(abs(a - b).max()),
            cumsum_r=correlation,
        )
        if name == "subject1_20s":
            a, b = np.interp(grid, t, a), np.interp(grid, t, b)
            pt, fp = bvp_welch_4096(a), bvp_welch_4096(b)
            if abs(pt - fp) > 0.25:
                raise ValueError("Real tuning BPM parity failed")
            row.update(pytorch_bpm=pt, fp32_bpm=fp, delta_bpm=abs(pt - fp))
        results[name] = row
    return results
