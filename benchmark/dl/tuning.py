"""Allow only the eight tuning recordings and their existing clean tracks."""

import numpy as np

from app.core import onnx_rppg as scan
from benchmark.dl.protocol import SUBJECTS, require_tuning
from benchmark.dl.source import load_subject
from benchmark.phase5 import signals, tracks


def paths():
    records = tracks.records()
    if tuple(r.subject for r in records) != SUBJECTS:
        raise ValueError("Unexpected subjects")
    mapping = {}
    for r in records:
        if load_subject(r.subject) != r.path.resolve():
            raise ValueError("Invalid tuning path")
        mapping[r.subject] = tracks.tuning_path(r, "clean")
    return mapping


def clips(subject, seconds):
    require_tuning(subject)
    with np.load(paths()[subject], allow_pickle=False) as data:
        crops, seen = data["crops"], data["seen"]
        for i, grid, ix, ref in signals.windows(data, seconds):
            t = data["t"][ix]
            rgb = scan.native_faces(crops[ix], seen[ix], t)
            bvp = signals.uniform(grid, data["ref_t"][ref], data["bvp"][ref])
            yield i, rgb, signals.bvp_welch_4096(bvp), t, grid
