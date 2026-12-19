"""Trust by verified hash and paired analysis on the exact same native capture interval."""

import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.core import dsp
from app.core import onnx_rppg as neural
from app.core.multi_roi import fuse_rois
from app.core.pipeline import MAX_GAP_SEC

MODEL = neural.DEFAULT_MODEL


def availability(path=MODEL):
    if not path.is_file():
        return f"Unavailable • missing_model — {path.name}"
    if not path.with_suffix(".onnx.json").is_file():
        return f"Unavailable • missing_manifest — {path.name}.json"
    if importlib.util.find_spec("onnxruntime") is None:
        return "Unavailable • missing_runtime — install the optional onnxruntime extra."
    return "Off by default • Local model required"


class ScanError(neural.Refusal):
    pass


def approved_hash(path, store, confirm):
    path = Path(path)
    if not path.is_file():
        raise ScanError("missing_model", f"Unavailable — missing local ONNX model at {path}")
    if not path.with_suffix(".onnx.json").is_file():
        raise ScanError("missing_manifest", f"Unavailable — missing {path.name}.json")
    try:
        digest = hashlib.sha256(neural.verified_bytes(path)).hexdigest()
    except (ValueError, OSError) as exc:
        raise ScanError("manifest_integrity", f"Unavailable — {exc}") from exc
    if importlib.util.find_spec("onnxruntime") is None:
        raise ScanError("missing_runtime", "Unavailable — install the optional onnxruntime extra.")
    try:
        trusted = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        trusted = []
    if not isinstance(trusted, list) or not all(isinstance(h, str) for h in trusted):
        trusted = []
    if digest not in trusted:
        if not confirm(path.resolve(), digest):
            raise ScanError("trust_declined", "Model declined. No inference was run.")
        store.parent.mkdir(parents=True, exist_ok=True)
        tmp = store.with_suffix(".tmp")
        tmp.write_text(json.dumps([*trusted, digest]), encoding="utf-8")
        tmp.replace(store)
    return digest


def load_scanner(path, store, confirm):
    digest = approved_hash(path, store, confirm)
    scanner = neural.RecordedScan(enabled=True, model_path=path, expected_sha256=digest)
    if scanner.session is None:
        raise ScanError(
            "session_" + scanner.problem.status, "Unavailable — " + scanner.problem.reason
        )
    return scanner


@dataclass(frozen=True)
class Pair:
    pos: float
    efficientphys: float

    @property
    def warning(self):
        return abs(self.pos - self.efficientphys) > 5.0


class Clip:
    """Half-open window. A missing crop is None, a rejected RGB sample is empty."""

    def __init__(self, seconds):
        self.seconds = seconds
        self.times = []
        self.samples = []
        self.crops = []

    def append(self, t, frame, points, means, valid):
        self.times.append(t)
        self.crops.append(neural.square(frame, points) if points else None)
        self.samples.append({k: v.copy() for k, v in means.items()} if valid else {})

    def analyze(self, scanner):
        start = self.times[0]
        t, _, grid = neural.clock(self.times, self.seconds, start_sec=start)
        seen = np.array([c is not None for c in self.crops])
        patches = np.zeros((len(t), 72, 72, 3), np.uint8)
        for i, crop in enumerate(self.crops):
            if crop is not None:
                patches[i] = crop
        result = scanner.analyze_crops(patches, seen, t, seconds=self.seconds, start_sec=start)
        if result.status != "ok":
            raise ScanError(result.code or result.status, result.reason)
        traces = {}
        for name in sorted({k for sample in self.samples for k in sample}):
            ix = [i for i, sample in enumerate(self.samples) if name in sample]
            ts = t[ix]
            if (
                len(ts) < 2
                or ts[0] - start > MAX_GAP_SEC
                or grid[-1] - ts[-1] > MAX_GAP_SEC
                or np.diff(ts).max() > MAX_GAP_SEC
            ):
                continue
            rgb = np.array([self.samples[i][name] for i in ix])
            traces[name] = np.column_stack([np.interp(grid, ts, x) for x in rgb.T])
        if not traces and not any(self.samples):
            raise ScanError("no_supported_regions", "POS needs supported skin samples. Retry.")
        if not traces:
            raise ScanError(
                "temporal_frame_support", "POS needs more supported skin samples. Retry."
            )
        try:
            pulse = fuse_rois(traces, "POS", "dynamic_snr_weighted", 0.0).pulse
            pos = neural.bpm_from_filtered(dsp.bandpass(pulse))
        except dsp.NoSignalError as exc:
            raise ScanError(exc.code, f"POS unavailable — {exc}. Hold still and retry.") from exc
        return Pair(pos, result.bpm)
