"""Single, causal landmark stream for both optical projections and RGB face crops."""

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from app.core.face_roi import MODEL_SHA256, ROI_INDICES, FaceROI
from app.core.quality_gate import QualityConfig
from benchmark.datasets import _read_ubfc
from benchmark.feature_cache import CACHE, intervention_filter
from benchmark.run_ablations import CONFIGS, TUNING, read_config, tuning_records

ROOT = CONFIGS.parent.parent
CONDITIONS = {
    "clean": {"kind": "clean"},
    **{f"Q{q}": {"kind": "mjpeg", "quality": q} for q in (70, 40, 15)},
    "dim": {"kind": "low_light", "gain": 0.45},
}
PADDING = 1.5
SIZE = 72
QUALITY = QualityConfig(max_pitch_deg=28.0)


class TimedDetector:
    """Measure only the MediaPipe VIDEO call without changing the app."""

    def __init__(self, backend):
        self.backend = backend
        self.seconds = 0.0

    def detect_for_video(self, *args):
        start = time.perf_counter()
        result = self.backend.detect_for_video(*args)
        self.seconds += time.perf_counter() - start
        return result

    def close(self):
        self.backend.close()


def square(frame, points):
    h, w = frame.shape[:2]
    coords = np.array([(p.x * w, p.y * h) for p in points])
    a, b = coords.min(axis=0), coords.max(axis=0)
    cx, cy = (a + b) / 2
    half = max(1, round(max(b - a) * PADDING / 2))
    x, y = round(cx) - half, round(cy) - half
    cut = frame[max(y, 0) : y + 2 * half, max(x, 0) : x + 2 * half]
    cut = cv2.copyMakeBorder(
        cut,
        max(-y, 0),
        max(y + 2 * half - h, 0),
        max(-x, 0),
        max(x + 2 * half - w, 0),
        cv2.BORDER_REPLICATE,
    )
    return cv2.cvtColor(
        cv2.resize(cut, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
    )


class Collector:
    def __init__(self, tracker, spec):
        self.tracker = tracker
        self.transform = intervention_filter(None, spec)
        self.crops = []
        self.valid = []
        self.frame_codes = []
        self.regions = []
        self.seen = []

    def __call__(self, frame, t):
        frame = self.transform(frame)
        rois, points = self.tracker.observe(frame, t)
        self.seen.append(points is not None)
        self.crops.append(square(frame, points) if points else np.zeros((SIZE, SIZE, 3), np.uint8))
        self.valid.append(self.tracker.report.is_valid)
        self.frame_codes.append(",".join(self.tracker.report.reason_codes))
        self.regions.append([rois[k].rgb if k in rois else np.full(3, np.nan) for k in ROI_INDICES])
        return np.zeros(3)


def collect(record, condition):
    with FaceROI(quality=QUALITY) as tracker:
        capture = Collector(tracker, CONDITIONS[condition])
        trace = _read_ubfc(record.path, capture).validate()
    return dict(
        t=trace.frame_t,
        ref_t=trace.ppg_t,
        bvp=trace.ppg,
        hr=trace.hr,
        clock=trace.clock,
        duplicates=trace.duplicate_times,
        seen=np.array(capture.seen),
        regions=np.array(capture.regions),
        valid=np.array(capture.valid),
        frame_codes=np.array(capture.frame_codes),
        crops=np.array(capture.crops),
        source=trace.fingerprint(record.path.parent),
    )


def tuning_path(record, condition):
    if record.subject not in TUNING:
        raise ValueError("Only tuning records can be cached")
    signature = [str(record.path), MODEL_SHA256, PADDING, SIZE, CONDITIONS[condition], str(QUALITY)]
    for name in ("vid.avi", "ground_truth.txt", "frame_times.txt"):
        p = record.path / name
        if p.exists():
            signature.append((p.stat().st_size, p.stat().st_mtime_ns))
    key = hashlib.sha256(repr(signature).encode()).hexdigest()[:20]
    return CACHE / "phase5_tuning" / f"{record.subject}_{condition}_{key}.npz"


def warm(pair):
    cv2.setNumThreads(1)
    record, condition = pair
    p = tuning_path(record, condition)
    if not p.exists():
        data = collect(record, condition)
        p.parent.mkdir(exist_ok=True, parents=True)
        temp = p.with_suffix(f".{os.getpid()}.npz")
        np.savez(temp, **data)
        temp.replace(p)
        print("Tracked tuning", record.subject, condition, len(data["t"]), flush=True)


def records():
    recs = tuning_records(read_config(CONFIGS / "ubfc_rppg.yaml"))
    if tuple(r.subject for r in recs) != TUNING:
        raise ValueError("Require all eight tuning subjects")
    return recs


def warm_all():
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(warm, [(r, c) for c in CONDITIONS for r in records()]))


if __name__ == "__main__":
    warm_all()
