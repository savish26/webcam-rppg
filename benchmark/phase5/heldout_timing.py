"""Descriptive timing during the shared test track. Never used for selection or verdicts."""

import time

import numpy as np

from app.core.face_roi import FaceROI
from benchmark.datasets import _read_ubfc
from benchmark.phase5.profile import peak_ram, refresh
from benchmark.phase5.signals import bvp_welch_4096, uniform
from benchmark.phase5.tracks import CONDITIONS, QUALITY, Collector, TimedDetector


class TimedCapture:
    """Insert CPU measurements into a single continuous face track at clip boundaries."""

    def __init__(self, tracker, model, subject):
        self.capture = Collector(tracker, CONDITIONS["clean"])
        self.model = model
        self.subject = subject
        self.detector = tracker._tracker
        self.times = []
        self.trials = {}
        self.pending = {}
        self.elapsed = 0.0
        self.resume = time.perf_counter()

    def __call__(self, frame, t):
        # The current frame has already decoded. Count it only in its own interval.
        decode = time.perf_counter() - self.resume
        for seconds in (10, 20):
            if self.times and t - self.times[0] >= seconds and str(seconds) not in self.trials:
                self.clip(seconds)
        start = time.perf_counter()
        result = self.capture(frame, t)
        self.times.append(t)
        self.elapsed += decode + time.perf_counter() - start
        for seconds, (raw, elapsed) in list(self.pending.items()):
            if len(self.times) == len(raw) + 30:
                start = time.perf_counter()
                refresh(self.model, self.capture.crops, self.times, raw, seconds)
                self.trials[str(seconds)]["update_s"] = (
                    self.elapsed - elapsed + time.perf_counter() - start
                )
                del self.pending[seconds]
        self.resume = time.perf_counter()
        return result

    def clip(self, seconds):
        n = len(self.times)
        start = time.perf_counter()
        inputs = self.model.tensor(np.stack(self.capture.crops))
        forward = time.perf_counter()
        raw = self.model.infer(inputs)
        inference = time.perf_counter() - forward
        grid = self.times[0] + np.arange(30 * seconds) / 30
        bvp_welch_4096(uniform(grid, np.asarray(self.times), np.cumsum(raw, dtype=float)))
        total = self.elapsed + time.perf_counter() - start
        self.trials[str(seconds)] = dict(
            subject=self.subject,
            frames=n,
            mp_ms=1000 * self.detector.seconds / n,
            model_ms=1000 * inference / n,
            full_ms=1000 * total / n,
            clip_s=total,
        )
        self.pending[seconds] = (raw, self.elapsed)


def timed_track(record, model):
    with FaceROI(quality=QUALITY) as tracker:
        tracker._tracker = TimedDetector(tracker._tracker)
        timed = TimedCapture(tracker, model, record.subject)
        trace = _read_ubfc(record.path, timed).validate()
    if timed.pending or len(timed.trials) != 2:
        raise ValueError("Insufficient duration for held-out update timing")
    capture = timed.capture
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
        crops=np.array(capture.crops),
        source=trace.fingerprint(record.path.parent),
    ), timed.trials


def timing_summary(trials):
    result = {}
    for sec in ("20", "10"):
        rows = [r[sec] for r in trials]
        result[sec] = dict(trials=rows)
        for field in ("mp_ms", "model_ms", "full_ms", "clip_s", "update_s"):
            median, p95 = np.percentile([r[field] for r in rows], [50, 95])
            result[sec][field] = dict(median=float(median), p95=float(p95))
    return result


def tracks_with_latency(recs, model, acquire, pool, trials):
    # Warm up on synthetic tensors without another test recording.
    model.raw(np.zeros((600, 72, 72, 3), dtype=np.uint8))
    for rec in recs[:5]:
        data, trial = timed_track(rec, model)
        trials.append(trial)
        yield rec, data
    yield from zip(recs[5:], pool.map(acquire, recs[5:]), strict=True)


def compare_p95(frozen, observed):
    comparisons = []
    for seconds in ("20", "10"):
        for field in ("mp_ms", "model_ms", "full_ms", "clip_s", "update_s"):
            baseline = frozen[seconds][field]["p95"]
            current = observed[seconds][field]["p95"]
            comparisons.append(
                dict(
                    seconds=int(seconds),
                    layer=field,
                    tuning_p95=baseline,
                    heldout_p95=current,
                    drift_pct=100 * (current / baseline - 1),
                    slower_over_25_pct=current > 1.25 * baseline,
                )
            )
    return comparisons


def resource_peaks(device):
    import torch

    return dict(
        main_process_peak_ram_mib=peak_ram(),
        torch_peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )
