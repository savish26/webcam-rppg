"""Root-environment, CPU-only timing of the recorded scan over tuning clips."""

import ctypes
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from app.core.onnx_rppg import RecordedScan
from benchmark.dl.protocol import (
    DURATIONS,
    ENV,
    FOLDS,
    ROOT,
    THREADS,
    evaluation_ids,
    require_tuning,
)
from benchmark.dl.source import load_subject


def peak_mb():
    if sys.platform != "win32":
        import resource

        unit = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e6

    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 7),
        ]

    info = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(info), ctypes.sizeof(info)
    ):
        raise ctypes.WinError()
    return info.peak / 1e6


class Timer:
    def __init__(self, backend):
        self.backend = backend
        self.elapsed = 0.0

    def detect_for_video(self, *args):
        begin = perf_counter()
        result = self.backend.detect_for_video(*args)
        self.elapsed += perf_counter() - begin
        return result

    def close(self):
        self.backend.close()


class TimedScan(RecordedScan):
    def _tracker(self):
        tracker = super()._tracker()
        self.timer = Timer(tracker._tracker)
        tracker._tracker = self.timer
        return tracker


def measure(scan, fold, subject, seconds):
    require_tuning(subject)
    if subject not in evaluation_ids(fold):
        raise ValueError("Forbidden profiling subject")
    folder = load_subject(subject)
    t = np.loadtxt(folder / "ground_truth.txt")[2]
    if (np.diff(t) < 0).any() or (folder / "frame_times.txt").exists():
        raise ValueError("Expected paired UBFC acquisition timestamps")
    end = np.searchsorted(t, t[0] + seconds)
    keep = np.r_[True, np.diff(t[:end]) != 0]
    times = t[:end][keep]

    def frames():
        video = cv2.VideoCapture(str(folder / "vid.avi"))
        try:
            if video.get(cv2.CAP_PROP_FRAME_COUNT) != len(t):
                raise ValueError("Unpaired acquisition clock")
            for take in keep:
                ok, frame = video.read()
                if not ok:
                    raise ValueError("Incomplete video")
                if take:
                    yield frame
                del frame
        finally:
            video.release()

    start = perf_counter()
    result = scan.analyze(frames(), times, seconds=seconds)
    total = perf_counter() - start
    if result.status != "ok":
        raise ValueError(result.reason)
    scale = 1000 / len(times)
    return dict(
        subject=subject,
        fold=fold,
        frames=len(times),
        fps=result.fps,
        bpm=result.bpm,
        mp_ms=scan.timer.elapsed * scale,
        model_ms=result.model_seconds * scale,
        full_ms=total * scale,
        clip_s=total,
    )


def profile(models, check_power=None):
    if (
        Path(sys.prefix).resolve() != (ROOT / ".venv").resolve()
        or importlib.util.find_spec("torch") is not None
        or any(os.getenv(key) != val for key, val in ENV.items())
    ):
        raise RuntimeError("Need the isolated app interpreter and pinned thread settings")
    cv2.setNumThreads(1)
    trials = {str(s): [] for s in DURATIONS}
    for fold, path in zip(FOLDS, models, strict=True):
        scan = TimedScan(enabled=True, model_path=path, threads=THREADS)
        if scan.session is None:
            raise RuntimeError(scan.problem.reason)
        options = scan.session.get_session_options()
        intra, inter = options.intra_op_num_threads, options.inter_op_num_threads
        if (intra, inter) != (THREADS, 1):
            raise RuntimeError("Unexpected thread settings")
        ids = evaluation_ids(fold)
        for seconds in DURATIONS:
            if check_power:
                check_power()
            measure(scan, fold, ids[-1], seconds)
            for subject in ids:
                row = measure(scan, fold, subject, seconds)
                if check_power:
                    check_power()
                trials[str(seconds)].append(row)
                print(
                    f"{fold} subject {subject} {seconds}s processed in {row['clip_s']:.3f}s",
                    flush=True,
                )
        del scan
    stats = {}
    for sec, rows in trials.items():
        stats[sec] = {}
        for key in ("mp_ms", "model_ms", "full_ms", "clip_s"):
            values = [row[key] for row in rows]
            median, p95 = np.percentile(values, [50, 95])
            stats[sec][key] = dict(median=float(median), p95=float(p95), maximum=max(values))
        stats[sec]["budget_pass"] = bool(
            stats[sec]["full_ms"]["p95"] <= 66.7 and stats[sec]["clip_s"]["p95"] <= 2 * int(sec)
        )
    return dict(
        python=sys.version,
        platform=platform.platform(),
        processor=platform.processor(),
        root_env=True,
        graph_optimization_level=options.graph_optimization_level.name,
        intra_op_num_threads=intra,
        inter_op_num_threads=inter,
        torch_present=False,
        ort=ort.__version__,
        provider="CPUExecutionProvider",
        peak_rss_mb=peak_mb(),
        trials=trials,
        stats=stats,
    )


if __name__ == "__main__":
    results = profile(sys.argv[2:])
    Path(sys.argv[1]).write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
