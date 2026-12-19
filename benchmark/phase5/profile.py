"""Wall-clock CPU and CUDA profiling on UBFC tuning video, including incremental refresh."""

import ctypes
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import av
import cv2
import numpy as np

from app.core.face_roi import FaceROI
from benchmark.phase5.models import Predictor, allowlist
from benchmark.phase5.signals import bvp_welch_4096, uniform
from benchmark.phase5.tracks import CONDITIONS, QUALITY, Collector, TimedDetector, records

THREADS = 4
REPEATS = 5
ENV = dict(
    OMP_NUM_THREADS=str(THREADS),
    MKL_NUM_THREADS=str(THREADS),
    OPENBLAS_NUM_THREADS="1",
    PYTHONDONTWRITEBYTECODE="1",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)


def configure():
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261218)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def hardware():
    import winreg

    import torch

    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return dict(
        cpu=cpu,
        logical_cores=os.cpu_count(),
        platform=platform.platform(),
        torch=str(torch.__version__),
        cuda_available=torch.cuda.is_available(),
        cuda_runtime=torch.version.cuda,
        threads=torch.get_num_threads(),
        nvidia_smi=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
            text=True,
        ).strip(),
        env=ENV,
    )


def peak_ram():
    class Counters(ctypes.Structure):
        _fields_ = [
            ("size", ctypes.c_uint32),
            ("faults", ctypes.c_uint32),
            ("peak", ctypes.c_size_t),
            ("rest", ctypes.c_size_t * 7),
        ]

    c = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.c_void_p(-1), ctypes.byref(c), ctypes.sizeof(c)
    ):
        raise ctypes.WinError()
    return c.peak / 2**20


def synchronize(device):
    if device == "cuda":
        import torch

        torch.cuda.synchronize()


def refresh(model, crops, times, cached_raw, seconds):
    """Slide 30 samples with chunk boundaries anchored to acquisition index zero.

    Only complete grid chunks are cacheable. A former overlapping tail is never cached.
    Finish newly complete chunks first, then recompute the trailing native chunk.
    """
    n = len(times)
    if len(cached_raw) != n - 30 or len(crops) != n:
        raise ValueError("Need exactly 30 new timestamps and crops")
    size = model.chunk
    # Measured frame counts need not equal the number of uniform DSP samples.
    start = 30
    x = model.tensor(np.stack(crops[start:]))
    stable = len(cached_raw) // size * size
    refreshed = [cached_raw[start:stable]]
    for boundary in range(stable, n, size):
        first = min(boundary, n - size)
        chunk = x[first - start : first - start + size]
        if len(chunk) != size:
            raise ValueError("Live buffer too short for a full native chunk")
        refreshed.append(model.infer(chunk)[boundary - first :])
    joined = np.concatenate(refreshed)
    if len(joined) != n - start:
        raise RuntimeError("Live update lost frame alignment")
    grid = times[-1] + np.arange(1 - seconds * 30, 1) / 30
    pulse = uniform(grid, np.asarray(times[start:]), np.cumsum(joined, dtype=float))
    return bvp_welch_4096(pulse)


def measure(model, rec, seconds):
    # The clock is metadata. Decode and process the actual first complete window.
    time_row = np.loadtxt(rec.path / "ground_truth.txt")[2]
    count = int(np.searchsorted(time_row, time_row[0] + seconds))
    grid = time_row[0] + np.arange(seconds * 30) / 30
    with FaceROI(quality=QUALITY) as tracker:
        tracker._tracker = TimedDetector(tracker._tracker)
        capture = Collector(tracker, CONDITIONS["clean"])
        times = []
        synchronize(model.device)
        begin = time.perf_counter()
        with av.open(str(rec.path / "vid.avi")) as clip:
            if clip.streams.video[0].frames != len(time_row):
                raise ValueError("Profile requires the paired acquisition clock")
            stream = iter(clip.decode(video=0))

            def step(i):
                frame = next(stream)
                if not times or time_row[i] > times[-1]:
                    times.append(time_row[i])
                    capture(frame.to_ndarray(format="bgr24"), times[-1])

            for i in range(count):
                step(i)
            n = len(times)
            detected = tracker._tracker.seconds
            x = model.tensor(np.stack(capture.crops))
            synchronize(model.device)
            t0 = time.perf_counter()
            raw = model.infer(x)
            synchronize(model.device)
            forward = time.perf_counter() - t0
            bvp_welch_4096(uniform(grid, np.array(times), np.cumsum(raw, dtype=float)))
            total = time.perf_counter() - begin
            start = time.perf_counter()
            while len(times) < n + 30:
                step(count)
                count += 1
            refresh(model, capture.crops, times, raw, seconds)
            synchronize(model.device)
            update = time.perf_counter() - start
    return dict(
        subject=rec.subject,
        frames=n,
        mp_ms=1000 * detected / n,
        model_ms=1000 * forward / n,
        full_ms=1000 * total / n,
        clip_s=total,
        update_s=update,
    )


def profile_one(name, device):
    import torch

    configure()
    entry = allowlist()[name]
    model = Predictor(entry, device)
    recs = records()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    data = {}
    for s in (20, 10):
        measure(model, recs[-1], s)
        trials = [measure(model, rec, s) for rec in recs[:REPEATS]]
        stats = {
            key: dict(
                zip(
                    ("median", "p95"),
                    map(float, np.percentile([r[key] for r in trials], [50, 95])),
                    strict=True,
                )
            )
            for key in ("mp_ms", "model_ms", "full_ms", "clip_s", "update_s")
        }
        data[str(s)] = dict(**stats, trials=trials)
        print(name, device, s, stats, flush=True)
    data.update(
        peak_ram_mib=peak_ram(),
        checkpoint_mb=entry["bytes"] / 1e6,
        peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )
    return data


def run_profiles(directory, info):
    profiles = {}
    for name in allowlist():
        profiles[name] = {}
        for device in ("cpu", "cuda") if info["cuda_available"] else ("cpu",):
            path = directory / f"{name}_{device}.json"
            subprocess.run(
                [sys.executable, "-B", "-m", "benchmark.phase5.profile", name, device, str(path)],
                check=True,
                env={**os.environ, **ENV},
            )
            profiles[name][device] = json.loads(path.read_text())
    return profiles


if __name__ == "__main__":
    result = profile_one(sys.argv[1], sys.argv[2])
    Path(sys.argv[3]).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
