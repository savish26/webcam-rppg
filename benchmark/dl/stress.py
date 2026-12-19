"""Tuning stress and gap controls. Requires a passing, provenance-matched parity run."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from app.core import onnx_rppg as scan
from benchmark.dl.hardening import window_id
from benchmark.dl.protocol import DURATIONS, ROOT, SUBJECTS, require_tuning
from benchmark.dl.source import checked, load_subject, provenance, save, sha
from benchmark.dl.tuning import paths
from benchmark.dl.waveforms import (
    STRESS,
    cache_hash,
    cache_info,
    compare,
    metrics,
    store_wave,
    write_waves,
)
from benchmark.phase5 import signals, tracks

SEEDS = range(101, 106)
GAPS = (0.1, 0.25, 0.5, 1.0)


def subsample(t, hz, grid=None):
    """Nearest original indices. Drop repeated picks, never invent new timestamps."""
    if grid is None:
        grid = t[0] + np.arange(int((t[-1] - t[0]) * hz) + 1) / hz
    right = np.searchsorted(t, grid).clip(1, len(t) - 1)
    return np.unique(np.where(grid - t[right - 1] <= t[right] - grid, right - 1, right))


def jitter(t, rng):
    """Joint rejection sampling of independent interior offsets, fixing both endpoints."""
    if np.diff(t).max() > 0.5 or (len(t) - 1) / (t[-1] - t[0]) < 25:
        raise ValueError("Baseline clock outside jitter domain")
    for _ in range(10000):
        changed = t.copy()
        changed[1:-1] += rng.uniform(-0.006, 0.006, len(t) - 2)
        gaps = np.diff(changed)
        if gaps.min() > 0 and gaps.max() <= 0.5:
            return changed
    raise ValueError("Cannot sample a valid arrival clock")


def gap_indices(t, seconds):
    """Drop interior frames, seeking the closest observed span from below near mid-clip."""
    start = np.arange(len(t))
    end = np.searchsorted(t, t + seconds + 1e-12, side="right") - 1
    ok = (end > start + 1) & (start > 0) & (end < len(t) - 1)
    if not ok.any():
        raise ValueError("Insufficient samples for requested gap")
    span = t[end] - t
    offset = abs(t[end] + t - t[-1] - t[0])
    chosen = np.lexsort((offset, np.round(abs(seconds - span), 9), ~ok))[0]
    return np.r_[0 : chosen + 1, end[chosen] : len(t)], float(span[chosen])


def mirror(subject):
    folder = load_subject(subject)
    times = np.loadtxt(folder / "ground_truth.txt")[2]
    keep = np.r_[True, np.diff(times) != 0]
    video = cv2.VideoCapture(str(folder / "vid.avi"))
    try:
        if video.get(cv2.CAP_PROP_FRAME_COUNT) != len(times):
            raise ValueError("Unexpected clock")
        with tracks.FaceROI(quality=tracks.QUALITY) as face:
            collect = tracks.Collector(face, tracks.CONDITIONS["clean"])
            for ts, take in zip(times, keep, strict=True):
                success, frame = video.read()
                if not success:
                    raise ValueError("Truncated mirror source")
                if take:
                    collect(cv2.flip(frame, 1), ts)
                del frame
    finally:
        video.release()
    dest = ROOT / "benchmark/.cache/phase5b2_mirror"
    dest.mkdir(exist_ok=True, parents=True)
    temp = dest / f"{subject}.npz"
    np.savez(
        temp,
        t=times[keep],
        crops=collect.crops,
        regions=collect.regions,
        seen=collect.seen,
        valid=collect.valid,
    )
    archived = dest / f"{subject}_{sha(temp)}.npz"
    temp.replace(archived)
    return archived


def optical(track, ix, t, grid, gated=False):
    return signals.classical(grid, t, track["regions"][ix], track["valid"][ix], ["POS"], gated)[
        "POS"
    ]


def evaluate(subject, source, flipped, archive):
    s = require_tuning(subject)
    with np.load(source, allow_pickle=False) as f, np.load(flipped, allow_pickle=False) as m:
        clean, mirrored = dict(f), dict(m)
    np.testing.assert_array_equal(clean["t"], mirrored["t"])
    engine = scan.RecordedScan(enabled=True)
    if engine.session is None:
        raise RuntimeError(engine.problem.reason)
    rows = []
    arrays = {}
    for sec in DURATIONS:
        for i, grid, ix, ref in signals.windows(clean, sec):
            uid = window_id(s, sec, i)
            t = clean["t"][ix]
            gt = signals.bvp_welch_4096(
                signals.uniform(grid, clean["ref_t"][ref], clean["bvp"][ref])
            )
            meta = dict(subject=s, seconds=sec, window=i, gt=gt)
            base = store_wave(arrays, uid + "_POS", optical(clean, ix, t, grid))
            gated = optical(clean, ix, t, grid, True)
            if gated is not None:
                gated = store_wave(arrays, uid + "_gated", gated)
            neural = archive[uid + "_5b2_filtered"]
            indices = np.arange(ix.start, ix.stop)
            variations = []
            for hz in (25, 20, 15):
                ids = subsample(t, hz, grid[0] + np.arange(sec * hz) / hz)
                variations.append((str(hz), clean, indices[ids], t[ids], None))
            variations.append(("mirror", mirrored, indices, t, None))
            # A pre-existing gap outside the production policy cannot be made valid by jitter.
            for seed in SEEDS:
                case = f"jitter_{seed}"
                if np.diff(t).max() > 0.5:
                    for method in ("POS", "EfficientPhys"):
                        rows.append(
                            dict(**meta, case=case, method=method, reason="baseline_capture_gap")
                        )
                    continue
                rng = np.random.default_rng([seed, s, sec, i])
                variations.append((case, clean, indices, jitter(t, rng), None))
            for gap in GAPS:
                case = f"gap_{gap}"
                if np.diff(t).max() > 0.5:
                    for method in ("POS", "EfficientPhys"):
                        rows.append(
                            dict(**meta, case=case, method=method, reason="baseline_capture_gap")
                        )
                    continue
                ids, realized = gap_indices(t, gap)
                variations.append((case, clean, indices[ids], t[ids], realized))
            for case, track, ids, ts, span in variations:
                prefix = uid + "_" + case
                arrays[prefix + "_t"] = ts
                common = dict(
                    **meta,
                    case=case,
                    native_frames=len(ts),
                    realized_gap_s=span,
                    max_gap_s=float(np.diff(ts).max()),
                    fps=float((len(ts) - 1) / (ts[-1] - ts[0])),
                )
                band = store_wave(arrays, prefix + "_POS", optical(track, ids, ts, grid))
                rows.append(dict(**common, method="POS", **metrics(base, band)))
                if case == "25":
                    alt = optical(track, ids, ts, grid, True)
                    item = dict(**common, method="POS_gated")
                    if alt is not None and gated is not None:
                        item.update(metrics(gated, store_wave(arrays, prefix + "_POS_gated", alt)))
                    else:
                        item["reason"] = "no_paired_gated_support"
                    rows.append(item)
                item = dict(**common, method="EfficientPhys")
                if case.startswith("jitter"):
                    # Native network input is identical. Only the waveform clock changes.
                    scan.clock(ts, sec, start_sec=grid[0])
                    native = archive[uid + "_native_5b2"]
                    signal = np.interp(grid, ts, native)
                    filtered = store_wave(arrays, prefix + "_EfficientPhys", signal)
                else:
                    result = engine.analyze_crops(
                        track["crops"][ids],
                        track["seen"][ids],
                        ts,
                        seconds=sec,
                        start_sec=grid[0],
                        max_frame_gap_sec=1.0 if span else 0.5,
                    )
                    if result.status != "ok":
                        if result.status != "refused":
                            raise ValueError(result.reason)
                        item["reason"] = result.code
                        rows.append(item)
                        continue
                    arrays[prefix + "_native"] = result.native_waveform
                    filtered = store_wave(
                        arrays, prefix + "_EfficientPhys", result.waveform, result.filtered
                    )
                item.update(metrics(neural, filtered))
                rows.append(item)
    print("Stress complete", s, flush=True)
    return rows, arrays


def run(folder, expected):
    stamp = {**provenance(expected), **cache_info()}
    parity = checked(folder / "parity.json", stamp)
    waveform = folder / "parity_waves.npz"
    if not parity["passed"] or sha(waveform) != parity["wave_sha256"]:
        raise RuntimeError("Passing parity and verified waveforms required")
    with np.load(waveform, allow_pickle=False) as f:
        archive = dict(f)
    if json.loads(str(archive["provenance"])) != stamp:
        raise ValueError("Wrong native waveform provenance")
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        mirrors = dict(zip(SUBJECTS, pool.map(mirror, SUBJECTS), strict=True))
    hashes = {str(require_tuning(s)): sha(p) for s, p in mirrors.items()}
    stamp.update(mirror_sha256=cache_hash(hashes), mirror_tracks=hashes)
    sources = paths()
    rows = []
    waves = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(evaluate, s, sources[s], mirrors[s], archive) for s in SUBJECTS]
        for future in futures:
            batch, data = future.result()
            rows.extend(batch)
            waves.update(data)
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"] + "_" + row["case"]].append(row)
    stats = {key: compare(group, STRESS, partial=True) for key, group in groups.items()}
    worst = {}
    for method in ("POS", "EfficientPhys"):
        for sec in DURATIONS:
            trials = [(seed, stats[f"{method}_jitter_{seed}"][str(sec)]) for seed in SEEDS]
            worst[f"{method}_{sec}"] = dict(
                aggregate=max(trials, key=lambda pair: pair[1]["drift"])[0],
                subject=max(trials, key=lambda pair: pair[1]["worst"]["drift"])[0],
                passed=all(pair[1]["passed"] for pair in trials),
            )
    guards = {
        hz: all(r.get("reason") == "low_fps" for r in groups["EfficientPhys_" + hz])
        for hz in ("15", "20")
    }
    if any(stamp[k] != v for k, v in {**provenance(expected), **cache_info()}.items()):
        raise ValueError("Source changed during stress testing")
    write_waves(folder / "stress_waves.npz", stamp, waves)
    save(
        folder / "stress.json",
        stamp,
        windows=rows,
        summary=stats,
        worst_seed=worst,
        low_fps_refusals=guards,
        wave_sha256=sha(folder / "stress_waves.npz"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    run(args.folder, args.expected_commit)
