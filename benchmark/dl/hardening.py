"""Phase 5B.2 parity gate. Operates on the same native crop tracks as Phase 5A."""

import argparse
import csv
import json
import os
from datetime import datetime, timezone

import numpy as np

from app.core import onnx_rppg as scan
from benchmark.dl import gate_audit
from benchmark.dl.protocol import DURATIONS, ROOT, require_tuning
from benchmark.dl.source import FROZEN, provenance, reference_file, save, sha
from benchmark.dl.tuning import paths
from benchmark.dl.waveforms import (
    BIN_BPM,
    LIMITS,
    STRESS,
    cache_info,
    compare,
    metrics,
    paired,
    store_wave,
    write_waves,
)
from benchmark.phase5 import evaluation, models, profile, signals


def saved_rows():
    result = {}
    with reference_file().open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            subject = require_tuning(int(row["subject"]))
            if row["split"] != "tuning":
                raise ValueError("Unexpected split")
            if (row["condition"], row["gated"], row["method"]) != (
                "clean",
                "False",
                "EfficientPhys",
            ):
                continue
            key = subject, int(row["seconds"]), int(row["window"])
            if key in result or row["ok"] != "True":
                raise ValueError("Unexpected archived schedule")
            result[key] = row
    return result


def window_id(s, sec, i):
    return f"s{require_tuning(s)}_{sec}_{i}"


def score(s, track, model, engine, saved, waves):
    require_tuning(s)
    rows = []
    t_all = track["t"]
    for sec in DURATIONS:
        for i, grid, ix, ref in signals.windows(track, sec):
            src = saved.pop((s, sec, i))
            t, seen = t_all[ix], track["seen"][ix]
            faces = track["crops"][ix]
            if int(src["frames"]) != len(t) or float(src["start_s"]) != grid[0]:
                raise ValueError("Schedule mismatch")
            opts = dict(seconds=sec, start_sec=grid[0])
            # Record actual production refusals without inferring a second time.
            production_code = None
            try:
                scan.clock(t, **opts)
                scan.native_faces(faces, seen, t)
            except scan.Refusal as error:
                refusal = engine.analyze_crops(faces, seen, t, **opts)
                production_code = refusal.code
                if production_code != error.code or refusal.status != "refused":
                    raise ValueError("Production refusal mismatch") from error
            outcome = engine.analyze_crops(faces, seen, t, max_frame_gap_sec=1.0, **opts)
            if outcome.status != "ok":
                raise ValueError(outcome.reason)
            native = np.cumsum(model.raw(evaluation.fill_crops(faces, seen)), dtype=float)
            before = signals.uniform(grid, t, native)
            prefix = window_id(s, sec, i)
            waves[prefix + "_t"] = t
            waves[prefix + "_grid"] = grid
            waves[prefix + "_native_5a"] = native
            waves[prefix + "_native_5b2"] = outcome.native_waveform
            a = store_wave(waves, prefix + "_5a", before)
            b = store_wave(waves, prefix + "_5b2", outcome.waveform, outcome.filtered)
            result = metrics(a, b)
            ref_wave = signals.uniform(grid, track["ref_t"][ref], track["bvp"][ref])
            gt = signals.bvp_welch_4096(ref_wave)
            expected = float(src["bvp_welch_4096_pred"])
            if (
                gt != float(src["bvp_welch_4096_gt"])
                or result["before_bpm"] != expected
                or result["after_bpm"] != outcome.bpm
            ):
                raise ValueError(f"Frozen DSP or archived prediction mismatch {prefix}")
            rows.append(
                dict(
                    subject=s,
                    seconds=sec,
                    window=i,
                    start_s=float(grid[0]),
                    gt=gt,
                    frames=len(t),
                    untracked=int((~seen).sum()),
                    production_code=production_code,
                    max_capture_gap_s=float(np.diff(t).max()),
                    max_tracked_gap_s=float(np.diff(t[seen]).max()),
                    native_r=paired(native, outcome.native_waveform),
                    raw_r=paired(before, outcome.waveform),
                    **result,
                )
            )
    return rows


def execute(expected):
    stamp = provenance(expected)
    stamp.update(cache_info())
    saved = saved_rows()
    folder = (
        ROOT
        / "experiments"
        / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "_phase5b2_validated")
    )
    folder.mkdir()
    print(folder, flush=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    profile.configure()
    manifest = json.loads(FROZEN.read_bytes())
    (entry,) = [x for x in json.loads(models.MANIFEST.read_bytes()) if x["name"] == "EfficientPhys"]
    model = models.Predictor(entry, manifest["accuracy_device"])
    engine = scan.RecordedScan(enabled=True)
    if engine.session is None:
        raise RuntimeError(engine.problem.reason)
    save(
        folder / "config.json",
        stamp,
        parity=LIMITS,
        stress=STRESS,
        bin_bpm=BIN_BPM,
        device=manifest["accuracy_device"],
        production_gap_s=0.5,
        parity_gap_s=1.0,
        calibration="unchanged",
        seeds=list(range(101, 106)),
        gaps_s=[0.1, 0.25, 0.5, 1.0],
        latency_limits=dict(ms_frame=66.7, clip_20=40, clip_10=20, determinism_pct=100),
    )
    save(folder / "gate.json", stamp, **gate_audit.verify())
    rows = []
    waves = {}
    for subject, path in paths().items():
        require_tuning(subject)
        with np.load(path, allow_pickle=False) as source:
            rows.extend(score(subject, dict(source), model, engine, saved, waves))
        print("Parity subject", subject, "total", len(rows), flush=True)
    if saved or len(rows) != 65:
        raise RuntimeError("Not all archived windows matched")
    summary = compare(rows, LIMITS)
    counts = {sec: r["n"] for sec, r in summary.items()}
    if counts != {"20": 21, "10": 44}:
        raise ValueError("Expected exactly the 5A schedule")
    correlations = {}
    for k in ("native_r", "raw_r", "filtered_r"):
        values = [x[k] for x in rows]
        correlations[k] = dict(min=min(values), median=float(np.median(values)))
    flagged = [x for x in rows if x["filtered_r"] >= 0.999 and abs(x["delta_bpm"]) > 0.25]
    passed = all(x["passed"] for x in summary.values()) and all(
        x["filtered_r"] >= LIMITS["waveform_r"] for x in rows
    )
    if {**provenance(expected), **cache_info()} != stamp:
        raise ValueError("Source changed during measurement")
    write_waves(folder / "parity_waves.npz", stamp, waves)
    save(
        folder / "parity.json",
        stamp,
        windows=rows,
        summary=summary,
        correlations=correlations,
        adjacent_bin_review=flagged,
        passed=passed,
        wave_sha256=sha(folder / "parity_waves.npz"),
    )
    print(correlations, "gate:", passed, flush=True)
    if not passed:
        raise SystemExit("STOP: parity failed. No stress or AC profiling permitted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-commit", required=True)
    execute(parser.parse_args().expected_commit)
