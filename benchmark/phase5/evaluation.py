"""Evaluate fixed windows of a single shared track. No reference enters any estimator."""

from collections import Counter

import numpy as np

from app.core import dsp
from app.core.face_roi import ROI_INDICES
from benchmark.phase5.signals import (
    CLASSICAL,
    SNR_LIMIT,
    classical,
    scores,
    support,
    uniform,
    windows,
)

UNSUPPORTED = "unsupported_no_roi_signal"


class PrimaryCoverageError(RuntimeError):
    """No publication without primary data from every held-out subject."""


def require_primary(rows, subjects):
    retained = {r["subject"] for r in rows if r["seconds"] == 20 and not r["gated"] and r["ok"]}
    missing = set(subjects) - retained
    if missing:
        raise PrimaryCoverageError(f"No paired 20 s windows for subjects {sorted(missing)}")


def fill_crops(crops, valid):
    """Fill detector losses with the nearest tracked crop within this window only."""
    if valid.all():
        return crops
    idx = np.flatnonzero(valid)
    if not len(idx):
        return None
    indexes = np.arange(len(crops))
    j = np.searchsorted(idx, indexes).clip(0, len(idx) - 1)
    left = idx[(j - 1).clip(0)]
    right = idx[j]
    return crops[np.where(abs(left - indexes) <= abs(right - indexes), left, right)]


def neural_wave(model, frames, t, grid):
    raw = model.raw(frames)
    # Both audited checkpoints predict differences.
    return uniform(grid, t, np.cumsum(raw, dtype=float))


def rejection_details(reason, grid, t, valid, regions, codes):
    """Supplement legacy window labels without changing fusion or scoring."""
    if not reason:
        return {}
    if reason == "frame_support_or_snr":
        available = np.isfinite(regions).all(axis=2)
        has_support = any(support(grid, t, valid & mask) for mask in available.T)
        reason = "low_snr" if has_support else "frame_support"
    if reason != "frame_support":
        return {"check": reason}
    causes = Counter()
    if codes is not None:
        causes.update(code for text in codes for code in text.split(",") if code)
    if np.diff(t).max(initial=0) > 0.5:
        causes["clock_gap"] += 1
    if not causes and valid.all():
        causes["low_skin_pixels"] += 1
    return dict(
        check="temporal_frame_support",
        frame_counts=dict(causes),
        frame_codes_available=codes is not None,
    )


def evaluate(record, data, condition, models, scorer, split, audit=None):
    rows = []
    gates = (False, True) if condition == "clean" else (False,)
    methods = CLASSICAL if condition == "clean" else CLASSICAL[:3]
    for sec in (20, 10):
        count = 0
        for i, grid, a, b in windows(data, sec):
            count += 1
            t = data["t"][a]
            seen = data["seen"][a]
            valid = data["valid"][a]
            device = data["hr"][b]
            ref = uniform(grid, data["ref_t"][b], data["bvp"][b])
            base = {}
            failure = None
            for gate in gates:
                try:
                    pred = classical(grid, t, data["regions"][a], valid, methods, gate)
                except dsp.NoSignalError as exc:
                    counts = np.isfinite(data["regions"][a]).all(axis=2).sum(axis=0)
                    # A trace needs two finite observations for resampling. Never turn
                    # unrelated DSP, model or reference failures into paired exclusions.
                    if (
                        split != "test"
                        or gate
                        or str(exc) != "No supported regions"
                        or counts.max() >= 2
                    ):
                        raise
                    failure = dict(
                        valid_roi_samples_by_region=dict(
                            zip(ROI_INDICES, counts.tolist(), strict=True)
                        ),
                        classical_error=f"app.core.dsp.NoSignalError: {exc}",
                        neural_crop_available=bool(seen.any()),
                    )
                    pred = dict.fromkeys(methods)

                reasons = {m: "frame_support_or_snr" for m, p in pred.items() if p is None}
                ok = seen & valid if gate else seen
                frames = fill_crops(data["crops"][a], ok) if models else None
                for model in models:
                    if frames is None or (gate and not support(grid, t, ok)):
                        if not gate and failure is None:
                            raise ValueError("No face support in an ungated window")
                        pred[model.name] = None
                        reasons[model.name] = "frame_support"
                        continue
                    if gate and np.array_equal(ok, seen):
                        pulse = base[model.name]
                    else:
                        pulse = neural_wave(model, frames, t, grid)
                    if not gate:
                        base[model.name] = pulse
                    if failure and (not np.isfinite(pulse).all() or np.ptp(pulse) <= 1e-12):
                        pulse = None
                    elif gate and dsp.estimate_bpm_snr(dsp.bandpass(pulse))[1] < SNR_LIMIT:
                        pulse = None
                        reasons[model.name] = "low_snr"
                    pred[model.name] = pulse
                for method, pulse in pred.items():
                    row = dict(
                        subject=record.subject,
                        split=split,
                        condition=condition,
                        synthetic_perturbation=condition != "clean",
                        method=method,
                        seconds=sec,
                        gated=gate,
                        window=i,
                        start_s=float(grid[0]),
                        frames=len(t),
                        grid_samples=len(grid),
                        n_valid=int(valid.sum()),
                        n_tracked=int(seen.sum()),
                        max_gap_s=float(np.max(np.diff(t))),
                        extracted=pulse is not None,
                        ok=pulse is not None and failure is None,
                        reason=UNSUPPORTED if failure else reasons.get(method, ""),
                        **(failure or {}),
                    )
                    row["rejection_details"] = rejection_details(
                        row["reason"],
                        grid,
                        t,
                        valid,
                        data["regions"][a],
                        data["frame_codes"][a] if "frame_codes" in data else None,
                    )
                    if row["ok"]:
                        row.update(scores(pulse, ref, device, scorer))
                        if audit is not None:
                            audit.check(row, pulse, ref)
                    rows.append(row)
        if split == "test" and sec == 20:
            require_primary(rows, [record.subject])
        if not count:
            raise ValueError(f"Subject {record.subject} has no complete {sec} s windows")
    return rows


def recording(rec, d, condition):
    return dict(
        subject=rec.subject,
        condition=condition,
        source_sha256=str(d["source"]),
        timestamp_source=str(d["clock"]),
        frames=len(d["t"]),
        duplicates=int(d["duplicates"]),
        detected=int(d["seen"].sum()),
        valid=int(d["valid"].sum()),
        device_dropouts=int(((d["hr"] < 40) | (d["hr"] > 200)).sum()),
    )


def verify_coverage(rows, subjects, methods):
    windows = {}
    gated = {}
    excluded = Counter()
    for w in rows:
        unsupported = w.get("reason") == UNSUPPORTED
        if unsupported:
            if w["ok"] or max(w["valid_roi_samples_by_region"].values()) >= 2:
                raise ValueError("Invalid missing-ROI exclusion")
            excluded[w["subject"], w["seconds"], w["window"], w["start_s"], w["condition"]] += 1
        if not w["gated"] and not w["ok"] and not unsupported:
            raise ValueError("Incomplete ungated data")
        key = tuple(w[k] for k in ("subject", "seconds", "window", "start_s", "condition"))
        groups = gated if w["gated"] else windows
        groups.setdefault(key, Counter())[w["method"]] += 1
    expected = {(s, n) for s in subjects for n in (10, 20)}
    if {(k[0], k[1]) for k in windows} != expected:
        raise ValueError("Missing subjects or durations")
    if gated != {k: v for k, v in windows.items() if k[-1] == "clean"}:
        raise ValueError("Gated and ungated schedules differ")
    if any(count != 2 * len(methods) for count in excluded.values()):
        raise ValueError("Unsupported windows must be excluded for every method and gate")
    require_primary(rows, subjects)
    for key, counts in windows.items():
        required = Counter(methods)
        if key[-1] != "clean":
            del required["GREEN"]
        if counts != required:
            raise ValueError("Incomplete ungated method coverage")
