"""Window-matched metrics and lossless native/30 Hz pulse evidence."""

import hashlib
import json
from statistics import mean

import numpy as np
from scipy import signal

from app.core import dsp
from benchmark.dl.protocol import DURATIONS, SUBJECTS, require_tuning
from benchmark.dl.source import B, sha
from benchmark.dl.tuning import paths
from benchmark.phase5.signals import FS, NFFT

BIN_BPM = FS / NFFT * 60
LIMITS = dict(aggregate=0.25, subject=1.0, waveform_r=0.999)
STRESS = dict(aggregate=0.5, subject=1.5)


def cache_hash(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def cache_info():
    expected = json.loads((B / "config.json").read_bytes())["tracks_sha256"]
    current = {str(require_tuning(s)): sha(p) for s, p in paths().items()}
    if current != expected:
        raise ValueError("Original crop cache differs from the Phase 5B archive")
    return dict(crop_cache_sha256=cache_hash(current), track_hashes=current)


def write_waves(path, stamp, arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, provenance=json.dumps(stamp, sort_keys=True), **arrays)


def spectrum(band):
    """The frozen single-segment Welch endpoint, accepting already filtered input."""
    f, p = signal.welch(
        band, fs=FS, window="hann", nperseg=len(band), noverlap=0, nfft=NFFT, detrend=False
    )
    keep = (f >= 0.70) & (f <= 3.0)
    i = np.flatnonzero(keep)[np.argmax(p[keep])]
    return float(f[i] * 60), dict(index=int(i), powers=p[i - 1 : i + 2].tolist())


def paired(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def metrics(before, after):
    a, pa = spectrum(before)
    b, pb = spectrum(after)
    r = paired(before, after)
    return dict(
        before_bpm=a,
        after_bpm=b,
        delta_bpm=b - a,
        filtered_r=r,
        peak_flip=abs(b - a) >= 60 * FS / len(before),
        waveform_divergence=r < 0.99,
        adjacent_bins=[pa, pb] if a != b else None,
    )


def compare(rows, limits, *, partial=False):
    result = {}
    for row in rows:
        require_tuning(row["subject"])
    for sec in DURATIONS:
        subset = [r for r in rows if r["seconds"] == sec]
        scores = []
        for s in SUBJECTS:
            group = [r for r in subset if r["subject"] == s and "after_bpm" in r]
            if not group:
                if not partial:
                    raise ValueError(f"No pairs for subject {s}")
                continue
            a, b = (
                mean(abs(x[key] - x["gt"]) for x in group) for key in ("before_bpm", "after_bpm")
            )
            scores.append(
                dict(
                    subject=s,
                    n=len(group),
                    before=a,
                    after=b,
                    drift=abs(b - a),
                    mean_abs_change=mean(abs(x["after_bpm"] - x["before_bpm"]) for x in group),
                )
            )
        retained = sum(x["n"] for x in scores)
        info = dict(
            subjects=scores,
            n=retained,
            total=len(subset),
            n_subjects=len(scores),
            coverage_pct=100 * retained / len(subset) if subset else None,
        )
        if scores:
            a, b = (mean(x[k] for x in scores) for k in ("before", "after"))
            worst = max(scores, key=lambda x: x["drift"])
            info.update(
                before=a,
                after=b,
                drift=abs(b - a),
                worst=worst,
                mean_abs_change=mean(x["mean_abs_change"] for x in scores),
                passed=len(scores) == len(SUBJECTS)
                and abs(b - a) <= limits["aggregate"]
                and worst["drift"] <= limits["subject"],
            )
        else:
            info["passed"] = False
        result[str(sec)] = info
    return result


def store_wave(arrays, prefix, raw, band=None):
    arrays[prefix + "_raw"] = raw
    arrays[prefix + "_filtered"] = dsp.bandpass(raw) if band is None else band
    return arrays[prefix + "_filtered"]
