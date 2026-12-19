"""Timestamp alignment and the rPPG-Toolbox unsupervised evaluation schedule."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np

from app.core import dsp
from app.core.multi_roi import fuse_rois
from app.core.pipeline import MAX_GAP_SEC, extract_pulse


def _supported(grid, source_t, gap=MAX_GAP_SEC):
    """Exclude extrapolation and gaps, including missing runs of face detections."""
    if not len(source_t):
        return np.zeros(len(grid), dtype=bool)
    right = np.searchsorted(source_t, grid).clip(0, len(source_t) - 1)
    left = (right - 1).clip(0)
    exact = np.minimum(abs(source_t[left] - grid), abs(source_t[right] - grid)) < 1e-8
    return exact | (
        (grid >= source_t[0]) & (grid <= source_t[-1]) & (source_t[right] - source_t[left] <= gap)
    )


def align(trace, *, bridge_paired=False):
    """Retain elapsed time across gaps and align both modalities to the same grid."""
    trace.validate()
    for clock in (trace.frame_t, trace.ppg_t):
        if np.median(np.diff(clock)) >= 1 / (2 * 3.3):
            raise ValueError("Sampling is too sparse for the Toolbox band. Check timestamp units.")
        if np.max(np.diff(clock)) > 60:
            raise ValueError("Discontinuous clock. Split the recording at the discontinuity.")
    t = trace.frame_t
    support = (t >= trace.ppg_t[0]) & (t <= trace.ppg_t[-1])
    if support.sum() < 2:
        raise ValueError("Video and reference clocks do not overlap")
    tracked = np.isfinite(trace.rgb).all(axis=1)
    # Preserve the schedule even on a complete detection failure. Masked points
    # cannot reach the extractors or scorer.
    if tracked.any():
        rgb = np.column_stack([np.interp(t[support], t[tracked], c) for c in trace.rgb[tracked].T])
    else:
        rgb = np.zeros((support.sum(), 3))
    grid, uniform = dsp.resample_uniform(t[support], rgb)
    reference = np.interp(grid, trace.ppg_t, trace.ppg)
    # Only paired capture stalls, never fill a lost detection across a long gap.
    gap = 1.0 if bridge_paired and trace.clock == "paired_ubfc_row_3" else MAX_GAP_SEC
    optical = _supported(grid, t[tracked])
    if gap > MAX_GAP_SEC:
        optical |= (~_supported(grid, t)) & _supported(grid, t[tracked], gap)
    usable = optical & _supported(grid, trace.ppg_t, gap)
    return grid, uniform, reference, usable


def _extract_segments(method, rgb, usable):
    """Apply the unmodified app projection once per contiguous, supported segment."""
    output = np.full(len(rgb), np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, usable, False]))
    for start, stop in edges.reshape(-1, 2):
        if method in ("POS", "CHROM") and stop - start < int(1.6 * dsp.FS):
            continue
        output[start:stop] = extract_pulse(method, rgb[start:stop])
    return output


REASONS = {
    "BLUR": "blur",
    "LOW_LIGHT": "low_light",
    "OVEREXPOSED": "overexposed",
    "EXCESSIVE_ROTATION": "head_pose",
    "EXCESSIVE_MOTION": "motion",
    "OCCLUDED_SKIN": "low_skin_pixels",
    "NO_FACE": "no_face",
    "POSE_UNAVAILABLE": "head_pose",
    "INVALID_LANDMARKS": "no_face",
}


def _rejection(trace, start, end):
    left, right = np.searchsorted(trace.frame_t, [start, end])
    events = Counter(
        REASONS.get(w, "other") for reasons in trace.frame_reasons[left:right] for w in reasons
    )
    if events:
        return events.most_common(1)[0][0]
    if np.diff(trace.frame_t[left:right]).max(initial=0) > MAX_GAP_SEC:
        return "clock_gap"
    return "low_skin_pixels"


def window_codes(trace, start, end, primary):
    a, b = np.searchsorted(trace.frame_t, [start, end])
    counts = Counter(c for codes in trace.frame_codes[a:b] for c in codes)
    if np.diff(trace.frame_t[a:b]).max(initial=0) > MAX_GAP_SEC:
        counts["clock_gap"] += 1
    if not counts and primary:
        counts[primary] = 1
    return counts


def _welch(row, trace, predicted, target, start, end):
    """Use actual time-indexed HR samples when present, never the optical signal."""
    if len(predicted) < 28:
        row["welch_hr_status"] = "short_tail"
        return
    try:
        pred, _ = dsp.estimate_bpm_snr(dsp.bandpass(predicted))
        if trace.hr is not None:
            a, b = np.searchsorted(trace.ppg_t, [start, end])
            device = trace.hr[a:b]
            if not len(device) or np.mean(device) <= 0:
                row["welch_hr_status"] = "invalid_device_hr"
                return
            gt = float(device.mean())
            row["hr_samples"] = len(device)
            row["hr_below_40"] = int((device < 40).sum())
        else:
            gt, _ = dsp.estimate_bpm_snr(dsp.bandpass(target))
    except dsp.NoSignalError:
        row["welch_hr_status"] = "no_spectrum"
        return
    row.update(welch_hr_predicted_bpm=pred, welch_hr_ground_truth_bpm=gt, welch_hr_status="ok")


def score_record(
    record,
    trace,
    methods,
    window,
    scorer,
    known=None,
    *,
    roi_mode="static_3roi",
    min_roi_snr_db=0.0,
    use_quality_gate=False,
    windowed_static=False,
):
    grid, rgb, ref, usable = align(trace, bridge_paired=not use_quality_gate)
    n = len(grid)
    size = min(n, round(window["WINDOW_SIZE"] * dsp.FS)) if window["USE_SMALLER_WINDOW"] else n
    if size < 1:
        raise ValueError("Empty evaluation window")
    aligned = {}
    if roi_mode != "static_3roi" or windowed_static:
        for name, colors in trace.regions.items():
            if roi_mode == "single" and name != "forehead":
                continue
            _, samples, _, valid = align(
                replace(trace, rgb=colors), bridge_paired=not use_quality_gate
            )
            aligned[name] = samples, valid

    rows = []
    for method in methods:
        # Preserve the Phase 2 extractor's whole-segment behavior for the static control.
        baseline = (
            _extract_segments(method, rgb, usable)
            if roi_mode == "static_3roi" and not windowed_static
            else None
        )
        for i in range(0, n, size):
            section = slice(i, i + size)
            target = ref[section]
            start = grid[i] if i else max(trace.frame_t[0], trace.ppg_t[0])
            end = grid[i + size] if i + size < n else np.nextafter(grid[-1], np.inf)
            row = dict(
                subject=record.subject,
                session=record.session,
                algorithm=method,
                window=i // size,
                start_s=float(grid[i]),
                last_sample_s=float(grid[i + len(target) - 1]),
                n_samples=len(target),
                status="ok",
                ground_truth_bpm=None,
                predicted_bpm=None,
                snr_db=None,
                roi_mode=roi_mode,
                roi_weights=None,
                rejection_reason=None,
                snr_fallback=False,
                context_samples=0,
                max_frame_gap_s=float(
                    np.diff(
                        trace.frame_t[
                            np.searchsorted(trace.frame_t, start) : np.searchsorted(
                                trace.frame_t, end
                            )
                        ]
                    ).max(initial=0)
                ),
                toolbox_fft_ground_truth_bpm=None,
                toolbox_fft_predicted_bpm=None,
                welch_hr_ground_truth_bpm=None,
                welch_hr_predicted_bpm=None,
                welch_hr_status=None,
                hr_source="device_row_2" if trace.hr is not None else "bvp_welch",
                hr_samples=None,
                hr_below_40=None,
                roi_snr_db=None,
            )
            row["reason_codes"] = ()
            row["frame_causes"] = {}
            rows.append(row)
            if known is not None:
                # A window spanning a programmed rate transition has no single oracle BPM.
                first = int(max(0, row["start_s"]) // known["window_sec"])
                last = int(row["last_sample_s"] // known["window_sec"])
                row["programmed_bpm"] = known["bpm"][first] if first == last else None
            if len(target) <= 9:
                row["status"] = "short_tail"
                continue
            if baseline is not None:
                predicted = baseline[section]
                if not np.isfinite(predicted).all():
                    row["status"] = "unsupported_interval"
                    row["rejection_reason"] = _rejection(trace, start, end)
                    row["frame_causes"] = dict(
                        window_codes(trace, start, end, row["rejection_reason"])
                    )
                    row["reason_codes"] = ("temporal_frame_support", *row["frame_causes"])
                    continue
            else:
                # For an ungated short tail use preceding optical context only for
                # projection and ranking, then score just the original tail samples.
                short = len(target) < int(1.6 * dsp.FS)
                left = max(0, n - int(1.6 * dsp.FS)) if short and not use_quality_gate else i
                row["context_samples"] = i - left
                context = slice(left, i + size)
                supported = {
                    key: samples[context]
                    for key, (samples, valid) in aligned.items()
                    if valid[context].all()
                }
                if not supported:
                    row["status"] = "unsupported_interval"
                    row["rejection_reason"] = _rejection(trace, start, end)
                    row["frame_causes"] = dict(
                        window_codes(trace, start, end, row["rejection_reason"])
                    )
                    row["reason_codes"] = ("temporal_frame_support", *row["frame_causes"])
                    continue
                try:
                    if short and (use_quality_gate or n < int(1.6 * dsp.FS)):
                        row["status"] = "short_roi_window"
                        continue
                    fusion = fuse_rois(
                        supported,
                        method,
                        roi_mode,
                        min_roi_snr_db,
                        use_quality_gate=use_quality_gate,
                    )
                except dsp.NoSignalError:
                    row["status"] = "no_qualified_roi"
                    row["rejection_reason"] = "low_snr"
                    continue
                predicted = fusion.pulse[i - left :]
                row["snr_fallback"] = fusion.fallback
                row["roi_weights"] = json.dumps(fusion.weights, allow_nan=False)
                row["roi_snr_db"] = json.dumps(
                    {
                        key: val if np.isfinite(val) else "Infinity"
                        for key, val in fusion.snr_db.items()
                    },
                    allow_nan=False,
                )
            if np.ptp(target) <= 1e-12:
                row["status"] = "flat_reference"
            elif np.ptp(predicted) <= 1e-12:
                row["status"] = "flat_prediction"
            else:
                gt, pred, snr, _ = scorer(
                    predicted,
                    target,
                    fs=int(dsp.FS),
                    diff_flag=False,
                    use_bandpass=True,
                    hr_method="FFT",
                )
                if np.isfinite([gt, pred, snr]).all() and gt > 0:
                    row.update(
                        ground_truth_bpm=float(gt),
                        predicted_bpm=float(pred),
                        snr_db=float(snr),
                        toolbox_fft_ground_truth_bpm=float(gt),
                        toolbox_fft_predicted_bpm=float(pred),
                    )
                    _welch(row, trace, predicted, target, start, end)
                else:
                    row["status"] = "nonfinite_score"
    for row in rows:
        if row["status"] != "ok" and not row["reason_codes"]:
            row["reason_codes"] = (row["rejection_reason"] or row["status"],)
    return rows
