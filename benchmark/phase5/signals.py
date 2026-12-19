"""Window-local paired clocks, fixed classical projections and two spectral endpoints."""

import numpy as np
from scipy import signal

from app.core import dsp
from app.core.face_roi import ROI_INDICES
from app.core.multi_roi import fuse_rois

CLASSICAL = ("POS", "CHROM", "OMIT", "GREEN")
RESOLUTIONS = ("bvp_welch_4096", "toolbox_fft", "device_hr")
SNR_LIMIT = -1.0
FS = 30
NFFT = 4096


def windows(data, seconds):
    """Complete non-overlapping windows only. Neither stream borrows another window."""
    t, ref = data["t"], data["ref_t"]
    start = max(t[0], ref[0])
    n = 0
    while start + seconds - 1 / FS <= min(t[-1], ref[-1]) + 1e-9:
        end = start + seconds
        a, b = np.searchsorted(t, [start, end])
        c, d = np.searchsorted(ref, [start, end])
        yield (n, start + np.arange(FS * seconds) / FS, slice(a, b), slice(c, d))
        n += 1
        start = end


def uniform(grid, t, x):
    """Linear interpolation, holding in-window endpoints at sub-frame edges."""
    if len(t) != len(x) or len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(t).all():
        raise ValueError("Expected increasing acquisition times and aligned samples")
    if np.ndim(x) == 1:
        return np.interp(grid, t, x)
    return np.column_stack([np.interp(grid, t, col) for col in x.T])


def bvp_welch_4096(x):
    x = np.asarray(x, dtype=float)
    if len(x) > NFFT or not np.isfinite(x).all() or np.ptp(x) <= 1e-12:
        raise dsp.NoSignalError("No valid pulse for full-window Welch")
    band = dsp.bandpass(x)
    f, p = signal.welch(
        band, fs=FS, window="hann", nperseg=len(band), noverlap=0, nfft=NFFT, detrend=False
    )
    keep = (f >= 0.7) & (f <= 3.0)
    return float(60 * f[keep][np.argmax(p[keep])])


def support(grid, t, valid):
    times = t[valid]
    return (
        len(times) >= 2
        and times[0] - grid[0] <= 0.5
        and grid[-1] - times[-1] <= 0.5
        and np.diff(times).max() <= 0.5
    )


def classical(grid, t, regions, valid, methods, gated):
    traces = {}
    for j, k in enumerate(ROI_INDICES):
        ok = np.isfinite(regions[:, j]).all(axis=1)
        if gated:
            ok &= valid
            if not support(grid, t, ok):
                continue
        if ok.sum() >= 2:
            traces[k] = uniform(grid, t[ok], regions[ok, j])
    outputs = {}
    for method in methods:
        try:
            fusion = fuse_rois(
                traces, method, "dynamic_snr_weighted", SNR_LIMIT, use_quality_gate=gated
            )
            outputs[method] = fusion.pulse
        except dsp.NoSignalError:
            if not gated:
                raise
            outputs[method] = None
    return outputs


def scores(raw, ref, device, scorer):
    bvp = bvp_welch_4096(ref)
    pred = bvp_welch_4096(raw)
    gt, fft, snr, _ = scorer(raw, ref, fs=FS, diff_flag=False, use_bandpass=True, hr_method="FFT")
    if not np.isfinite([gt, fft, snr, bvp, pred]).all():
        raise ValueError("Nonfinite window score")
    return dict(
        bvp_welch_4096_gt=bvp,
        bvp_welch_4096_pred=pred,
        toolbox_fft_gt=float(gt),
        toolbox_fft_pred=float(fft),
        device_hr_gt=float(np.mean(device)),
        device_hr_pred=pred,
        device_dropouts=int(((device < 40) | (device > 200)).sum()),
        snr_db=float(snr),
    )
