"""Classical rPPG projections. Inputs are uniformly timed (N, 3) RGB intensities."""

import math

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from . import dsp

ALGORITHMS = ("GREEN", "CHROM", "POS", "OMIT", "LGI")


def _rgb(rgb):
    samples = np.asarray(rgb, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[1] != 3 or len(samples) == 0:
        raise ValueError("Expected nonempty (N, 3) RGB samples")
    if not np.isfinite(samples).all():
        raise ValueError("RGB samples must be finite")
    return samples


def _normalized_windows(samples, length, hop):
    # Shape (window, colour, time). The input view is never modified.
    windows = sliding_window_view(samples, length, axis=0)[::hop]
    dc = windows.mean(axis=-1, keepdims=True)
    return np.divide(windows, dc, out=np.zeros_like(windows), where=np.abs(dc) > 1e-12)


def _ratio(x, y):
    scale = y.std(axis=-1, keepdims=True)
    return np.divide(
        x.std(axis=-1, keepdims=True), scale, out=np.zeros_like(scale), where=scale > 1e-12
    )


def _overlap_add(windows, hop):
    rows, width = windows.shape
    indices = hop * np.arange(rows)[:, None] + np.arange(width)
    return np.bincount(indices.ravel(), weights=windows.ravel())


def extract_green(rgb):
    """Use the unmodified green intensity as the single-channel baseline."""
    return _rgb(rgb)[:, 1].copy()


def extract_chrom(rgb, fs, low_hz, high_hz):
    """De Haan & Jeanne (2013), normalized chrominance with 50% Hann overlap."""
    samples = _rgb(rgb)
    hop = math.ceil(0.8 * fs)
    length = 2 * hop
    if length < 4 or len(samples) < length:
        raise ValueError("CHROM needs at least one 1.6-second window")
    # Reflect the edges so that a partial final window is never discarded.
    padded = np.pad(samples, ((hop, 2 * hop - 1), (0, 0)), mode="reflect")
    r, g, b = _normalized_windows(padded, length, hop).transpose(1, 0, 2)
    axes = np.stack((3 * r - 2 * g, 1.5 * r + g - 1.5 * b))
    # CHROM filters both axes before estimating alpha. The common DSP stage
    # separately applies the requested fourth-order filter to the merged pulse.
    sos = signal.butter(3, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos")
    x, y = signal.sosfiltfilt(sos, axes, axis=-1, padlen=min(21, length - 1))
    pulse = (x - _ratio(x, y) * y) * signal.windows.hann(length, sym=False)
    return _overlap_add(pulse, hop)[hop : hop + len(samples)]


def extract_pos(rgb, fs, window_sec=1.6):
    """Wang et al. (2017), plane orthogonal to skin with single-sample hops."""
    samples = _rgb(rgb)
    length = math.ceil(window_sec * fs)
    if length < 2 or len(samples) < length:
        raise ValueError("POS needs at least one complete window of two or more samples")
    r, g, b = _normalized_windows(samples, length, 1).transpose(1, 0, 2)
    first, second = g - b, g + b - 2 * r
    pulse = first + _ratio(first, second) * second
    return _overlap_add(pulse - pulse.mean(axis=1, keepdims=True), 1)


def _project_green(samples, direction):
    # Green row of (I - u u^T) applied to the 3 x N colour matrix.
    return samples[:, 1] - direction[1] * (samples @ direction)


def extract_omit(rgb):
    """Álvarez Casado & Bordallo López (2023), orthogonal matrix transformation."""
    samples = _rgb(rgb)
    basis, _ = np.linalg.qr(samples.T, mode="reduced")
    return _project_green(samples, basis[:, 0])


def extract_lgi(rgb):
    """Pilz et al. (2018), reject the dominant left singular colour direction."""
    samples = _rgb(rgb)
    basis, _, _ = np.linalg.svd(samples.T, full_matrices=False)
    return _project_green(samples, basis[:, 0])


def extract_pulse(algorithm, rgb):
    """Dispatch a uniform 30 Hz RGB array to the chosen projection."""
    match algorithm:
        case "GREEN":
            return extract_green(rgb)
        case "CHROM":
            return extract_chrom(rgb, dsp.FS, dsp.LOW_HZ, dsp.HIGH_HZ)
        case "POS":
            return extract_pos(rgb, dsp.FS)
        case "OMIT":
            return extract_omit(rgb)
        case "LGI":
            return extract_lgi(rgb)
        case _:
            raise ValueError(f"Unknown algorithm: {algorithm}")
