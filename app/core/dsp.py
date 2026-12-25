"""Time alignment and spectral estimation for the live rPPG pipeline."""

from functools import lru_cache

import numpy as np
from scipy import signal

FS = 30.0
LOW_HZ = 0.70
HIGH_HZ = 3.00
NFFT = 4096
SNR_HALF_WIDTH_HZ = 0.15
WELCH_FRACTION = 0.8


class NoSignalError(ValueError):
    """The window cannot be scored. Callers can distinguish the failure by code."""

    def __init__(self, message, *, code="no_signal"):
        super().__init__(message)
        self.code = code


def resample_uniform(timestamps, rgb, fs=FS):
    """Return (seconds, RGB) on an evenly spaced grid ending at the last capture."""
    t = np.asarray(timestamps, dtype=np.float64)
    samples = np.asarray(rgb, dtype=np.float64)
    if t.ndim != 1 or t.size < 2 or samples.shape != (t.size, 3):
        raise ValueError("Need at least two timestamps with matching (N, 3) RGB samples")
    if not np.isfinite(samples).all() or not np.isfinite(t).all():
        raise ValueError("All input values must be finite")
    if not np.isfinite(fs) or fs <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected a positive rate and strictly increasing timestamps")

    # Relative time avoids accumulating roundoff from adding steps to a large clock value.
    offsets = t - t[-1]
    intervals = int(np.floor(-offsets[0] * fs + 1e-8))
    grid = np.arange(-intervals, 1, dtype=np.float64) / fs
    uniform = np.column_stack([np.interp(grid, offsets, channel) for channel in samples.T])
    return grid + t[-1], uniform


@lru_cache(maxsize=16, typed=True)
def _bandpass_sos(order, fs, low_hz, high_hz):
    """Only the filter design is shared across windows, never samples or filter state."""
    return signal.butter(order, (low_hz, high_hz), btype="bandpass", fs=fs, output="sos")


def filter_band(samples, order, fs, low_hz, high_hz, *, padlen=None):
    # Give each SciPy call a private writable set of second-order sections.
    sos = _bandpass_sos(order, fs, low_hz, high_hz).copy()
    return signal.sosfiltfilt(sos, samples, axis=-1, padlen=padlen)


def bandpass(pulse, fs=FS, low_hz=LOW_HZ, high_hz=HIGH_HZ):
    """Linear detrend followed by a fourth-order zero-phase Butterworth bandpass."""
    x = np.asarray(pulse, dtype=np.float64)
    if x.ndim != 1 or x.size < 28 or not np.isfinite(x).all():
        raise ValueError("Filtering requires at least 28 finite pulse samples")
    return filter_band(signal.detrend(x, type="linear"), 4, fs, low_hz, high_hz)


def estimate_bpm_snr(pulse, fs=FS, low_hz=LOW_HZ, high_hz=HIGH_HZ):
    """Return (BPM, dB) from the unsmoothed in-band Welch peak of a filtered trace."""
    x = np.asarray(pulse, dtype=np.float64)
    if x.ndim != 1 or x.size < 5 or not np.isfinite(x).all():
        raise ValueError("Expected at least five finite pulse samples")
    if np.ptp(x) <= 1e-12:
        raise NoSignalError("Flat pulse trace", code="flat_signal")
    # Two 80%-length Hann segments span the whole live trace. A longer segment
    # narrows the main lobe when motion is close to the pulse frequency.
    length = min(NFFT, int(np.ceil(WELCH_FRACTION * x.size)))
    overlap = 2 * length - x.size if length < NFFT else 3 * length // 4
    freq, power = signal.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=length,
        noverlap=overlap,
        nfft=NFFT,
        detrend=False,
        scaling="density",
    )
    in_band = (freq >= low_hz) & (freq <= high_hz)
    if not in_band.any() or not np.any(power[in_band] > 0):
        raise NoSignalError("No in-band spectral power", code="no_band_power")
    peak = freq[in_band][power[in_band].argmax()]
    near = np.abs(freq - peak) <= SNR_HALF_WIDTH_HZ
    target = power[in_band & near].sum()
    noise = power[in_band & ~near].sum()
    snr_db = 10 * np.log10(target / noise) if noise > 0 else np.inf
    return float(60 * peak), float(snr_db)


class BPMKalmanFilter:
    """Scalar random walk for the live display only. No benchmark metric uses this state."""

    def __init__(self, process_variance=4.0):
        self.process_variance = process_variance
        self.reset()

    def reset(self):
        self.value = None
        self.variance = 0.0
        self.measurement_variance = None
        self._time = None

    def update(self, bpm, snr_db, sqi, timestamp, *, is_valid=True):
        if not is_valid or bpm is None:
            return self.value
        if not np.isfinite([bpm, timestamp, sqi]).all() or np.isnan(snr_db):
            raise ValueError("Invalid Kalman measurement")
        if self._time is not None and timestamp <= self._time:
            raise ValueError("Kalman timestamps must increase")
        quality = np.clip(sqi / 100, 0.05, 1.0)
        noise = 9.0 * 10 ** (-np.clip(snr_db, -15, 20) / 10) / quality**2
        self.measurement_variance = float(max(0.25, noise))
        if self.value is None:
            self.value = float(bpm)
            self.variance = self.measurement_variance
        else:
            prediction_var = self.variance + self.process_variance * (timestamp - self._time)
            gain = prediction_var / (prediction_var + self.measurement_variance)
            self.value += gain * (bpm - self.value)
            self.variance = (1 - gain) * prediction_var
        self._time = timestamp
        return self.value
