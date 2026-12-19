"""Two-pass Eulerian magnification of one spatial Laplacian pyramid band."""

import cv2
import numpy as np
from scipy import signal

from app.core.dsp import FS, HIGH_HZ, LOW_HZ


def _interp(times, x, target):
    j = np.searchsorted(times, target).clip(1, len(times) - 1)
    f = np.clip((target - times[j - 1]) / (times[j] - times[j - 1]), 0, 1).astype(np.float32)
    return x[j - 1] + f[:, None] * (x[j] - x[j - 1])


def _temporal(bands, t):
    """Filter on a uniform grid, then project back onto actual acquisition times."""
    sos = signal.butter(4, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=FS, output="sos")
    flat = bands.reshape(len(t), -1)
    for indexes in np.split(np.arange(len(t)), np.flatnonzero(np.diff(t) > 0.5) + 1):
        clock = t[indexes]
        grid = clock[0] + np.arange(int((clock[-1] - clock[0]) * FS + 1e-8) + 1) / FS
        seg = flat[indexes[0] : indexes[-1] + 1]
        if len(grid) < 28 or len(clock) < 2:
            seg[:] = 0
            continue
        for offset in range(0, flat.shape[1], 512):
            block = seg[:, offset : offset + 512]
            uniform = _interp(clock, block, grid)
            band = signal.sosfiltfilt(sos, uniform, axis=0)
            block[:] = _interp(grid, band, clock)


class Magnifier:
    """Keep only low-resolution bands in RAM. Replay the original frames for synthesis."""

    def __init__(self, alpha=10, level=3):
        if not np.isfinite(alpha) or alpha < 0 or type(level) is not int or level < 0:
            raise ValueError("Expected nonnegative alpha and integer pyramid level")
        self.level = level
        self.alpha = alpha
        self.times = []
        self.bands = []
        self.sizes = None

    def observe(self, frame, timestamp):
        if not np.isfinite(timestamp) or (self.times and timestamp <= self.times[-1]):
            raise ValueError("EVM requires increasing frame timestamps")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Expected uint8 BGR frames")
        sizes = []
        small = frame.astype(np.float32)
        for _ in range(self.level):
            sizes.append(small.shape[1::-1])
            small = cv2.pyrDown(small)
        if min(small.shape[:2]) < 2 or self.sizes not in (None, sizes):
            raise ValueError("Invalid frame dimensions or pyramid level")
        self.sizes = sizes
        residual = small - cv2.pyrUp(cv2.pyrDown(small), dstsize=small.shape[1::-1])
        self.bands.append(residual)
        self.times.append(timestamp)
        return np.zeros(3)

    def prepare(self):
        if not self.times:
            raise ValueError("Empty EVM input")
        bands = np.stack(self.bands)
        self.bands.clear()
        _temporal(bands, np.asarray(self.times))
        iterator = iter(bands)

        def render(frame):
            delta = next(iterator)
            for size in reversed(self.sizes):
                delta = cv2.pyrUp(delta, dstsize=size)
            return cv2.addWeighted(frame, 1.0, delta, self.alpha, 0, dtype=cv2.CV_8U)

        return render


def magnify(frames, timestamps, alpha=10, level=3):
    """In-memory convenience interface for small clips."""
    evm = Magnifier(alpha, level)
    for image, t in zip(frames, timestamps, strict=True):
        evm.observe(image, t)
    render = evm.prepare()
    return np.stack([render(image) for image in frames])
