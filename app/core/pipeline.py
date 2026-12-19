"""A rolling, time-bounded RGB stream. No images are retained."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from . import dsp
from .multi_roi import ROI_MODES, LowSNR, fuse_rois
from .signal_extractors import ALGORITHMS as ALGORITHMS
from .signal_extractors import extract_pulse as extract_pulse

MAX_GAP_SEC = 0.5


@dataclass(frozen=True)
class Estimate:
    timestamp: float
    algorithm: str
    bpm: float
    snr_db: float
    waveform: np.ndarray
    display_bpm: float
    roi_snr_db: dict
    weights: dict


class PulsePipeline:
    """A common acquisition clock with independently supported ROI streams."""

    def __init__(
        self,
        algorithm="POS",
        window_sec=10.0,
        min_sec=5.0,
        update_sec=0.5,
        *,
        roi_mode="static_3roi",
        min_roi_snr_db=0.0,
        stabilize=True,
        use_quality_gate=True,
    ):
        if algorithm not in ALGORITHMS or roi_mode not in ROI_MODES:
            raise ValueError("Unknown algorithm or ROI mode")
        if not np.isfinite([min_sec, window_sec, update_sec, min_roi_snr_db]).all() or not (
            1.6 <= min_sec <= window_sec and update_sec > 0
        ):
            raise ValueError("Require 1.6 <= min_sec <= window_sec and a positive update_sec")
        self.algorithm = algorithm
        self.roi_mode = roi_mode
        self.min_roi_snr_db = min_roi_snr_db
        self.stabilize = stabilize
        self.use_quality_gate = use_quality_gate
        self.vision_settings = {}
        self.window_sec = window_sec
        self.min_sec = min_sec
        self.update_sec = update_sec
        self._samples = deque()
        self._kalman = dsp.BPMKalmanFilter()
        self.reset()

    @property
    def duration(self):
        if not self._samples:
            return 0.0
        return min(self.window_sec, self._samples[-1][0] - self._samples[0][0])

    def reset(self):
        self._samples.clear()
        self._last_capture = None
        self.latest: Estimate | None = None
        self.roi_snr_db = {}
        self.snr_timestamp = None
        self._next_update = -np.inf
        self._kalman.reset()
        self.report = None
        self.window_reasons = ()
        self._events = deque()

    def cycle_algorithm(self):
        self.algorithm = ALGORITHMS[(ALGORITHMS.index(self.algorithm) + 1) % len(ALGORITHMS)]
        self.latest = None
        self.roi_snr_db = {}
        self.snr_timestamp = None
        self._kalman.reset()
        self._next_update = -np.inf
        return self.algorithm

    def update(self, timestamp: float, rgb) -> Estimate | None:
        """Phase 1 entry point for a pre-averaged RGB sample."""
        if rgb is None:
            self.reset()
            return None
        return self.update_regions(timestamp, {"rgb": rgb})

    def update_regions(self, timestamp, samples, report=None, *, check_due=True):
        """Reject invalid frames. Bound short holds by actual elapsed capture time."""
        if not np.isfinite(timestamp):
            raise ValueError("Expected a finite capture timestamp")
        last_capture = self._last_capture
        gap_reset = False
        if self._samples:
            gap = timestamp - self._samples[-1][0]
            if gap <= 0:
                raise ValueError("Capture timestamps must increase")
            if gap > MAX_GAP_SEC:
                self.reset()
                gap_reset = True
        if report is not None and "NO_FACE" in report.warnings:
            self.reset()
        self._last_capture = timestamp
        self.report = report
        while self._events and self._events[0][0] < timestamp - self.window_sec:
            self._events.popleft()
        self.window_reasons = ()
        if gap_reset:
            # A run of rejected frames can interrupt the signal while capture continues.
            reason = (
                "clock_gap"
                if last_capture is not None and timestamp - last_capture > MAX_GAP_SEC
                else "rejected_frame_gap"
            )
            self._events.append((timestamp, (reason,)))
            self.window_reasons = ("temporal_frame_support", reason)
        if not samples or (report is not None and not report.is_valid):
            codes = getattr(report, "reason_codes", ()) or ("low_skin_pixels",)
            self._events.append((timestamp, codes))
            self.window_reasons = self._rejection("temporal_frame_support")
            return None
        sqi = report.sqi_score_0_to_100 if report is not None else 100.0
        values = {name: np.array(rgb, dtype=float, copy=True) for name, rgb in samples.items()}
        if any(arr.shape != (3,) or not np.isfinite(arr).all() for arr in values.values()):
            raise ValueError("Expected finite RGB triplets")
        if self.roi_mode == "static_3roi" and "rgb" not in values:
            values = {"mean": np.mean(list(values.values()), axis=0)}
        self._samples.append((timestamp, values, sqi))
        cutoff = timestamp - self.window_sec
        while len(self._samples) > 1 and self._samples[1][0] <= cutoff:
            self._samples.popleft()
        # A paired track can defer analysis to the primary track's next check.
        # Sampling, support and the minimum interval still apply independently.
        if (
            not check_due
            or self.duration + 1e-9 < self.min_sec
            or timestamp + 1e-9 < self._next_update
        ):
            return None
        self._next_update = timestamp + self.update_sec
        self.latest = None
        self.roi_snr_db = {}
        self.snr_timestamp = timestamp
        traces = self._uniform_traces()
        try:
            fusion = fuse_rois(
                traces,
                self.algorithm,
                self.roi_mode,
                self.min_roi_snr_db,
                use_quality_gate=self.use_quality_gate,
            )
            self.roi_snr_db = fusion.snr_db
            waveform = dsp.bandpass(fusion.pulse)
            bpm, snr = dsp.estimate_bpm_snr(waveform)
        except dsp.NoSignalError as exc:
            if isinstance(exc, LowSNR):
                self.roi_snr_db = exc.snr_db
            cause = "temporal_frame_support" if not traces else exc.code
            self.window_reasons = self._rejection(cause)
            return None
        quality = np.mean([s[2] for s in self._samples])
        display = (
            self._kalman.update(bpm, snr, min(sqi, quality), timestamp) if self.stabilize else bpm
        )
        self.latest = Estimate(
            timestamp, self.algorithm, bpm, snr, waveform, display, fusion.snr_db, fusion.weights
        )
        return self.latest

    def _rejection(self, code):
        return tuple(dict.fromkeys([code, *(c for _, events in self._events for c in events)]))

    def _uniform_traces(self):
        # Only score ROIs covering this window. Never pad a newly reacquired ROI.
        length = int(self.duration * dsp.FS + 1e-8) + 1
        traces = {}
        for name in self._samples[-1][1]:
            pairs = [(t, row[name]) for t, row, _ in self._samples if name in row]
            if len(pairs) < 2:
                continue
            times = np.array([t for t, _ in pairs])
            if (len(times) - 1) <= 2 * dsp.HIGH_HZ * (times[-1] - times[0]) or np.max(
                np.diff(times)
            ) > MAX_GAP_SEC:
                continue
            _, data = dsp.resample_uniform(times, [v for _, v in pairs])
            if len(data) >= length:
                traces[name] = data[-length:]
        return traces
