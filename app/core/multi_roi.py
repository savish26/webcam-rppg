"""Combine time-aligned optical signals using only optical evidence, never reference HR."""

from dataclasses import dataclass

import numpy as np

from . import dsp
from .signal_extractors import extract_pulse

ROI_MODES = ("single", "static_3roi", "dynamic_snr_weighted")


def pool_skin_pixels(regions, names):
    """Mean RGB over all retained pixels. Never invent counts for a missing patch."""
    if not all(name in regions for name in names):
        return None
    counts = np.array([regions[name].pixel_count for name in names], dtype=float)
    if not np.isfinite(counts).all() or np.any(counts <= 0):
        return None
    return np.average([regions[name].rgb for name in names], axis=0, weights=counts)


class LowSNR(dsp.NoSignalError):
    """Keep the measured regional SNRs available when the gate withholds a pulse."""

    def __init__(self, strengths):
        super().__init__("No ROI passes the SNR threshold", code="low_snr")
        self.snr_db = strengths


@dataclass(frozen=True)
class Fusion:
    pulse: np.ndarray
    snr_db: dict[str, float]
    weights: dict[str, float]
    fallback: bool = False
    single_score: tuple[np.ndarray, float, float] | None = None

    def score(self):
        """Only a single selected region already has the exact final waveform and spectrum."""
        if self.single_score is not None:
            return self.single_score
        wave = dsp.bandpass(self.pulse)
        bpm, snr = dsp.estimate_bpm_snr(wave)
        return wave, bpm, snr


def fuse_rois(
    traces,
    algorithm="POS",
    roi_mode="dynamic_snr_weighted",
    min_roi_snr_db=0.0,
    *,
    use_quality_gate=True,
):
    """Uniform 30 Hz RGB arrays with one shared support, keyed by region name.

    Static mode averages RGB before extraction. Single mode takes the strongest ROI.
    Dynamic mode normalizes pulse amplitudes before weighting by linear power ratios.
    """
    if roi_mode not in ROI_MODES or not np.isfinite(min_roi_snr_db):
        raise ValueError("Invalid ROI fusion configuration")
    if not traces:
        raise dsp.NoSignalError("No supported regions", code="no_supported_regions")
    sizes = {len(rgb) for rgb in traces.values()}
    if len(sizes) != 1:
        raise ValueError("All region traces must share a time grid")
    if roi_mode == "static_3roi":
        pulse = extract_pulse(algorithm, np.mean(list(traces.values()), axis=0))
        return Fusion(pulse, {}, dict.fromkeys(traces, 1.0 / len(traces)))
    if next(iter(sizes)) < max(28, int(1.6 * dsp.FS)):
        raise dsp.NoSignalError("ROI window too short for spectral comparison", code="short_window")

    strengths, pulses, filtered, bpms = {}, {}, {}, {}
    candidate = None
    failure = None
    for name, rgb in traces.items():
        raw = extract_pulse(algorithm, rgb)
        band = dsp.bandpass(raw)
        try:
            bpm, snr = dsp.estimate_bpm_snr(band)
        except dsp.NoSignalError as exc:
            failure = exc
            continue
        strengths[name] = snr
        if candidate is None or snr > strengths[candidate[0]]:
            candidate = (name, raw, band, bpm)
        if snr >= min_roi_snr_db:
            pulses[name] = raw
            filtered[name] = band
            bpms[name] = bpm
    if not pulses and candidate is not None and not use_quality_gate:
        name, raw, band, bpm = candidate
        score = (band, bpm, strengths[name])
        return Fusion(raw, strengths, {name: 1.0}, fallback=True, single_score=score)
    if not strengths and failure is not None:
        raise failure
    if not pulses:
        raise LowSNR(strengths)
    best = max(pulses, key=strengths.get)
    if roi_mode == "single" or len(pulses) == 1:
        score = (filtered[best], bpms[best], strengths[best])
        return Fusion(pulses[best], strengths, {best: 1.0}, single_score=score)

    # Subtract the maximum dB before exponentiation for numerical stability.
    top = strengths[best]
    power = {
        name: 1.0 if strengths[name] == top else 10 ** ((strengths[name] - top) / 10)
        for name in pulses
    }
    total = sum(power.values())
    weights = {name: p / total for name, p in power.items()}
    fused = np.zeros_like(pulses[best])
    for name, pulse in pulses.items():
        sign = -1 if np.dot(filtered[name], filtered[best]) < 0 else 1
        fused += sign * weights[name] * (pulse - pulse.mean()) / filtered[name].std()
    return Fusion(fused, strengths, weights)
