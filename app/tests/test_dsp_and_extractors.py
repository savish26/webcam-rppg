"""Synthetic regression fixtures only. These are not dataset benchmarks."""

import numpy as np
import pytest
from scipy import signal

from app.core import dsp
from app.core.pipeline import ALGORITHMS, PulsePipeline, extract_pulse
from app.core.signal_extractors import (
    extract_chrom,
    extract_green,
    extract_lgi,
    extract_omit,
    extract_pos,
)


def synthetic_rgb(bpm, seed, duration=10.0):
    """A pulse plus achromatic glare, shading, slow drift and independent sensor noise."""
    rng = np.random.default_rng(seed)
    intervals = 1.0 / rng.uniform(22.0, 30.0, size=int(duration * 31))
    t = np.r_[0.0, intervals.cumsum()]
    t = t[t <= duration]
    phase, glare_phase, shading_phase = rng.uniform(0, 2 * np.pi, 3)
    angle = 2 * np.pi * t * bpm / 60 + phase
    pulse = np.sin(angle) + 0.12 * np.sin(2 * angle)
    glare = 3.0 * np.sin(2 * np.pi * 1.52 * t + glare_phase)
    shading = 1 + 0.016 * np.sin(2 * np.pi * 0.94 * t + shading_phase)
    rgb = shading[:, None] * np.array([163.0, 117.0, 91.0])
    rgb += pulse[:, None] * np.array([0.38, 1.35, 0.23])
    rgb += (glare + 0.21 * t)[:, None] + rng.normal(0, 0.12, size=rgb.shape)
    return t + 12345.0, rgb


@pytest.mark.parametrize("bpm", [72, 110])
@pytest.mark.parametrize("algorithm", ["CHROM", "POS", "OMIT", "LGI"])
@pytest.mark.parametrize("seed", [8, 37, 99, 2026])
def test_motion_and_jitter(bpm, algorithm, seed):
    t, rgb = synthetic_rgb(bpm, seed)
    fps = 1 / np.diff(t)
    assert fps.min() >= 22 and fps.max() <= 30 and np.ptp(fps) > 7
    grid, uniform = dsp.resample_uniform(t, rgb)
    np.testing.assert_allclose(np.diff(grid), 1 / 30, atol=1e-10)
    pulse = extract_pulse(algorithm, uniform)
    assert pulse.shape == grid.shape
    recovered, snr = dsp.estimate_bpm_snr(dsp.bandpass(pulse))
    assert np.isfinite(snr)
    assert recovered == pytest.approx(bpm, abs=1.0)


def test_green_and_colour_order():
    rgb = np.arange(120).reshape(40, 3)
    green = extract_green(rgb)
    np.testing.assert_array_equal(green, rgb[:, 1])
    assert not np.shares_memory(green, rgb)


def test_projections_match_explicit_projectors():
    _, rgb = synthetic_rgb(72, 87)
    qr_axis = rgb[0] / np.linalg.norm(rgb[0])
    _, vectors = np.linalg.eigh(rgb.T @ rgb)
    for axis, project in [(qr_axis, extract_omit), (vectors[:, -1], extract_lgi)]:
        expected = (np.eye(3) - np.outer(axis, axis)) @ rgb.T
        np.testing.assert_allclose(project(rgb), expected[1], atol=1e-11)


@pytest.mark.parametrize("method", ALGORITHMS)
def test_constant_rgb_does_not_produce_a_rate(method):
    rgb = np.tile([155.0, 109.0, 93.0], (301, 1))
    pulse = extract_pulse(method, rgb)
    assert pulse.shape == (301,) and np.isfinite(pulse).all()
    with pytest.raises(dsp.NoSignalError):
        dsp.estimate_bpm_snr(dsp.bandpass(pulse))


def test_no_singular_normalization():
    dark = np.zeros((100, 3))
    for method in ALGORITHMS:
        np.testing.assert_array_equal(extract_pulse(method, dark), np.zeros(100))


def test_resampling_interpolates_each_channel_without_extrapolating():
    t = np.array([10.0, 10.031, 10.08, 10.106])
    grid, rgb = dsp.resample_uniform(t, np.column_stack([t, 2 * t, -t]))
    np.testing.assert_allclose(grid, t[-1] - np.arange(3, -1, -1) / 30)
    np.testing.assert_allclose(rgb, np.column_stack([grid, 2 * grid, -grid]))


@pytest.mark.parametrize("times", [[1], [0, 0], [2, 1], [0, np.nan]])
def test_reject_bad_timestamps(times):
    with pytest.raises(ValueError):
        dsp.resample_uniform(times, np.ones((len(times), 3)))


def test_short_or_malformed_windows():
    with pytest.raises(ValueError):
        extract_pos(np.ones((47, 3)), 30)
    with pytest.raises(ValueError):
        extract_chrom(np.ones((47, 3)), 30, 0.7, 3.0)
    with pytest.raises(ValueError):
        extract_green(np.ones((3, 48)))
    with pytest.raises(ValueError):
        dsp.bandpass(np.ones(27))


def test_bandpass_suppresses_drift_and_out_of_band_motion():
    t = np.arange(600) / 30
    target = np.sin(2 * np.pi * 1.45 * t)
    x = target + t + 3 * np.sin(2 * np.pi * 0.2 * t) + 2 * np.sin(2 * np.pi * 5 * t)
    filtered = dsp.bandpass(x)
    np.testing.assert_allclose(filtered[90:-90], target[90:-90], atol=0.025)


def test_filter_design_cache_separates_settings_and_reuses_only_coefficients():
    dsp._bandpass_sos.cache_clear()
    settings = [
        (4, 30, 0.7, 3.0),
        (3, 30, 0.7, 3.0),
        (4, 25, 0.7, 3.0),
        (4, 30, 0.9, 3.0),
        (4, 30, 0.7, 2.5),
    ]
    rng = np.random.default_rng(123)
    for order, fs, low, high in settings:
        sos = signal.butter(order, (low, high), btype="bandpass", fs=fs, output="sos")
        for padlen in (None, 21):
            x = rng.normal(size=(2, 300))
            expected = signal.sosfiltfilt(sos, x, padlen=padlen)
            actual = dsp.filter_band(x, order, fs, low, high, padlen=padlen)
            np.testing.assert_array_equal(actual, expected)
    info = dsp._bandpass_sos.cache_info()
    assert info.hits == info.misses == len(settings)
    assert info.maxsize == 16


def test_welch_peak_band_and_noise_definition(monkeypatch):
    def fixture_welch(x, **kwargs):
        assert kwargs["nfft"] == 4096
        return np.array([0.5, 0.7, 1.06, 1.2, 1.34, 1.36, 3, 3.1]), np.array(
            [100, 1, 2, 7, 3, 2, 1, 100]
        )

    monkeypatch.setattr(signal, "welch", fixture_welch)
    bpm, snr = dsp.estimate_bpm_snr(np.arange(300))
    assert bpm == pytest.approx(1.2 * 60)
    assert snr == pytest.approx(10 * np.log10((2 + 7 + 3) / (1 + 2 + 1)))


def test_live_buffer_schedule_rollover_and_reset():
    t, rgb = synthetic_rgb(110, 23, duration=14)
    pipeline = PulsePipeline()
    results = [
        r
        for time, sample in zip(t, rgb, strict=True)
        if (r := pipeline.update(time, sample)) is not None
    ]
    assert 5 <= results[0].timestamp - t[0] < 5.05
    gaps = np.diff([result.timestamp for result in results])
    assert gaps.size >= 16 and np.all((0.5 <= gaps) & (gaps < 0.55))
    assert results[-1].bpm == pytest.approx(110, abs=1)
    assert results[-1].waveform.size == 301
    assert pipeline.duration == 10
    for expected in ["OMIT", "LGI", "GREEN", "CHROM", "POS"]:
        assert pipeline.cycle_algorithm() == expected
        assert pipeline.latest is None and pipeline.duration == 10
    pipeline.reset()
    assert pipeline.duration == 0 and pipeline.latest is None


def test_tracking_loss_and_long_capture_gaps_clear_the_window():
    pipeline = PulsePipeline(window_sec=5, min_sec=5)
    t, rgb = synthetic_rgb(72, 2, duration=6)
    for time, sample in zip(t, rgb, strict=True):
        pipeline.update(time, sample)
    assert pipeline.latest is not None
    pipeline.update(t[-1] + 0.1, None)
    assert pipeline.duration == 0 and pipeline.latest is None
    pipeline.update(t[-1] + 0.2, rgb[0])
    pipeline.update(t[-1] + 0.3, rgb[1])
    assert pipeline.duration > 0
    pipeline.update(t[-1] + 1.1, rgb[2])
    assert pipeline.duration == 0
    with pytest.raises(ValueError):
        pipeline.update(t[-1] + 1.1, rgb[2])
