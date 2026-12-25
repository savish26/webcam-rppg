"""Deterministic camera-free tests of optical support, quality and fusion."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from app.core import dsp, face_roi
from app.core.multi_roi import fuse_rois
from app.core.pipeline import PulsePipeline
from app.core.quality_gate import QualityGate, QualityReport, pose_angles
from app.core.skin_mask import SkinConfig, skin_mask


def textured():
    noise = np.random.default_rng(38).integers(-14, 15, (120, 160, 1))
    return (noise + [88, 129, 177]).astype(np.uint8)


@pytest.mark.parametrize("adaptive", [False, True])
def test_polygon_skin_bar_occlusions_and_glare(adaptive):
    frame = textured()
    roi = np.int32([[8, 12], [145, 12], [145, 100], [8, 100]])
    frame[:, 28:45] = (10, 10, 10)
    frame[:, 64:82] = (223, 48, 20)
    frame[:, 110:128] = 253
    mask = skin_mask(frame, roi, config=SkinConfig(adaptive=adaptive))
    assert mask[50, 20] and mask[50, 94]
    assert not mask[:, 28:45].any() and not mask[:, 64:82].any()
    assert not mask[:, 110:128].any()
    assert not mask[:12].any() and not mask[:, 146:].any()


def test_adaptive_chroma_preserves_low_luminance_warm_pixels_only():
    frame = np.full((60, 90, 3), [37, 44, 51], np.uint8)
    frame[:, :15] = 44
    frame[:, -15:] = (144, 34, 12)
    assert not skin_mask(frame, config=SkinConfig(adaptive=False)).any()
    selected = skin_mask(frame)
    assert selected[:, 15:75].all()
    assert not selected[:, :15].any() and not selected[:, -15:].any()
    assert not skin_mask(frame, config=SkinConfig(cr=(155, 173))).any()


def landmarks():
    points = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    for indices, (cx, cy) in zip(
        face_roi.ROI_INDICES.values(), [(0.5, 0.24), (0.77, 0.62), (0.23, 0.62)], strict=True
    ):
        for j, i in enumerate(indices):
            points[i] = SimpleNamespace(
                x=cx + (-0.09 if j % 2 else 0.09), y=cy + (-0.1 if j % 4 < 2 else 0.1)
            )
    return points


@pytest.mark.parametrize("feature", range(7))
def test_each_eye_brow_nostril_and_lip_contour_excluded(feature):
    points = landmarks()
    # Overlap one contour with a cheek so a failure to mask it is observable.
    for i, j in enumerate(face_roi.FEATURES[feature]):
        points[j] = SimpleNamespace(
            x=0.23 + (-0.04 if i % 2 else 0.04), y=0.62 + (-0.05 if i % 4 < 2 else 0.05)
        )
    frame = textured()
    raw = face_roi.measure_regions(frame, points)["right_cheek"]
    masked = face_roi.measure_regions(frame, points, use_skin_mask=True)["right_cheek"]
    assert 40 < masked.pixel_count < raw.pixel_count - 70


def test_pixel_minimum_drops_only_the_occluded_region():
    frame = textured()
    frame[56:94, :60] = (200, 32, 0)
    counts = {}
    regions = face_roi.measure_regions(frame, landmarks(), use_skin_mask=True, coverage=counts)
    assert counts["right_cheek"] == 0
    assert set(regions) == {"forehead", "left_cheek"}
    assert not face_roi.measure_regions(
        frame, landmarks(), use_skin_mask=True, config=SkinConfig(min_pixels=2000)
    )


@pytest.mark.parametrize("level,expected", [(124, "BLUR"), (12, "LOW_LIGHT"), (250, "OVEREXPOSED")])
def test_quality_warnings_from_pixels(level, expected):
    report = QualityGate().evaluate(np.full((80, 100, 3), level, np.uint8))
    assert not report.is_valid and expected in report.warnings
    assert 0 <= report.sqi_score_0_to_100 <= 100
    assert report.metrics["mean_y"] == pytest.approx(level)


def test_lighting_only_uses_roi_and_counts_before_masking():
    image = textured()
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[:, :40] = 255
    image[:, 40:] = 255
    gate = QualityGate()
    assert gate.evaluate(image, roi_mask=mask).is_valid
    image[:, :8] = 246
    report = gate.evaluate(image, roi_mask=mask)
    assert "OVEREXPOSED" in report.warnings
    assert report.metrics["clipped_fraction"] == pytest.approx(0.2)
    assert "OCCLUDED_SKIN" in gate.evaluate(textured(), skin_fraction=0.02).warnings


@pytest.mark.parametrize("angles", [(5, -27, 8), (-23, 8, 4), (3, 7, 26)])
def test_pose_decomposition_and_extreme_rotation(angles):
    transform = np.eye(4)
    transform[:3, :3] = 1.7 * Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
    transform[:3, 3] = [2, 4, -38]
    yaw, pitch, roll = pose_angles(transform)
    np.testing.assert_allclose([pitch, yaw, roll], angles, atol=1e-5)
    report = QualityGate().evaluate(textured(), transform=transform)
    assert not report.is_valid and "EXCESSIVE_ROTATION" in report.warnings


def test_velocity_uses_elapsed_seconds_and_reset():
    pts = np.array([[10, 10], [110, 20], [60, 45]])
    gate = QualityGate()
    assert gate.evaluate(textured(), landmarks_px=pts, timestamp=1.0).is_valid
    slow = gate.evaluate(textured(), landmarks_px=pts + 10, timestamp=1.5)
    fast = gate.evaluate(textured(), landmarks_px=pts + 20, timestamp=1.54)
    assert slow.is_valid and "EXCESSIVE_MOTION" in fast.warnings
    assert fast.metrics["velocity_widths_s"] == pytest.approx(np.sqrt(200) / 4)
    gate.reset()
    assert gate.evaluate(textured(), landmarks_px=pts, timestamp=2).is_valid
    with pytest.raises(ValueError, match="increase"):
        gate.evaluate(textured(), landmarks_px=pts, timestamp=2)


def test_face_tracker_uses_matrix_and_rejects_bad_pose(monkeypatch):
    result = SimpleNamespace(
        face_landmarks=[landmarks()], facial_transformation_matrixes=[np.eye(4)]
    )
    backend = Mock()
    backend.detect_for_video.return_value = result
    factory = Mock(return_value=backend)
    monkeypatch.setattr(face_roi, "ensure_model", lambda: "unused.task")
    monkeypatch.setattr(face_roi.mp.tasks.vision.FaceLandmarker, "create_from_options", factory)
    with face_roi.FaceROI() as tracker:
        assert len(tracker.process(textured(), 1)) == 3 and tracker.report.is_valid
        assert factory.call_args.args[0].output_facial_transformation_matrixes
        result.facial_transformation_matrixes = []
        assert not tracker.process(textured(), 1.04)
        assert "POSE_UNAVAILABLE" in tracker.report.warnings
        result.face_landmarks = []
        assert not tracker.process(textured(), 1.08)
        assert "NO_FACE" in tracker.report.warnings


def contaminated(bpm, seed=90):
    rng = np.random.default_rng(seed)
    t = np.arange(300) / dsp.FS
    rgb = [155, 112, 93] + np.sin(2 * np.pi * t[:, None] * bpm / 60) * [0.28, 1.7, 0.15]
    return dict(
        forehead=rgb + rng.normal(0, 0.06, rgb.shape),
        left_cheek=rgb + rng.normal(0, 24, rgb.shape),
        right_cheek=rgb + rng.normal(0, 24, rgb.shape),
    )


@pytest.mark.parametrize("algorithm", ["POS", "OMIT", "CHROM"])
@pytest.mark.parametrize("bpm", [72, 110])
@pytest.mark.parametrize("seed", [42, 90, 2026])
def test_dynamic_fusion_recovers_rate_with_two_corrupted_regions(algorithm, bpm, seed):
    traces = contaminated(bpm, seed)
    fused = fuse_rois(traces, algorithm, "dynamic_snr_weighted", min_roi_snr_db=0)
    recovered, _ = dsp.estimate_bpm_snr(dsp.bandpass(fused.pulse))
    assert recovered == pytest.approx(bpm, abs=1.0)
    assert set(fused.snr_db) == set(traces)
    assert fused.weights["forehead"] > 0.5
    assert sum(fused.weights.values()) == pytest.approx(1)
    assert all(fused.snr_db[k] >= 0 for k in fused.weights)


def test_ablation_modes_rejection_and_linear_power_weights():
    data = contaminated(72)
    best = fuse_rois(data, "POS", "single")
    assert best.weights == {"forehead": 1.0}
    fused = fuse_rois(data, "POS", min_roi_snr_db=-100)
    ratios = 10 ** (np.array(list(fused.snr_db.values())) / 10)
    np.testing.assert_allclose(list(fused.weights.values()), ratios / ratios.sum())
    static = fuse_rois(data, "GREEN", "static_3roi")
    np.testing.assert_allclose(static.pulse, np.mean(list(data.values()), axis=0)[:, 1])
    with pytest.raises(dsp.NoSignalError):
        fuse_rois(data, min_roi_snr_db=1000)


@pytest.mark.parametrize(
    ("mode", "regions", "threshold", "gate", "expected_calls"),
    [
        ("dynamic_snr_weighted", 1, 0, True, 1),  # Desktop pooled track
        ("dynamic_snr_weighted", 3, -100, True, 4),  # Score the new fused signal
        ("dynamic_snr_weighted", 3, 1000, False, 3),  # Below-threshold fallback
        ("single", 3, -100, True, 3),
        ("static_3roi", 3, 0, True, 1),
    ],
)
def test_live_scores_each_distinct_signal_once(
    monkeypatch, mode, regions, threshold, gate, expected_calls
):
    bandpass = Mock(wraps=dsp.bandpass)
    estimate = Mock(wraps=dsp.estimate_bpm_snr)
    monkeypatch.setattr(dsp, "bandpass", bandpass)
    monkeypatch.setattr(dsp, "estimate_bpm_snr", estimate)
    pipeline = PulsePipeline(roi_mode=mode, min_roi_snr_db=threshold, use_quality_gate=gate)
    streams = dict(list(contaminated(72).items())[:regions])
    for i in range(151):
        pipeline.update_regions(i / 30, {k: v[i] for k, v in streams.items()})
    assert bandpass.call_count == estimate.call_count == expected_calls
    result = pipeline.latest
    fusion = fuse_rois(
        pipeline._uniform_traces(), "POS", mode, threshold, use_quality_gate=gate
    )
    wave = dsp.bandpass(fusion.pulse)
    np.testing.assert_array_equal(result.waveform, wave)
    assert (result.bpm, result.snr_db) == dsp.estimate_bpm_snr(wave)


def test_live_trace_rejection_holds_briefly_and_discards_stale_state():
    p = PulsePipeline(roi_mode="dynamic_snr_weighted")
    data = contaminated(72)
    for i in range(300):
        inputs = {key: rgb[i] for key, rgb in data.items() if i < 90 or key != "left_cheek"}
        p.update_regions(i / 30, inputs)
    latest = p.latest
    assert latest.bpm == pytest.approx(72, abs=1)
    assert "left_cheek" not in latest.roi_snr_db
    bad = QualityReport(False, 0, ["EXCESSIVE_MOTION"], {})
    assert p.update_regions(10.05, {"forehead": [0, 0, 0]}, bad) is None
    assert p.latest is latest
    p.update_regions(10.8, {}, bad)
    assert p.latest is None and p.duration == 0


def test_kalman_gain_depends_on_snr_and_sqi_and_holds_on_rejection():
    def response(snr, sqi):
        kalman = dsp.BPMKalmanFilter()
        assert kalman.update(75, 8, 95, 1) == 75
        assert kalman.update(125, 14, 0, 1.2, is_valid=False) == 75
        update = kalman.update(95, snr, sqi, 1.5)
        kalman.reset()
        assert kalman.value is None
        return update

    assert 75 < response(-8, 100) < response(10, 100) < 95
    assert response(10, 15) < response(10, 100)


@pytest.mark.parametrize("use_gate", [True, False])
def test_live_snr_fallback_obeys_gate(use_gate):
    pipeline = PulsePipeline(
        roi_mode="dynamic_snr_weighted", min_roi_snr_db=1000, use_quality_gate=use_gate
    )
    streams = contaminated(72)
    for i in range(300):
        pipeline.update_regions(i / 30, {k: v[i] for k, v in streams.items()})
    if use_gate:
        assert pipeline.latest is None
    else:
        assert pipeline.latest.bpm == pytest.approx(72, abs=1)
        assert pipeline.latest.weights == {"forehead": 1.0}


@pytest.mark.parametrize(
    "xyz,valid", [((27, 0, 0), True), ((29, 0, 0), False), ((0, 21, 0), False), ((0, 0, 21), False)]
)
def test_optional_pitch_limit_is_independent_of_yaw_and_roll(xyz, valid):
    from app.core.quality_gate import QualityConfig

    rotation = Rotation.from_euler("xyz", xyz, degrees=True).as_matrix()
    report = QualityGate(QualityConfig(max_pitch_deg=28)).evaluate(textured(), transform=rotation)
    assert report.is_valid is valid
