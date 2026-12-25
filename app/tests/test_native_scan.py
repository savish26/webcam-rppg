"""Data-free native-time contract. Neither ORT nor a model file is needed."""

import numpy as np
import pytest

from app.core import onnx_rppg as scan


class FakeSession:
    def __init__(self):
        self.inputs = []

    def run(self, names, inputs):
        assert names == ["diff"]
        self.inputs.append(inputs["frames"].copy())
        count = 1 + (len(self.inputs) - 1) % 2
        return [(np.arange(1, 181, dtype=np.float32) + 1000 * (count - 1))[:, None]]


def engine():
    api = scan.RecordedScan()
    api.session = FakeSession()
    return api


@pytest.mark.parametrize("constant", [False, True])
def test_prepare_preserves_float_crops_and_tensor_bytes(constant):
    crops = np.random.default_rng(90).random((12, 72, 72, 3), dtype=np.float32)
    if constant:
        crops.fill(0.25)
    original = crops.copy()
    expected = ((crops - crops.mean()) / max(float(crops.std()), 1e-7)).transpose(0, 3, 1, 2)
    prepared = scan.prepare(crops)
    np.testing.assert_array_equal(crops, original)
    assert prepared.flags.c_contiguous and not np.shares_memory(prepared, crops)
    assert prepared.tobytes() == expected.tobytes()


def test_native_frame_order_and_single_waveform_resample():
    rgb = np.random.default_rng(572).integers(0, 256, (250, 72, 72, 3), dtype=np.uint8)
    seen = np.ones(250, bool)
    times = np.arange(250) / 30
    jittered = times.copy()
    jittered[1:-1:2] += 0.005
    api = engine()
    a = api.analyze_crops(rgb, seen, times)
    b = api.analyze_crops(rgb, seen, jittered)
    assert a.status == b.status == "ok"
    # One window-wide standardization precedes native chunking.
    x = rgb.astype(np.float32)
    expected = ((x - x.mean()) / x.std()).transpose(0, 3, 1, 2)
    assert len(api.session.inputs) == 4
    for chunk, start in zip(api.session.inputs, (0, 70, 0, 70), strict=True):
        assert chunk.shape == (180, 3, 72, 72)
        assert chunk.tobytes() == expected[start : start + 180].tobytes()
    # Keep predictions 1111 through 1180 from the second chunk.
    i = np.arange(1, 251)
    closed = np.where(
        i <= 180, i * (i + 1) // 2, 180 * 181 // 2 + (i - 180) * (1111 + 930 + i) // 2
    )
    np.testing.assert_array_equal(a.native_waveform, closed)
    np.testing.assert_array_equal(b.native_waveform, closed)
    np.testing.assert_array_equal(a.waveform, closed)
    np.testing.assert_array_equal(b.waveform, np.interp(times, jittered, closed))
    assert not np.array_equal(a.waveform, b.waveform)


@pytest.mark.parametrize(
    ("value", "code"),
    [
        (float("nan"), "nonfinite_timestamp"),
        (float("inf"), "nonfinite_timestamp"),
        (0, "duplicate_timestamp"),
        (-1, "nonmonotonic_timestamp"),
    ],
)
def test_timestamp_codes(value, code):
    t = np.arange(250) / 30
    t[1] = value
    result = engine().analyze(None, t)
    assert result.status == "refused" and result.code == code


@pytest.mark.parametrize("dropout", [False, True])
@pytest.mark.parametrize("excess", [0, 0.001])
def test_capture_and_face_gaps(dropout, excess):
    t = np.arange(300) / 30
    seen = np.ones(300, bool)
    if dropout:
        seen[101:115] = False
        t[115:] += excess
    else:
        t[101:] += 0.5 + excess - 1 / 30
    rgb = np.zeros((300, 72, 72, 3), np.uint8)
    result = engine().analyze_crops(rgb, seen, t)
    if excess:
        assert result.status == "refused"
        assert result.code == (
            "face_dropout_gap_exceeded" if dropout else "capture_frame_gap_exceeded"
        )
        assert engine().analyze_crops(rgb, seen, t, max_frame_gap_sec=1.0).status == "ok"
    else:
        assert result.status == "ok"


def test_native_length_fps_and_clock_boundaries():
    api = engine()
    assert api.analyze(None, []).code == "too_few_frames"
    assert api.analyze(None, [5]).code == "too_few_frames"
    assert api.analyze(None, np.arange(179) / 30).code == "too_few_frames"
    assert api.analyze(None, np.arange(179) / 15).code == "low_fps"
    assert api.analyze(None, np.arange(180) / 24.99).code == "low_fps"
    assert scan.clock(np.arange(180) / 25)[1] == 25
    assert api.analyze(None, np.arange(200)[::-1]).code == "nonmonotonic_timestamp"


def test_primary_reason_and_all_failures_preserve_order():
    from app.core.quality_gate import QualityReport

    accepted = QualityReport(True, 99, [], {})
    assert accepted.primary_reason is None and accepted.all_reasons == []
    failed = QualityReport(
        False,
        1,
        ["BLUR", "EXCESSIVE_ROTATION", "EXCESSIVE_MOTION"],
        {},
        ("head_pose_pitch", "head_pose_roll"),
    )
    assert failed.primary_reason == "blur"
    assert failed.all_reasons == ["blur", "head_pose_pitch", "head_pose_roll", "motion"]
