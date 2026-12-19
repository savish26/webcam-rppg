"""No camera, external downloads, training packages or licensed weights required."""

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.core import onnx_rppg as scan

FIXTURE = Path(__file__).parent / "fixtures/random.onnx"


def test_opt_in_and_missing_artifacts(monkeypatch, tmp_path):
    assert scan.RecordedScan().analyze(None, None).status == "disabled"
    missing = scan.RecordedScan(enabled=True, model_path=tmp_path / "absent.onnx")
    result = missing.analyze(None, None)
    assert result.status == "unavailable" and "Missing local" in result.reason
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    no_runtime = scan.RecordedScan(enabled=True, model_path=FIXTURE)
    result = no_runtime.analyze(None, None)
    assert result.status == "unavailable" and "optional onnx" in result.reason


@pytest.fixture
def engine():
    pytest.importorskip("onnxruntime")
    instance = scan.RecordedScan(enabled=True, model_path=FIXTURE)
    assert instance.session is not None
    return instance


@pytest.mark.parametrize(
    ("t", "why"),
    [
        (np.arange(179) / 25, "180 recorded"),
        (np.arange(300) / 24.999, "25.0 fps"),
        (np.arange(180) / 600, "span"),
        (np.zeros(200), "strictly"),
        (np.r_[np.arange(200), np.nan], "finite"),
        (np.r_[np.arange(200), 11.0], "strictly"),
    ],
)
def test_guard_precedes_decode(engine, t, why):
    result = engine.analyze(None, t)
    assert result.status == "refused" and why in result.reason


def test_exact_rate_boundary_and_no_forged_duration():
    t = np.arange(180) / 25
    _, fps, grid = scan.clock(t)
    assert fps == 25 and len(grid) == 216
    with pytest.raises(ValueError, match="duration"):
        scan.clock(t, 20)


def test_fill_short_face_losses():
    t = np.array([0.0, 0.02, 0.08])
    frames = np.array([0, 100, 120], dtype=np.uint8)[:, None, None, None]
    output = scan.native_faces(frames, [True, False, True], t)
    np.testing.assert_array_equal(output.ravel(), [0, 0, 120])
    with pytest.raises(ValueError, match="No tracked"):
        scan.native_faces(frames, [False] * 3, t)


def test_unscaled_join_once_per_fixed_chunk():
    offsets = []

    class Echo:
        def run(self, _, inputs):
            x = inputs["frames"]
            offsets.append(int(x[0]))
            return [x[:, None]]

    x = np.arange(600)
    np.testing.assert_array_equal(scan.predict_raw(Echo(), x), x)
    assert offsets == [0, 180, 360, 420]


def test_real_runtime_recorded_clip(engine, monkeypatch):
    points = [SimpleNamespace(x=a, y=a) for a in (0.1, 0.85)]
    tracker = SimpleNamespace(observe=lambda frame, t: (None, points))
    monkeypatch.setattr(engine, "_tracker", lambda: nullcontext(tracker))
    t = np.arange(600) / 30
    values = (120 + 30 * np.sin(2 * np.pi * 1.2 * t)).astype(np.uint8)
    frames = (np.full((24, 24, 3), v, np.uint8) for v in values)
    result = engine.analyze(frames, t, seconds=20)
    assert result.status == "ok" and result.model_seconds > 0
    assert abs(result.bpm - 72) < 1
    assert engine.analyze([], t).status == "refused"
    tracker.observe = lambda frame, t: (None, None)
    assert engine.analyze([None] * 600, t).status == "refused"
