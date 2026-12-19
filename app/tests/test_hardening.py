"""App-only integrity, frame lifetime, gate diagnostics and dependency boundaries."""

import json
import sys
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from app.core import onnx_rppg as scan
from app.core.pipeline import PulsePipeline
from app.core.quality_gate import QualityConfig, QualityReport, frame_checks

FIXTURE = Path(__file__).parent / "fixtures/random.onnx"


def test_random_fixture_real_cpu_inference():
    pytest.importorskip("onnxruntime")
    session = scan.load_session(FIXTURE)
    assert FIXTURE.stat().st_size < 1024
    assert session.get_providers() == [scan.CPU]
    assert session.get_session_options().intra_op_num_threads == 4
    assert session.get_session_options().inter_op_num_threads == 1
    rng = np.random.default_rng(8431)
    weights = rng.normal(size=3).astype("float32")
    pixels = rng.normal(size=(180, 3)).astype("float32")
    x = np.broadcast_to(pixels[:, :, None, None], (180, 3, 72, 72)).copy()
    np.testing.assert_allclose(scan.predict_raw(session, x), pixels @ weights, atol=1e-4, rtol=0)


def test_onnxruntime_optional_extra_only():
    root = FIXTURE.parents[3]
    if sys.version_info >= (3, 11):
        import tomllib

        cfg = tomllib.loads((root / "pyproject.toml").read_text())["project"]
        assert not any(k.startswith("onnx") for k in cfg["dependencies"])
        assert cfg["optional-dependencies"]["onnx"] == ["onnxruntime==1.23.2"]
        lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
        assert {p["name"] for p in lock["package"]} & {"torch", "onnx", "onnxruntime"} == {
            "onnxruntime"
        }
    else:
        assert (
            '[project.optional-dependencies]\nonnx = ["onnxruntime=='
            in (root / "pyproject.toml").read_text()
        )


def test_short_and_low_fps_refusals():
    pytest.importorskip("onnxruntime")
    engine = scan.RecordedScan(enabled=True, model_path=FIXTURE)
    for count, fps, text in [(179, 30, "180 recorded"), (250, 24.99, "25.0 fps")]:
        result = engine.analyze(None, np.arange(count) / fps)
        assert result.status == "refused" and text in result.reason


@pytest.mark.parametrize(
    "failure", ["missing", "bytes", "sha256", "filename", "contract", "tampered"]
)
def test_manifest_rejected_before_session(failure, tmp_path, monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    factory = Mock(side_effect=AssertionError)
    monkeypatch.setattr(ort, "InferenceSession", factory)
    graph = tmp_path / FIXTURE.name
    graph.write_bytes(FIXTURE.read_bytes())
    data = json.loads(FIXTURE.with_suffix(".onnx.json").read_bytes())
    if failure == "tampered":
        graph.write_bytes(b"X" + graph.read_bytes()[1:])
    elif failure == "contract":
        data["output"]["shape"] = [1]
    elif failure != "missing":
        data[failure] = 0
    if failure != "missing":
        graph.with_suffix(".onnx.json").write_text(json.dumps(data))
    result = scan.RecordedScan(enabled=True, model_path=graph).analyze(None, None)
    assert result.status == "refused" and result.reason
    factory.assert_not_called()


@pytest.mark.parametrize("field", ["shape", "type", "name"])
@pytest.mark.parametrize("side", ["input", "output"])
def test_runtime_metadata_rejected_before_run(monkeypatch, field, side):
    ort = pytest.importorskip("onnxruntime")
    session = Mock()
    session.get_providers.return_value = [scan.CPU]
    for key, spec in scan.CONTRACT.items():
        value = SimpleNamespace(name=spec["name"], shape=spec["shape"], type="tensor(float)")
        if key == side:
            setattr(
                value, field, {"name": "other", "shape": [179, 1], "type": "tensor(double)"}[field]
            )
        getattr(session, "get_" + key + "s").return_value = [value]
    factory = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", factory)
    engine = scan.RecordedScan(enabled=True, model_path=FIXTURE)
    assert factory.call_args.kwargs["providers"] == [scan.CPU]
    assert engine.session is None and engine.problem.status == "refused"
    assert side in engine.problem.reason
    session.run.assert_not_called()


def test_provider_fallback_rejected(monkeypatch):
    ort = pytest.importorskip("onnxruntime")
    session = Mock()
    session.get_providers.return_value = ["OtherProvider", scan.CPU]
    monkeypatch.setattr(ort, "InferenceSession", Mock(return_value=session))
    result = scan.RecordedScan(enabled=True, model_path=FIXTURE).analyze(None, None)
    assert result.status == "refused" and scan.CPU in result.reason
    session.run.assert_not_called()


def test_no_full_frames_retained_between_reads(monkeypatch):
    pytest.importorskip("onnxruntime")
    engine = scan.RecordedScan(enabled=True, model_path=FIXTURE)
    face = [SimpleNamespace(x=a, y=a) for a in (0.3, 0.6)]
    tracker = SimpleNamespace(observe=lambda frame, t: ({}, face))
    monkeypatch.setattr(engine, "_tracker", lambda: nullcontext(tracker))
    refs = []

    def frames():
        for i in range(180):
            frame = np.full((480, 640, 3), 100 + i % 16, np.uint8)
            refs.append(weakref.ref(frame))
            yield frame
            del frame
            assert refs[-1]() is None

    result = engine.analyze(frames(), np.arange(180) / 30)
    assert result.status == "ok"
    assert len(refs) == 180 and all(r() is None for r in refs)


def test_uniform_30hz_identity():
    t = 11.45 + np.arange(600) / 30
    _, _, grid = scan.clock(t, 20)
    rgb = np.random.default_rng(6).integers(0, 256, (600, 72, 72, 3), dtype=np.uint8)
    assert scan.native_faces(rgb, np.ones(len(t), bool), t) is rgb
    raw = np.sin(t)
    native, aligned = scan.reconstruct(raw, t, grid)
    np.testing.assert_array_equal(native, aligned)


def test_frame_causes_and_temporal_support():
    cfg = QualityConfig(max_pitch_deg=28)
    warnings, axes, _ = frame_checks(cfg, 1, 10, 0.8, 0, 3, (21, 29, -22))
    report = QualityReport(False, 0, warnings, {}, axes)
    assert set(report.reason_codes) == {
        "blur",
        "low_light",
        "overexposed",
        "low_skin_pixels",
        "head_pose_pitch",
        "head_pose_yaw",
        "head_pose_roll",
        "motion",
    }
    for label in ("NO_FACE", "INVALID_LANDMARKS", "POSE_UNAVAILABLE"):
        assert QualityReport(False, 0, [label], {}).reason_codes == (label.lower(),)
    pipeline = PulsePipeline()
    pipeline.update_regions(0, {}, report)
    assert set(pipeline.window_reasons) == {"temporal_frame_support", *report.reason_codes}


def test_low_snr_window_code():
    p = PulsePipeline(roi_mode="dynamic_snr_weighted", min_roi_snr_db=500)
    rng = np.random.default_rng(74)
    for i in range(151):
        p.update_regions(i / 30, {"forehead": 120 + rng.normal(size=3)})
    assert p.latest is None and p.window_reasons == ("low_snr",)
