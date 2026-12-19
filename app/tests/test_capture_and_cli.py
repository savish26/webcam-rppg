"""Headless camera, region, logging and hotkey checks. No physical sensor is used."""

import io
import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from app import run_cli
from app.core import camera, face_roi, session
from app.core.pipeline import PulsePipeline
from app.core.preview import FrameRate, render_preview


def test_camera_timestamps_release_and_read_failure(monkeypatch):
    fake = Mock()
    frame = np.zeros((240, 320, 3), np.uint8)
    fake.read.side_effect = [(True, frame), (False, None)]
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda index: fake)
    monkeypatch.setattr(camera, "perf_counter", lambda: 8.12345)
    with camera.Camera(0) as device:
        image, timestamp = device.read()
        assert image is frame and timestamp == 8.12345
        with pytest.raises(RuntimeError, match="stopped"):
            device.read()
    fake.release.assert_called_once()


@pytest.mark.parametrize(
    "backend,normalized,manual", [("MSMF", 0, 0), ("V4L2", 0, 1), ("V4L2", 1, 0.25)]
)
def test_driver_lock_attempts_and_readback(backend, normalized, manual, caplog):
    fake = Mock()
    fake.getBackendName.return_value = backend
    values = {
        cv2.CAP_PROP_MODE: normalized,
        cv2.CAP_PROP_AUTO_EXPOSURE: manual,
        cv2.CAP_PROP_AUTO_WB: 1,
    }
    fake.set.return_value = True
    fake.get.side_effect = values.get
    with caplog.at_level("INFO"):
        result = camera.lock_auto_controls(fake)
    fake.set.assert_any_call(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
    fake.set.assert_any_call(cv2.CAP_PROP_AUTO_WB, 0.0)
    assert result == {"auto_exposure": True, "auto_white_balance": False}
    assert "accepted" in caplog.text and "unconfirmed" in caplog.text


def test_masked_means_rgb_hulls_and_out_of_frame():
    image = np.zeros((101, 101, 3), np.uint8)
    landmarks = [None] * 478
    expected = {}
    for k, (name, indices) in enumerate(face_roi.ROI_INDICES.items()):
        points = np.array([[0, 10], [10, 0], [20, 10], [10, 20]]) + [5 + 30 * k, 15]
        for j, index in enumerate(indices):
            x, y = points[j % 4] / 100
            landmarks[index] = SimpleNamespace(x=x, y=y)
        bgr = (21 + k, 84, 137 - k)
        cv2.fillConvexPoly(image, points.astype(np.int32), bgr)
        expected[name] = bgr[::-1]
    regions = face_roi.measure_regions(image, landmarks)
    assert set(regions) == {"forehead", "left_cheek", "right_cheek"}
    for name, region in regions.items():
        np.testing.assert_allclose(region.rgb, expected[name])
        assert region.polygon.shape == (4, 2) and cv2.isContourConvex(region.polygon)
    landmarks[69].x = -0.01
    assert not face_roi.measure_regions(image, landmarks)


def test_video_clock_conversion_does_not_drop_submillisecond_frames(monkeypatch):
    tracker = Mock()
    tracker.detect_for_video.return_value.face_landmarks = []
    monkeypatch.setattr(face_roi, "ensure_model", lambda: "unused.task")
    factory = Mock(return_value=tracker)
    monkeypatch.setattr(face_roi.mp.tasks.vision.FaceLandmarker, "create_from_options", factory)
    with face_roi.FaceROI() as roi:
        for t in (1.0, 1.0001, 1.05):
            assert not roi.process(np.zeros((16, 16, 3), np.uint8), t)
    assert factory.call_args.args[0].running_mode == face_roi.mp.tasks.vision.RunningMode.VIDEO
    assert [c.args[1] for c in tracker.detect_for_video.call_args_list] == [1000, 1001, 1050]
    tracker.close.assert_called_once()


def test_corrupt_model_never_activated(tmp_path):
    path = tmp_path / "model.task"
    with pytest.raises(FileNotFoundError, match="Face Landmarker"):
        face_roi.ensure_model(path)
    assert not path.exists()
    path.write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="checksum"):
        face_roi.ensure_model(path)


def test_effective_fps_uses_capture_intervals():
    meter = FrameRate()
    assert meter.update(2.01) == 0
    meter.update(2.04)
    assert meter.update(2.09) == pytest.approx(2 / 0.08)


def test_session_header_is_exclusive_and_has_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(
        session, "_git", lambda *args: "test-revision" if args[0] == "rev-parse" else ""
    )
    with session.open_session(PulsePipeline(), None, 0, tmp_path) as stream:
        assert stream.mode == "x"
    header = json.loads(next(tmp_path.iterdir()).read_text(encoding="utf-8"))
    assert header["git_commit"] == "test-revision" and not header["dirty"]
    assert header["band_hz"] == [0.7, 3.0] and header["nfft"] == 4096


def test_preview_and_metric_log_exclude_raw_data():
    p = PulsePipeline()
    t = np.arange(155) / 25
    for timestamp in t:
        p.update(timestamp, [150, 105 + np.sin(timestamp * 2 * np.pi), 95])
    frame = np.zeros((360, 640, 3), np.uint8)
    poly = np.array([[5, 5], [30, 5], [30, 20]], np.int32)
    regions = {"forehead": face_roi.Region(np.zeros(3), poly)}
    assert p.latest is not None
    preview = render_preview(frame, regions, p, 25, t[-1])
    assert preview.shape[0] > frame.shape[0] and not frame.any()
    log = io.StringIO()
    session.log_estimate(log, p.latest)
    assert set(json.loads(log.getvalue())) == {"algorithm", "monotonic_sec", "snr_db"}


def test_cli_hotkeys_and_shutdown(monkeypatch):
    tracker, webcam = Mock(), Mock()
    poly = np.array([[20, 10], [30, 10], [20, 25]], np.int32)
    tracker.process.return_value = {
        name: face_roi.Region(np.array([144, 100, 90]), poly) for name in face_roi.ROI_INDICES
    }
    frame = np.zeros((360, 640, 3), np.uint8)
    webcam.read.side_effect = [(frame, t) for t in (2.0, 2.04, 2.09)]
    monkeypatch.setattr(run_cli, "Camera", lambda index: nullcontext(webcam))
    monkeypatch.setattr(run_cli, "FaceROI", lambda: nullcontext(tracker))
    monkeypatch.setattr(run_cli, "open_session", lambda *args: io.StringIO())
    monkeypatch.setattr(cv2, "namedWindow", Mock())
    monkeypatch.setattr(cv2, "imshow", Mock())
    monkeypatch.setattr(cv2, "waitKey", Mock(side_effect=map(ord, "arq")))
    monkeypatch.setattr(cv2, "getWindowProperty", Mock(return_value=1))
    monkeypatch.setattr(cv2, "destroyAllWindows", Mock())
    pipeline = PulsePipeline("GREEN")
    run_cli.run_preview(SimpleNamespace(camera=0, lock_controls=False), pipeline)
    assert pipeline.algorithm == "CHROM" and pipeline.duration == 0
    assert cv2.imshow.call_count == 3
    cv2.destroyAllWindows.assert_called_once()
