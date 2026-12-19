"""Exercise dataset formats with small, generated samples and recorded clock fields."""

import json
from contextlib import nullcontext
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest
from scipy.io import savemat

from app.core import face_roi
from benchmark import datasets
from benchmark.eval_app_pipeline import read_config
from benchmark.setup_toolbox import HERE
from benchmark.tests.make_mock_ubfc import generate


def rgb_mean(frame, timestamp):
    return cv2.mean(frame)[:3][::-1]


def test_ubfc_fixture_clock_overrides_avi_rate(tmp_path):
    generate(tmp_path)
    (record,) = datasets.discover(tmp_path, "MOCK-UBFC")
    trace = datasets.load_trace(record, "MOCK-UBFC")
    assert trace.clock == "paired_ubfc_row_3"
    assert np.ptp(np.diff(trace.frame_t)) > 0.005
    assert trace.frame_t.size == 3000
    with pytest.raises(ValueError, match="marker"):
        datasets.discover(tmp_path, "UBFC-rPPG")


def test_ubfc_distinct_reference_clock_and_sidecar(tmp_path):
    video = generate(tmp_path)
    ref = video.with_name("ground_truth.txt")
    data = np.loadtxt(ref)
    np.savetxt(ref, data[:, ::2])
    trace = datasets._read_ubfc(video.parent, rgb_mean).validate()
    assert trace.clock == "video_pts"
    assert len(trace.frame_t) == 2 * len(trace.ppg_t)
    np.savetxt(video.with_name("frame_times.txt"), data[2] + 0.25)
    updated = datasets._read_ubfc(video.parent, rgb_mean).validate()
    np.testing.assert_allclose(updated.frame_t, data[2] + 0.25)


def test_real_roi_route_uses_equal_mean_and_resets_per_clip(tmp_path, monkeypatch):
    folder = tmp_path / "01-02"
    images = folder / folder.name
    images.mkdir(parents=True)
    start = 1_392_643_993_642_815_000
    for stamp in [start + 40_000_001, start]:
        image = np.full((4, 6, 3), [14, 41, 132], dtype=np.uint8)
        assert cv2.imwrite(str(images / f"Image{stamp}.png"), image)
    labels = {
        "/FullPackage": [
            {"Timestamp": start + i * 20_000_000, "Value": {"waveform": 75 + i}}
            for i in range(-1, 4)
        ]
    }
    (folder / "01-02.json").write_text(json.dumps(labels), encoding="utf-8")
    (record,) = datasets.discover(tmp_path, "PURE")
    assert record.subject == 1 and record.session == "2"
    times = []

    def track(frame, timestamp):
        times.append(timestamp)
        np.testing.assert_array_equal(frame[0, 0], [14, 41, 132])
        return {str(i): SimpleNamespace(rgb=np.array([132 + i, 41, 14])) for i in range(3)}

    monkeypatch.setattr(face_roi, "FaceROI", lambda: nullcontext(SimpleNamespace(process=track)))
    trace = datasets.load_trace(record, "PURE")
    datasets.load_trace(record, "PURE")
    np.testing.assert_allclose(times, [0, 0.040000001] * 2, atol=1e-11, rtol=0)
    np.testing.assert_allclose(trace.ppg_t, [-0.02, 0, 0.02, 0.04, 0.06])
    np.testing.assert_array_equal(trace.rgb[0], [133, 41, 14])
    assert trace.ppg[0] == 74


@pytest.mark.parametrize("hdf", [False, True])
def test_mmpd_timestamps_rgb_and_shape(tmp_path, hdf):
    subject = tmp_path / "subject3"
    subject.mkdir()
    file = subject / "p3_2.mat"
    rgb = np.full((3, 8, 10, 3), [145, 116, 80], dtype=np.uint8)
    samples = {
        "GT_ppg": np.array([[2, 3, 4]]),
        "video": rgb / 255,
        "frame_times_s": np.array([[0.0, 0.031, 0.066]]),
    }
    if hdf:
        with h5py.File(file, "w") as f:
            for key, value in samples.items():
                f[key] = value.T
    else:
        savemat(file, samples)
    (record,) = datasets.discover(tmp_path, "MMPD")
    assert record.subject == 3 and record.session == "2"
    trace = datasets._read_mmpd(record.path, rgb_mean).validate()
    np.testing.assert_allclose(trace.rgb, rgb[:, 0, 0])
    np.testing.assert_allclose(trace.frame_t, [0, 0.031, 0.066])
    np.testing.assert_array_equal(trace.ppg, [2, 3, 4])


def test_mmpd_untimed_files_require_real_clock(tmp_path):
    mat = tmp_path / "p1_0.mat"
    savemat(mat, {"GT_ppg": np.array([1, 2, 3]), "video": np.zeros((2, 3, 4, 3))})
    with pytest.raises(ValueError, match="nominal FPS"):
        datasets._read_mmpd(mat, rgb_mean)
    np.savetxt(mat.with_suffix(".frame_times.txt"), [0.0, 0.034])
    with pytest.raises(ValueError, match="unpaired"):
        datasets._read_mmpd(mat, rgb_mean)
    np.savetxt(mat.with_suffix(".ppg_times.txt"), [0.0, 0.017, 0.034])
    trace = datasets._read_mmpd(mat, rgb_mean).validate()
    assert len(trace.files) == 3


def test_mmpd_off_by_default_and_subject_integrity(tmp_path):
    cfg = HERE / "configs/mmpd.yaml"
    with pytest.raises(ValueError, match="disabled"):
        read_config(cfg)
    assert read_config(cfg, enable_mmpd=True)["enabled"]
    subject = tmp_path / "subject4"
    subject.mkdir()
    (subject / "p3_1.mat").touch()
    with pytest.raises(ValueError, match="disagree"):
        datasets.discover(tmp_path, "MMPD")


def test_pure_duplicate_session_aliases_rejected(tmp_path):
    (tmp_path / "01-02").mkdir()
    (tmp_path / "1-2").mkdir()
    with pytest.raises(ValueError, match="Duplicate"):
        datasets.discover(tmp_path, "PURE")
