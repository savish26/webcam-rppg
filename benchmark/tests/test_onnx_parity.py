"""Integration tests require only clean tuning data, never the retired split."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.core import dsp
from app.core import onnx_rppg as scan
from app.core.face_roi import MODEL_PATH, FaceROI
from benchmark.dl.protocol import FOLDS, ROOT, SUBJECTS, evaluation_ids, require_tuning
from benchmark.phase5 import models, signals, tracks

VIDEO = ROOT / f"benchmark/data/UBFC-rPPG/DATASET_2/subject{require_tuning(1)}/vid.avi"


def test_crop_edges_and_preparation():
    rng = np.random.default_rng(417)
    frame = rng.integers(0, 256, (144, 177, 3), dtype=np.uint8)
    points = [SimpleNamespace(x=a, y=b) for a, b in [(0.02, 0.12), (0.5, 0.9)]]
    np.testing.assert_array_equal(scan.square(frame, points), tracks.square(frame, points))
    crops = rng.random((12, 72, 72, 3), dtype=np.float32)
    target = models.prepare("EfficientPhys", crops).transpose(0, 3, 1, 2)
    np.testing.assert_array_equal(scan.prepare(crops), target)
    for n in (180, 300, 600):
        raw = rng.standard_normal(n)
        assert scan.bpm_from_filtered(dsp.bandpass(np.cumsum(raw))) == signals.bvp_welch_4096(
            np.cumsum(raw)
        )


@pytest.mark.skipif(
    not VIDEO.exists() or not MODEL_PATH.exists(), reason="Local tuning clip required"
)
@pytest.mark.parametrize("size", [(640, 480), (1280, 720)])
@pytest.mark.parametrize("order", ["RGB", "BGR"])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("subject", [1, 3, 8])
def test_real_crop_pixel_equality(size, order, mirror, subject):
    from benchmark.dl.source import load_subject

    video_path = load_subject(subject) / "vid.avi"
    video = cv2.VideoCapture(str(video_path))
    try:
        t = np.loadtxt(video_path.with_name("ground_truth.txt"))[2]
        with FaceROI(quality=tracks.QUALITY) as face:
            offset = 11 if subject == 8 else 0
            video.set(cv2.CAP_PROP_POS_FRAMES, offset)
            for ts in t[offset : offset + 8]:
                ok, frame = video.read()
                assert ok
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                if mirror:
                    frame = cv2.flip(frame, 1)
                _, points = face.observe(frame, ts)
                assert points
                np.testing.assert_array_equal(
                    scan.square(
                        frame if order == "BGR" else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                        points,
                        order=order,
                    ),
                    tracks.square(frame, points),
                )
    finally:
        video.release()


def test_fp32_tensor_reconstruction_and_real_bpm():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from benchmark.dl import parity
    from benchmark.dl.tuning import paths

    if (
        not all(
            p.exists()
            for p in [scan.DEFAULT_MODEL, models.MODELS / "PURE_EfficientPhys.pth", VIDEO]
        )
        or not paths()[1].exists()
    ):
        pytest.skip("Requires local export and authorized tuning assets")
    results = parity.check()
    for row in results.values():
        assert row["raw_max_abs"] <= 1e-3
        assert row["cumsum_r"] >= 0.999
    assert results["subject1_20s"]["delta_bpm"] <= 0.25


def test_cv_is_disjoint_and_limits_are_inclusive():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from benchmark.dl.run import accuracy, latency

    rows = []
    assert FOLDS == {"A": (1, 3, 4, 5), "B": (8, 9, 10, 11)}
    for fold, calibration in FOLDS.items():
        assert set(calibration).isdisjoint(evaluation_ids(fold))
        for subject in evaluation_ids(fold):
            rows.append(
                dict(
                    subject=subject,
                    fold=fold,
                    seconds=20,
                    window=0,
                    reference=70,
                    fp32=70,
                    int8=70.5,
                )
            )
    assert len({r["subject"] for r in rows}) == len(SUBJECTS) == 8
    assert accuracy(rows, 20)["passed"]
    rows[0]["int8"] = 71.51
    assert not accuracy(rows, 20)["passed"]
    rows[0]["fold"] = "B"
    with pytest.raises(ValueError, match="contaminated"):
        accuracy(rows, 20)

    def timing(a, b):
        return {"full_ms": {"p95": a}, "model_ms": {"p95": b}}

    assert latency(timing(20, 4), timing(18, 3))["passed"]
    assert not latency(timing(20, 4), timing(18.1, 2))["passed"]
    assert not latency(timing(20, 4), timing(15, 3.1))["passed"]


def test_shared_loader_forbids_subject_2():
    from benchmark.dl.source import load_subject

    with pytest.raises(ValueError, match="Forbidden subject ID"):
        load_subject(2)


@pytest.mark.parametrize(("subject", "seconds"), [(1, 20), (8, 10)])
def test_native_timestamp_parity(subject, seconds):
    """Even one bin at r >= .999 requires investigation, never threshold adjustment."""
    from benchmark.dl.source import DATA, load_subject

    if (
        not scan.DEFAULT_MODEL.exists()
        or not (DATA / f"subject{require_tuning(subject)}" / "vid.avi").exists()
    ):
        pytest.skip("Local UBFC video or FP32 export absent")
    from benchmark.datasets import Recording
    from benchmark.dl.export_onnx import reference
    from benchmark.dl.waveforms import BIN_BPM, metrics
    from benchmark.phase5 import evaluation

    record = Recording(subject, "1", load_subject(subject))
    cache = tracks.tuning_path(record, "clean")
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as f:
            data = dict(f)
    else:
        data = tracks.collect(record, "clean")
    _, grid, ix, _ = next(signals.windows(data, seconds))
    t, seen, crops = data["t"][ix], data["seen"][ix], data["crops"][ix]
    assert np.ptp(np.diff(t)) > 0
    pt = evaluation.neural_wave(reference(), evaluation.fill_crops(crops, seen), t, grid)
    result = scan.RecordedScan(enabled=True).analyze_crops(
        crops, seen, t, seconds=seconds, start_sec=grid[0]
    )
    assert result.status == "ok", result.reason
    comparison = metrics(dsp.bandpass(pt), result.filtered)
    print("Welch bin width (BPM)", BIN_BPM, comparison)
    assert BIN_BPM == signals.FS / signals.NFFT * 60 == 0.439453125
    assert result.bpm == signals.bvp_welch_4096(result.waveform)
    assert comparison["filtered_r"] >= 0.999
    assert abs(result.bpm - signals.bvp_welch_4096(pt)) <= 0.25, comparison
