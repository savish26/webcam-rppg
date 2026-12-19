"""Phase 3 ablation and timing safeguards. All inputs here are synthetic."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import yaml
from scipy.io import savemat
from threadpoolctl import threadpool_limits

from benchmark import datasets
from benchmark import eval_app_pipeline as evaluate
from benchmark.metrics import metrics
from benchmark.protocol import score_record
from benchmark.setup_toolbox import HERE, load_scorer
from benchmark.tests.make_mock_ubfc import generate

CONFIGS = HERE / "configs"


def mean(frame, timestamp):
    return frame.mean(axis=(0, 1))[::-1]


def test_mmpd_only_when_opted_in_and_recorded_clock_always_wins(tmp_path):
    file = tmp_path / "p1_0.mat"
    samples = dict(video=np.ones((5, 8, 9, 3), np.uint8), GT_ppg=np.arange(5))
    savemat(file, samples)
    with pytest.raises(ValueError, match="nominal FPS"):
        datasets._read_mmpd(file, mean)
    cfg = evaluate.read_config(CONFIGS / "mmpd.yaml", enable_mmpd=True)
    assert cfg["allow_nominal_fps"] is True
    generated = datasets._read_mmpd(file, mean, allow_nominal_fps=True)
    assert generated.clock == "nominal_fps_dataset_spec"
    np.testing.assert_allclose(generated.frame_t, np.arange(5) / 30)
    np.testing.assert_array_equal(generated.frame_t, generated.ppg_t)
    recorded = np.array([0.01, 0.045, 0.085, 0.116, 0.159])
    savemat(file, dict(samples, frame_times_s=recorded))
    actual = datasets._read_mmpd(file, mean, allow_nominal_fps=True).validate()
    assert actual.clock == "mmpd_seconds"
    np.testing.assert_array_equal(actual.frame_t, recorded)
    savemat(file, dict(samples, frame_times_s=recorded[::-1]))
    with pytest.raises(ValueError, match="strictly increasing"):
        datasets._read_mmpd(file, mean, allow_nominal_fps=True).validate()
    savemat(file, dict(samples, GT_ppg=np.arange(7)))
    with pytest.raises(ValueError, match="frame-paired"):
        datasets._read_mmpd(file, mean, allow_nominal_fps=True)


@pytest.mark.parametrize("config", ["ubfc_rppg.yaml", "pure.yaml", "mock_ubfc.yaml"])
def test_nominal_option_cannot_escape_mmpd(config):
    with pytest.raises(ValueError, match="restricted"):
        evaluate.read_config(CONFIGS / config, allow_nominal_fps=True)


def test_cli_overrides_yaml_and_accepts_legacy_window(tmp_path, monkeypatch):
    path = CONFIGS / "ubfc_rppg.yaml"
    cfg = yaml.safe_load(path.read_text())
    assert cfg["window_sec"] == 20
    cfg["window_sec"] = 15.5
    updated = tmp_path / "changed.yaml"
    updated.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert evaluate.read_config(updated)["INFERENCE"]["EVALUATION_WINDOW"]["WINDOW_SIZE"] == 15.5
    observed = {}

    def capture(config):
        observed.update(config)
        return tmp_path, {"synthetic": True, "aggregate": {}}

    monkeypatch.setattr(evaluate, "run", capture)
    assert (
        evaluate.main(
            [
                "--config",
                str(updated),
                "--window-sec",
                "10",
                "--use-skin-mask",
                "--use-quality-gate",
                "--roi-mode",
                "dynamic_snr_weighted",
                "--min-roi-snr-db",
                "-2.5",
            ]
        )
        == 0
    )
    assert observed["window_sec"] == observed["INFERENCE"]["EVALUATION_WINDOW"]["WINDOW_SIZE"] == 10
    assert observed["roi_mode"] == "dynamic_snr_weighted"
    assert observed["use_skin_mask"] and observed["use_quality_gate"]
    assert observed["min_roi_snr_db"] == -2.5
    cfg.pop("window_sec")
    cfg["INFERENCE"]["EVALUATION_WINDOW"]["WINDOW_SIZE"] = 12
    updated.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert evaluate.read_config(updated)["window_sec"] == 12


def test_time_source_saved_in_summary_and_recording(tmp_path, monkeypatch):
    # A timed test signal in a generated, paired MAT. Replace the tracker only.
    subject = tmp_path / "subject1"
    subject.mkdir()
    t = np.arange(300) / 30
    ref = np.sin(2 * np.pi * t * 1.2)
    video = np.full((300, 5, 5, 3), 120, np.uint8)
    video[..., 1] = (110 + 10 * ref[:, None, None]).astype(np.uint8)
    savemat(subject / "p1_0.mat", {"video": video, "GT_ppg": ref})

    def read(record, dataset, *, vision, allow_nominal_fps):
        return datasets._read_mmpd(record.path, mean, allow_nominal_fps=allow_nominal_fps)

    monkeypatch.setattr(evaluate, "load_trace", read)
    cfg = evaluate.read_config(CONFIGS / "mmpd.yaml", data_root=tmp_path, enable_mmpd=True)
    cfg["algorithms"] = ["GREEN"]
    with TemporaryDirectory(dir=evaluate.ARCHIVE) as folder:
        output, _ = evaluate.run(cfg, Path(folder))
        summary = json.loads((output / "summary.json").read_text())
        (recording,) = json.loads((output / "recordings.json").read_text())
        assert (
            summary["timestamp_source"] == recording["timestamp_source"] == datasets.NOMINAL_CLOCK
        )
        assert summary["nominal_fps"] == 30


def test_ubfc_repeat_timestamp_keeps_first_pair(tmp_path):
    folder = generate(tmp_path).parent
    path = folder / "ground_truth.txt"
    rows = np.loadtxt(path)
    rows[2, 10] = rows[2, 9]
    np.savetxt(path, rows)
    trace = datasets._read_ubfc(folder, mean).validate()
    assert trace.duplicate_times == 1
    np.testing.assert_allclose(trace.ppg, np.delete(rows[0], 10))
    np.testing.assert_allclose(trace.frame_t, np.delete(rows[2], 10))
    rows[2, 10] = rows[2, 9] - 0.01
    np.savetxt(path, rows)
    with pytest.raises(ValueError, match="backward"):
        datasets._read_ubfc(folder, mean)


def test_optical_roi_weights_independent_of_reference(tmp_path):
    generate(tmp_path)
    (rec,) = datasets.discover(tmp_path, "MOCK-UBFC")
    raw = datasets.load_trace(rec, "MOCK-UBFC")
    window = {"USE_SMALLER_WINDOW": True, "WINDOW_SIZE": 20}
    with threadpool_limits(limits=1, user_api="blas"):

        def run(trace):
            return score_record(rec, trace, ["POS"], window, load_scorer(), roi_mode="single")

        a = run(raw)
        b = run(replace(raw, ppg=np.sin(2 * np.pi * 1.4 * raw.ppg_t)))
    assert [w["roi_weights"] for w in a] == [w["roi_weights"] for w in b]
    assert [w["predicted_bpm"] for w in a] == [w["predicted_bpm"] for w in b]
    assert a[0]["ground_truth_bpm"] != b[0]["ground_truth_bpm"]


def test_mock_motion_stress_against_static_control(tmp_path):
    # Paired optical perturbations on the original mock video. No reference pixels
    # or BPM values enter the SNR weights or any extractor.
    generate(tmp_path)
    (rec,) = datasets.discover(tmp_path, "MOCK-UBFC")
    cfg = evaluate.read_config(CONFIGS / "mock_ubfc.yaml", data_root=tmp_path, use_skin_mask=True)
    raw = datasets.load_trace(rec, "MOCK-UBFC", vision=evaluate.vision_options(cfg))
    rng = np.random.default_rng(2026)
    regions = raw.regions.copy()
    for name in ("left_cheek", "right_cheek"):
        noise = rng.normal(0, 24, size=raw.rgb.shape)
        regions[name] = np.clip(regions[name] + noise, 0, 255)
    damaged = replace(raw, rgb=np.mean(list(regions.values()), axis=0), regions=regions)
    # Also project an equal RGB mean separately in each window. A single input
    # with a permissive SNR cutoff leaves no region selection or weighting.
    equal = replace(damaged, regions={"forehead": damaged.rgb})
    window = cfg["INFERENCE"]["EVALUATION_WINDOW"]
    with threadpool_limits(limits=1, user_api="blas"):
        for algorithm in ("POS", "OMIT", "CHROM"):
            results = {}
            for label, trace, mode, threshold in (
                ("static_3roi", damaged, "static_3roi", 0.0),
                ("windowed_equal_rgb", equal, "single", -100.0),
                ("dynamic_snr_weighted", damaged, "dynamic_snr_weighted", 0.0),
            ):
                windows = score_record(
                    rec,
                    trace,
                    [algorithm],
                    window,
                    load_scorer(),
                    roi_mode=mode,
                    min_roi_snr_db=threshold,
                )
                assert len(windows) == 6 and all(row["status"] == "ok" for row in windows)
                results[label] = metrics(windows)["mae_bpm"]
            print(
                "Synthetic RGB perturbation, seed 2026, SD 24, six paired 20 s windows, MAE BPM",
                algorithm,
                results,
            )
            assert results["dynamic_snr_weighted"] < 1.5
            assert results["dynamic_snr_weighted"] < results["static_3roi"]
            assert results["dynamic_snr_weighted"] < results["windowed_equal_rgb"]
