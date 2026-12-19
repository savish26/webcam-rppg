"""Regression checks for clocks, subject isolation, raw PPG scoring and reporting."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy.stats import pearsonr

from app.core.pipeline import ALGORITHMS
from benchmark import eval_app_pipeline as evaluate
from benchmark.datasets import Recording, Trace
from benchmark.metrics import metrics
from benchmark.protocol import align, score_record
from benchmark.setup_toolbox import REVISION, load_scorer
from benchmark.tests.make_mock_ubfc import generate

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
REC = Recording(1, "1", Path("subject1"))
WINDOW = {"USE_SMALLER_WINDOW": True, "WINDOW_SIZE": 5}


def example(n=450):
    t = np.arange(n) / 30
    pulse = np.sin(t * 2 * np.pi * 1.2)
    rgb = np.array([132, 100, 83]) + pulse[:, None] * [0.4, 2.0, 0.2]
    return Trace(t, rgb, t, np.sin(t * 2 * np.pi * 1.8), "fixture", [])


def test_reference_hr_independent_of_optical_rate_and_matches_pinned_scorer():
    trace = example()
    scorer = load_scorer()
    out = score_record(REC, trace, ["GREEN"], WINDOW, scorer)
    assert len(out) == 3
    for i, row in enumerate(out):
        section = slice(i * 150, (i + 1) * 150)
        gt, pred, snr, _ = scorer(
            trace.rgb[section, 1],
            trace.ppg[section],
            fs=30,
            diff_flag=False,
            use_bandpass=True,
            hr_method="FFT",
        )
        assert row["predicted_bpm"] == pytest.approx(pred)
        assert row["ground_truth_bpm"] == pytest.approx(gt)
        assert row["snr_db"] == pytest.approx(snr)
        assert gt > pred + 20


@pytest.mark.parametrize("n,expected", [(309, [150, 150, 9]), (370, [150, 150, 70]), (80, [80])])
def test_nonoverlapping_schedule_and_tail(n, expected):
    rows = score_record(REC, example(n), ["GREEN"], WINDOW, load_scorer())
    assert [r["n_samples"] for r in rows] == expected
    assert rows[-1]["status"] == ("short_tail" if expected[-1] <= 9 else "ok")


def test_full_record_switch():
    rows = score_record(
        REC, example(), ["GREEN"], dict(WINDOW, USE_SMALLER_WINDOW=False), load_scorer()
    )
    assert len(rows) == 1 and rows[0]["n_samples"] == 450


def test_time_offset_is_preserved_and_no_extrapolation():
    trace = example()
    trace.ppg_t = np.arange(1.2, 12.6, 1 / 60)
    trace.ppg = 3 * trace.ppg_t
    grid, _, ref, valid = align(trace)
    assert grid[0] >= 1.2 - 1e-9 and grid[-1] <= trace.ppg_t[-1]
    np.testing.assert_allclose(ref, 3 * grid)
    assert valid.all()
    trace.ppg_t += 1000
    with pytest.raises(ValueError, match="overlap"):
        align(trace)


def test_capture_gap_is_excluded_without_shifting_other_windows():
    trace = example()
    trace.rgb[195:249] = np.nan
    rows = score_record(REC, trace, ["GREEN"], WINDOW, load_scorer())
    assert [r["status"] for r in rows] == ["ok", "unsupported_interval", "ok"]
    assert rows[-1]["start_s"] == pytest.approx(10)
    trace.rgb[:] = np.nan
    lost = score_record(REC, trace, ["POS"], WINDOW, load_scorer())
    assert all(w["status"] == "unsupported_interval" for w in lost)


def test_constant_reference_is_never_scored():
    trace = example()
    trace.ppg[:] = 3
    rows = score_record(REC, trace, ["POS"], WINDOW, load_scorer())
    assert all(r["status"] == "flat_reference" for r in rows)
    assert metrics(rows)["mae_bpm"] is None


def test_duplicate_clock_fails():
    trace = example()
    trace.ppg_t = trace.ppg_t.copy()
    trace.ppg_t[45] = trace.ppg_t[44]
    with pytest.raises(ValueError, match="strictly increasing"):
        align(trace)


@pytest.mark.parametrize("other", [1, "01", "subject001"])
def test_subject_alias_cannot_cross_partitions(other):
    with pytest.raises(ValueError, match="leakage"):
        evaluate.split_subjects([REC], {"tuning": [1], "test": [other]})


def test_all_sessions_same_split_and_unassigned_rejected():
    recordings = [REC, Recording(1, "2", Path("01-02")), Recording(2, "1", Path("02-01"))]
    result = evaluate.split_subjects(recordings, {"tuning": ["01"], "test": "remaining"})
    assert result == {"tuning": [1], "test": [2]}
    with pytest.raises(ValueError, match="Unassigned"):
        evaluate.split_subjects(recordings, {"tuning": [1], "test": []})


def test_past_test_subject_cannot_be_used_for_tuning(tmp_path):
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "summary.json").write_text(
        json.dumps({"dataset": "PURE", "subjects": {"tuning": [1], "test": [2]}}), encoding="utf-8"
    )
    assignment = {"tuning": [2], "test": [1]}
    with pytest.raises(ValueError, match="leakage"):
        evaluate.check_history(tmp_path, "PURE", assignment)
    evaluate.check_history(tmp_path, "MMPD", assignment)


def test_statistics_and_limits_use_sample_sd():
    gt = np.array([66, 74, 97, 108])
    delta = np.array([-3, 2, 1, 5])
    pred = gt + delta
    rows = [
        dict(status="ok", predicted_bpm=p, ground_truth_bpm=y, snr_db=s)
        for p, y, s in zip(pred, gt, np.arange(4), strict=True)
    ]
    computed = metrics([*rows, {"status": "flat_reference"}])
    assert computed["mae_bpm"] == pytest.approx(np.abs(delta).mean())
    assert computed["rmse_bpm"] == pytest.approx(np.sqrt((delta**2).mean()))
    assert computed["mape_pct"] == pytest.approx(100 * np.mean(np.abs(delta) / gt))
    assert computed["mean_snr_db"] == pytest.approx(np.arange(4).mean())
    assert computed["pearson_r"] == pytest.approx(pearsonr(gt, pred).statistic)
    assert computed["pearson_p"] == pytest.approx(pearsonr(gt, pred).pvalue)
    assert computed["bias_bpm"] == pytest.approx(delta.mean())
    assert computed["loa_lower_bpm"] == pytest.approx(delta.mean() - 1.96 * delta.std(ddof=1))
    assert computed["loa_upper_bpm"] == pytest.approx(delta.mean() + 1.96 * delta.std(ddof=1))
    assert computed["n_excluded"] == 1
    assert metrics(rows[:1])["loa_lower_bpm"] is None
    assert metrics([rows[0], rows[0]])["pearson_r"] is None
    with pytest.raises(ValueError):
        metrics([dict(rows[0], ground_truth_bpm=0)])


def test_mock_end_to_end_and_artifact_provenance(tmp_path):
    generate(tmp_path)
    cfg = evaluate.read_config(CONFIGS / "mock_ubfc.yaml", data_root=tmp_path)
    with TemporaryDirectory(dir=evaluate.ARCHIVE) as folder:
        dest, _ = evaluate.run(cfg, Path(folder))
        summary = json.loads((dest / "summary.json").read_text(encoding="utf-8"))
        assert summary["synthetic"] and summary["toolbox_commit"] == REVISION
        assert yaml.safe_load((dest / "config.yaml").read_text(encoding="utf-8")) == cfg
        assert (dest / "git_commit.txt").read_text().strip() == evaluate._git("rev-parse", "HEAD")
        assert set(summary["aggregate"]) == set(ALGORITHMS)
        assert json.loads((dest / "recordings.json").read_text())[0]["clock"] == "paired_ubfc_row_3"
        subjects = list(csv.DictReader((dest / "per_subject_metrics.csv").read_text().splitlines()))
        windows = list(csv.DictReader((dest / "windows.csv").read_text().splitlines()))
        assert len(subjects) == len(ALGORITHMS)
        assert all(row["subject"] == "1" for row in subjects)
        for algorithm, aggregate in summary["aggregate"].items():
            estimates = [float(w["predicted_bpm"]) for w in windows if w["algorithm"] == algorithm]
            programmed = json.loads((tmp_path / "synthetic.json").read_text())["bpm"]
            assert len(estimates) == len(programmed) == aggregate["n_windows"]
            assert aggregate["n_excluded"] == 0
            known = np.mean(np.abs(np.subtract(estimates, programmed)))
            assert aggregate["known_signal_mae_bpm"] == pytest.approx(known)
            assert known < 1.5 and aggregate["mae_bpm"] < 1.5
        for name in ("bland_altman.png", "scatter.png"):
            with Image.open(dest / name) as figure:
                assert figure.width > 2000 and figure.info["dpi"][0] >= 299
                figure.verify()


@pytest.mark.parametrize(
    ("partition", "subjects", "message"),
    [("test", [1], "permanently retired"), ("tuning", [1, 2], "Forbidden subject ID")],
)
def test_retired_ubfc_rejected_before_discovery(tmp_path, partition, subjects, message):
    cfg = evaluate.read_config(CONFIGS / "ubfc_rppg.yaml", data_root=tmp_path)
    cfg["split"] = partition
    cfg["subjects"]["tuning"] = subjects
    with pytest.raises(ValueError, match=message):
        evaluate.run(cfg, archive=tmp_path)
