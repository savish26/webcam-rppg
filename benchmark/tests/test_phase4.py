"""Camera-free regression and parity checks for the tuning-only matrix."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy.stats import wilcoxon
from threadpoolctl import threadpool_limits

from app.core.quality_gate import QualityConfig
from app.core.skin_mask import SkinConfig
from benchmark import feature_cache as cache
from benchmark import run_ablations as runner
from benchmark.ablations.evm import magnify
from benchmark.datasets import Recording, Trace
from benchmark.eval_app_pipeline import read_config
from benchmark.generate_ablation_report import contrasts, paired_test, sensitivity, strata
from benchmark.metrics import REJECTION_KEYS, metrics
from benchmark.protocol import score_record
from benchmark.setup_toolbox import load_scorer, matrix_scorer

RECORD = Recording(1, "1", Path("fixture"))
WINDOW = {"WINDOW_SIZE": 5, "USE_SMALLER_WINDOW": True}


@pytest.fixture(scope="module")
def scorer():
    with threadpool_limits(limits=1, user_api="blas"):
        yield matrix_scorer()


def trace(n=300):
    t = np.arange(n) / 30
    a = np.sin(2 * np.pi * 1.2 * t)
    b = np.sin(2 * np.pi * 1.7 * t)
    rgb = [170, 125, 98] + a[:, None] * [0.2, 2.0, 0.1]
    return Trace(
        t,
        rgb,
        t,
        b,
        "paired_ubfc_row_3",
        [],
        hr=73 + t,
        regions={
            "forehead": rgb,
            "left_cheek": rgb + np.random.default_rng(9).normal(size=rgb.shape),
        },
    )


@pytest.mark.parametrize("size", [28, 150, 300, 600])
def test_pinned_fft_and_snr_parity(size, scorer):
    x, y = np.random.default_rng(size).normal(size=(2, size))
    kwargs = dict(fs=30, diff_flag=False, use_bandpass=True, hr_method="FFT")
    original = load_scorer()(x, y, **kwargs)
    np.testing.assert_allclose(scorer(x, y, **kwargs)[:3], original[:3], rtol=1e-12)


@pytest.mark.parametrize("method", ["GREEN", "CHROM", "POS", "OMIT", "LGI"])
def test_gate_off_never_drops_low_snr_windows(method, scorer):
    def rows(gate):
        return score_record(
            RECORD,
            trace(),
            [method],
            WINDOW,
            scorer,
            roi_mode="dynamic_snr_weighted",
            min_roi_snr_db=1000,
            use_quality_gate=gate,
        )

    accepted = rows(False)
    assert all(r["snr_fallback"] and r["welch_hr_status"] == "ok" for r in accepted)
    assert metrics(accepted)["coverage_pct"] == 100
    for row in accepted:
        strengths = json.loads(row["roi_snr_db"])
        assert json.loads(row["roi_weights"]) == {max(strengths, key=strengths.get): 1.0}
    gated = metrics(rows(True))
    assert gated["coverage_pct"] == 0 and gated["rejection_counts"]["low_snr"] == 2
    assert set(REJECTION_KEYS) <= set(gated["rejection_counts"])


def test_dual_references_use_native_hr_samples_in_each_window(scorer):
    s = trace()
    # Use a nonuniform clock, and a device HR independent of the BVP and optical rates.
    s.ppg_t = s.ppg_t.copy()
    s.ppg_t[1:149] *= 0.9
    s.ppg = np.sin(2 * np.pi * 1.7 * s.ppg_t)
    s.hr[:150] = np.linspace(70, 85, 150)
    s.hr[0] = 1.0
    rows = score_record(RECORD, s, ["GREEN"], WINDOW, scorer)
    assert rows[0]["hr_below_40"] == 1 and rows[0]["hr_samples"] == 150
    for i, row in enumerate(rows):
        assert row["welch_hr_ground_truth_bpm"] == pytest.approx(
            s.hr[i * 150 : i * 150 + 150].mean()
        )
        assert row["welch_hr_predicted_bpm"] == pytest.approx(72, abs=0.6)
        assert row["toolbox_fft_ground_truth_bpm"] == pytest.approx(102, abs=4)
    stats = metrics(rows)
    for prefix in ("toolbox_fft", "welch_hr"):
        pred, gt = (
            np.array([r[f"{prefix}_{field}_bpm"] for r in rows])
            for field in ("predicted", "ground_truth")
        )
        errors = pred - gt
        for name, expected in dict(
            mae_bpm=abs(errors).mean(),
            rmse_bpm=np.sqrt(np.mean(errors**2)),
            mape_pct=100 * np.mean(abs(errors) / gt),
            bias_bpm=errors.mean(),
            loa_upper_bpm=errors.mean() + 1.96 * errors.std(ddof=1),
            loa_lower_bpm=errors.mean() - 1.96 * errors.std(ddof=1),
        ).items():
            assert stats[f"{prefix}_{name}"] == pytest.approx(expected)
        assert f"{prefix}_pearson_r" in stats
    fallback = score_record(RECORD, replace(s, hr=None), ["GREEN"], WINDOW, scorer)
    assert fallback[1]["hr_source"] == "bvp_welch"
    assert fallback[1]["welch_hr_ground_truth_bpm"] == pytest.approx(102, abs=1)


def test_single_fixed_forehead_and_short_tail_scored_without_padding(scorer):
    s = trace(178)
    s.regions["left_cheek"] = s.rgb * 5
    out = score_record(RECORD, s, ["POS"], WINDOW, scorer, roi_mode="single")
    assert all(json.loads(r["roi_weights"]) == {"forehead": 1.0} for r in out)
    assert out[-1]["n_samples"] == 28 and out[-1]["context_samples"] == 20
    assert out[-1]["hr_samples"] == 28 and out[-1]["welch_hr_status"] == "ok"
    s.regions.pop("forehead")
    assert all(
        r["status"] != "ok"
        for r in score_record(RECORD, s, ["GREEN"], WINDOW, scorer, roi_mode="single")
    )


def test_paired_stall_bridging_does_not_hide_tracking_loss(scorer):
    s = trace()
    keep = np.r_[0:50, 71:300]
    gap = Trace(s.frame_t[keep], s.rgb[keep], s.ppg_t[keep], s.ppg[keep], s.clock, [])
    assert score_record(RECORD, gap, ["GREEN"], WINDOW, scorer)[0]["status"] == "ok"
    gated = score_record(RECORD, gap, ["GREEN"], WINDOW, scorer, use_quality_gate=True)
    assert gated[0]["rejection_reason"] == "clock_gap"
    s.rgb[50:71] = np.nan
    assert score_record(RECORD, s, ["GREEN"], WINDOW, scorer)[0]["status"] == "unsupported_interval"


def test_replay_preserves_raw_and_rejects_motion_blur_and_lighting():
    series = trace(9)
    data = np.tile([60.0, 100, 0.01, 0.9, 0.02, 0, 0, 0], (9, 1))
    data[0, 0] = 1
    data[1, 1] = 9
    data[2, 2] = 0.5
    data[3, 3] = 0.1
    data[4, 4] = 2
    data[5, 5] = 21
    data[6, 6] = 25
    data[7, 6] = 30
    data[8] = np.nan
    gate = QualityConfig(max_pitch_deg=28)
    gated = cache.gated_trace(series, {"quality": data}, gate)
    assert np.isfinite(series.rgb).all()
    assert np.where(np.isfinite(gated.rgb[:, 0]))[0].tolist() == [6]
    assert gated.diagnostics["EXCESSIVE_ROTATION"] == 2
    assert gated.diagnostics["EXCESSIVE_MOTION"] == 1
    assert "NO_FACE" in gated.frame_reasons[-1]


def test_feature_cache_shares_frames_but_separates_views_and_invalidates(tmp_path, monkeypatch):
    calls = []

    def extract(record, skin, spec):
        calls.append(record)
        return {"masked": np.ones((3, 3, 3)), "plain": np.zeros((3, 3, 3))}

    monkeypatch.setattr(cache, "extract", extract)
    rec = replace(RECORD, path=tmp_path)
    video = tmp_path / "vid.avi"
    video.write_bytes(b"fixture")
    args = (rec, SkinConfig(), {"kind": "clean"}, tmp_path / "cache")
    p = cache.cache_record(*args)
    assert p == cache.cache_record(*args) and len(calls) == 1
    obj = cache.read_features(p)
    keys = json.loads(str(obj["views"]))
    assert len(keys) == 6
    assert keys[cache.view_key(p.stem, "single", True)] == "masked"
    assert keys[cache.view_key(p.stem, "single", False)] == "plain"
    video.write_bytes(b"changed fixture")
    assert cache.cache_record(*args) != p
    assert cache.cache_record(rec, SkinConfig(), {"kind": "evm"}, args[-1]) != p


@pytest.mark.parametrize("level", [0, 1, 2])
def test_evm_odd_sizes_stability_and_irregular_times(level):
    t = np.cumsum(np.random.default_rng(47).uniform(0.03, 0.04, 150))
    frames = np.full((150, 31, 43, 3), 120, np.uint8)
    np.testing.assert_array_equal(magnify(frames, t, level=level), frames)
    frames[:, 8:21, 10:29, 1] = (120 + 6 * np.sin(2 * np.pi * 1.2 * t))[:, None, None]
    np.testing.assert_array_equal(magnify(frames, t, level=level, alpha=0), frames)
    output = magnify(frames, t, level=level, alpha=6)
    assert output.shape == frames.shape and output.dtype == np.uint8
    assert output[..., 1].std() > frames[..., 1].std()
    with pytest.raises(ValueError, match="increasing"):
        magnify(frames, t[::-1], level=level)


def test_paired_wilcoxon_strict_identity_coverage_and_ties():
    def row(i, d):
        return dict(
            status="ok",
            dataset="UBFC-rPPG",
            split="tuning",
            subject=i,
            session="1",
            window_sec=20,
            window=0,
            start_s=0,
            last_sample_s=19.96,
            n_samples=600,
            ground_truth_bpm=80,
            predicted_bpm=80 + d,
        )

    a = [row(i, i) for i in range(1, 11)]
    b = [row(i, 0) for i in range(1, 11)]
    result = paired_test(a, b[::-1], "toolbox_fft")
    assert result["p_value"] == pytest.approx(wilcoxon(np.arange(1, 11)).pvalue)
    assert result["significant"] and result["n_pairs"] == 10
    assert paired_test(a, a, "toolbox_fft")["p_value"] == 1
    assert paired_test(a, b[:-1], "toolbox_fft") is None
    for field, val in [
        ("status", "flat"),
        ("session", "2"),
        ("window_sec", 10),
        ("ground_truth_bpm", 75),
    ]:
        assert paired_test(a, [dict(b[0], **{field: val}), *b[1:]], "toolbox_fft") is None
    assert paired_test(a, b, "welch_hr") is None
    with pytest.raises(ValueError, match="Duplicate"):
        paired_test(a + [a[0]], b, "toolbox_fft")
    tests = contrasts({"baseline.POS": a, "baseline.CHROM": b, "baseline.OMIT": b})
    assert len(tests) == 3 and all(t["holm_p"] >= t["p_value"] for t in tests)


def test_strata_do_not_guess_missing_annotations():
    row = dict(
        dataset="MMPD",
        split="tuning",
        subject=1,
        case="base",
        algorithm="GREEN",
        lighting="dim",
        status="ok",
        ground_truth_bpm=90,
        predicted_bpm=91,
        snr_db=3,
    )
    result = strata([row], {"MMPD": ["motion", "skin_tone", "lighting"]})
    assert len(result) == 1 and result[0]["value"] == "dim" and result[0]["mae_bpm"] == 1


def test_matrix_locks_split_and_only_resolves_tuning_dirs(tmp_path):
    cfg = read_config(runner.CONFIGS / "ubfc_rppg.yaml", data_root=tmp_path)
    matrix = yaml.safe_load((runner.CONFIGS / "ablation_matrix.yaml").read_text())
    cases = runner.resolve_cases(matrix, cfg)
    assert cases["gate_after"]["quality_gate"]["max_pitch_deg"] == 28
    assert cases["gate_before"]["quality_gate"]["max_pitch_deg"] == 20
    assert cases["gate_after"]["min_roi_snr_db"] == -1
    assert runner.tuning_records(cfg) == []
    (tmp_path / "subject1").mkdir()
    (tmp_path / "subject49").mkdir()
    assert [r.subject for r in runner.tuning_records(cfg)] == [1]
    for bad in (dict(cfg, split="test"), dict(cfg, subjects={"tuning": [49], "test": "remaining"})):
        with pytest.raises(ValueError):
            runner.tuning_records(bad)
    with pytest.raises(ValueError):
        runner.resolve_cases(dict(matrix, split="test"), cfg)


def test_missing_optional_datasets_skip_without_outputs(tmp_path, monkeypatch, capsys):
    (tmp_path / "PURE").mkdir()
    assert runner.skipped_datasets(tmp_path) == [
        "SKIP PURE (missing or empty)",
        "SKIP MMPD (missing or empty)",
    ]
    monkeypatch.setattr(runner, "tuning_records", lambda cfg: [])
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    assert (
        runner.run(runner.CONFIGS / "ablation_matrix.yaml", archive=tmp_path / "experiments")
        is None
    )
    assert "SKIP UBFC-rPPG" in capsys.readouterr().out
    assert not (tmp_path / "experiments").exists()


def test_sensitivity_keeps_original_windows_and_separates_flags(scorer):
    recording = trace(900)
    recording.hr[:5] = 1.0
    rows = score_record(RECORD, recording, ["POS"], WINDOW, scorer)
    rows[1]["max_frame_gap_s"] = 0.7
    rows[2]["context_samples"] = 20
    diagnostics = sensitivity({"baseline.POS": rows})
    assert [x["n_scored"] for x in diagnostics] == [6, 5, 4, 3]
    assert len(rows) == 6 and all(r["status"] == "ok" for r in rows)


def test_invalid_hr_row_does_not_substitute_bvp(scorer):
    s = trace()
    s.hr[:] = 0.0
    rows = score_record(RECORD, s, ["POS"], WINDOW, scorer)
    assert metrics(rows)["toolbox_fft_n_windows"] == 2
    assert metrics(rows)["welch_hr_n_windows"] == 0
    assert all(r["welch_hr_status"] == "invalid_device_hr" for r in rows)
