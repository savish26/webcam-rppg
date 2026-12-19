import pytest

from benchmark.dl.gate_audit import PHASE4, verify
from benchmark.dl.protocol import require_tuning


@pytest.mark.parametrize("subject", [0, 2, 6, 7, 12, True, "1", 1.0, None])
def test_tuning_guard(subject):
    with pytest.raises(ValueError, match="Forbidden"):
        require_tuning(subject)


@pytest.mark.skipif(not PHASE4.is_dir(), reason="Local tuning evidence required")
def test_phase4_frame_and_window_invariance():
    result = verify()
    assert result["checked_frames"] > 0
    assert result["checked_windows"] == 145 and not result["decision_mismatches"]
    assert {k: v["n"] for k, v in result["coverage"].items()} == {
        "GREEN": 22,
        "CHROM": 22,
        "POS": 23,
        "OMIT": 23,
        "LGI": 23,
    }
    assert {round(v["pct"], 1) for v in result["coverage"].values()} == {75.9, 79.3}


def test_gate_limits_and_unweighted_subjects():
    from benchmark.dl.hardening import LIMITS, compare
    from benchmark.dl.protocol import SUBJECTS

    rows = [
        dict(subject=s, seconds=d, before_bpm=80, after_bpm=81 if s in (1, 3) else 80, gt=80)
        for s in SUBJECTS
        for d in (10, 20)
    ]
    rows.append(rows[0].copy())
    assert all(s["passed"] for s in compare(rows, LIMITS).values())
    rows[1]["after_bpm"] += 0.01
    assert not compare(rows, LIMITS)["20"]["passed"]
    rows[3]["after_bpm"] = 80
    assert not compare(rows, LIMITS)["20"]["passed"]


def test_interval_causes_distinguish_supported_snr():
    import numpy as np

    from benchmark.phase5.evaluation import rejection_details

    t = np.arange(100) / 30
    valid = np.ones(100, bool)
    data = np.ones((100, 3, 3))
    codes = ["head_pose_pitch,motion"] * 50 + [""] * 50
    label = "frame_support_or_snr"
    assert rejection_details(label, t, t, valid, data, None)["check"] == "low_snr"
    valid[:50] = False
    info = rejection_details(label, t, t, valid, data, codes)
    assert info["check"] == "temporal_frame_support"
    assert info["frame_counts"] == {"head_pose_pitch": 50, "motion": 50}


def test_subsample_original_clock_and_jitter():
    import numpy as np

    from benchmark.dl.stress import jitter, subsample

    t = np.arange(600) / 30
    for rate in (15, 20, 25):
        ids = subsample(t, rate)
        targets = np.arange(rate * 20) / rate
        assert np.all(np.diff(ids) > 0)
        np.testing.assert_allclose(abs(t[ids] - targets), abs(t[:, None] - targets).min(axis=0))
    shifted = jitter(t, np.random.default_rng(3))
    assert np.all(np.diff(shifted) > 0)
    assert shifted[-1] == pytest.approx(t[-1])
    assert not np.array_equal(shifted, t)


def test_arrival_noise_and_gap_sweep():
    import numpy as np

    from benchmark.dl.stress import GAPS, SEEDS, gap_indices, jitter

    t = np.arange(501) / 50
    for seed in SEEDS:
        ts = jitter(t, np.random.default_rng(seed))
        assert ts[0] == t[0] and ts[-1] == t[-1] and np.max(abs(ts - t)) <= 0.006
        assert np.all(np.diff(ts) > 0)
    for target in GAPS:
        ids, span = gap_indices(t, target)
        assert ids[0] == 0 and ids[-1] == len(t) - 1
        assert max(np.diff(t[ids])) == pytest.approx(span)
        assert target - 0.021 < span <= target + 1e-12


def test_provenance_refuses_wrong_revision():
    from benchmark.dl.source import provenance

    with pytest.raises(RuntimeError, match="commit"):
        provenance("not-the-expected-commit")
