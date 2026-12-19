"""Synthetic Phase 6 protocol checks. No camera, retired data or user study required."""

import json

import numpy as np
import pytest

from benchmark import phase6_validate as v

HEADER = "timestamp_sec,ppg_or_ecg_value,signal_type\n"


def take(folder, i, *, trial="ordinary", roll=0):
    path = folder / f"take-{i}-{trial}-{roll}"
    path.mkdir()
    m = json.loads(v.PROTOCOL.read_text(encoding="utf-8").split("```json")[1].split("```")[0])
    m.update(
        subject_id=f"test-{i}",
        split="synthetic",
        trial=trial,
        roll_angle=roll,
        skin_tone_stratum=("light", "medium", "dark")[i % 3],
    )
    (path / "session.json").write_text(json.dumps(m), encoding="utf-8")
    t = np.arange(600) / 30
    t[1:-1] += np.random.default_rng(i).uniform(-0.002, 0.002, len(t) - 2)
    f = 1.2 + i * 0.08
    wave = np.sin(2 * np.pi * t * f)
    rgb = np.array([158.0, 117.0, 85.0]) + wave[:, None] * [0.5, 2.0, 0.25]
    valid = np.full(len(t), roll <= 20)
    code = np.where(valid, "", "head_pose_roll")
    np.savez(
        path / "frames.npz",
        t=t,
        regions=np.repeat(rgb[:, None, :], 3, axis=1),
        roll_deg=np.full(len(t), roll),
        valid=valid,
        primary_reason=code,
        all_reasons=code,
        crops=np.zeros((len(t), 72, 72, 3), np.uint8),
        seen=np.ones(len(t), bool),
    )
    rt = np.arange(1001) / 50
    (path / "reference.csv").write_text(
        HEADER + "".join(f"{s},{np.sin(2 * np.pi * s * f)},ppg\n" for s in rt), encoding="utf-8"
    )
    return path


def test_multisubject_csv_to_report(tmp_path, monkeypatch, capsys):
    sessions = [take(tmp_path, i) for i in range(4)]
    monkeypatch.setattr(v, "OUTPUT", tmp_path)
    v.main(list(map(str, sessions)))
    (summary,) = tmp_path.glob("*_phase6_validate/summary.json")
    result = json.loads(summary.read_bytes())
    assert len(result["git_commit"]) == 40
    assert result["config"]["draws"] == 10000 and result["config"]["seed"] == 62026
    assert "coverage_pct" in capsys.readouterr().out
    for sec, n in ((10, 8), (20, 4)):
        row = result["summary"][f"ordinary_{sec}"]
        assert row["split"] == "synthetic" and row["n"] == row["N"] == 4
        assert row["coverage_pct"] == 100 and row["windows"] == n
        assert set(row["mae"]) == set(v.METHODS)
        assert max(row["mae"].values()) < 1.0
        assert row["recommendation"] == "POS"
        assert all("holm_p" in entry for entry in row["tests"].values())


@pytest.mark.parametrize(
    "content",
    [
        "timestamp_sec,hr\n0,72\n1,73\n",
        HEADER,
        HEADER + "0,72,ppg\n1,71,ppg\n",
        HEADER + "0,80,hr\n0.01,70,hr\n",
        HEADER + "0,1,ppg\n0.01,1,ppg\n",
        HEADER + "0,nan,ecg\n0.01,1,ecg\n",
        HEADER + "0,1,ppg\n0,2,ppg\n",
        HEADER + "0,1,ppg\n0.01,2,ecg\n",
    ],
)
def test_reject_display_hr_and_malformed_waveforms(tmp_path, content):
    f = tmp_path / "reference.csv"
    f.write_text(content)
    with pytest.raises(ValueError):
        v.read_reference(f)


def test_raw_ecg_inclusive_rate_and_empty_support(tmp_path):
    path = take(tmp_path, 0)
    f = path / "reference.csv"
    f.write_text(HEADER + "0,1,ecg\n0.04,2,ecg\n")
    assert v.read_reference(f)[2] == "ecg"
    vrow = v.evaluate([path])["summary"]["ordinary_10"]
    assert vrow["n"] == 0 and vrow["N"] == 1 and vrow["coverage_pct"] == 0
    assert vrow["exclusions"] == {"reference_support": 2}


def test_holm_exact_limits_and_paired_bootstrap():
    assert v.holm({"CHROM": 0.01, "OMIT": 0.015}) == {"CHROM": 0.02, "OMIT": 0.02}
    assert v.holm({"CHROM": 0.04, "OMIT": 0.9}) == {"CHROM": 0.08, "OMIT": 0.9}
    assert v.passes(0.35, 1, [-0.5, -0.001], 0.049)
    assert not v.passes(0.35, 1, [-0.5, 0], 0.049)
    assert not v.passes(0.35, 1, [-0.5, -0.001], 0.05)
    assert not v.passes(0.49, 2, [-0.5, -0.001], 0.01)
    errors = np.tile([2.0, 1.5, 1.75], (20, 1))
    tests, winner = v.compare(errors, True)
    assert winner == "CHROM"
    assert tests["CHROM"]["ci_candidate_minus_pos"] == [-0.5, -0.5]
    # Distinct nonzero ranks give two extreme sign assignments among 2**20.
    # SciPy may choose its normal approximation when the magnitudes tie.
    untied = errors.copy()
    untied[:, 1:] -= np.arange(20)[:, None] / 1000
    assert v.compare(untied, True)[0]["CHROM"]["holm_p"] == pytest.approx(4 / 2**20)
    assert not tests["OMIT"]["qualifies"]
    assert v.compare(errors[:19], True)[1] == "POS"
    assert v.compare(errors, False)[1] == "POS"
    errors[:, 2] = 1.0
    assert v.compare(errors, True)[1] == "OMIT"


def test_promotion_requires_primary_evaluation_and_all_strata():
    takes = [
        dict(
            subject_id=str(i),
            skin_tone_stratum=("light", "medium", "dark")[i % 3],
            split="evaluation",
        )
        for i in range(20)
    ]
    rows = [
        dict(subject=str(i), seconds=sec, scores=dict(POS=74, CHROM=73, OMIT=74), reference=72)
        for i in range(20)
        for sec in (10, 20)
    ]

    def recommendation(sec):
        return v.summarize(rows, takes, sec, primary=True)["recommendation"]

    assert recommendation(10) == "CHROM" and recommendation(20) == "POS"
    for m in takes:
        m["split"] = "synthetic"
    assert recommendation(10) == "POS"
    for m in takes:
        m.update(split="evaluation", skin_tone_stratum="medium")
    assert recommendation(10) == "POS"


def test_roll_audit_separate_shadow_and_coverage(tmp_path):
    paths = [take(tmp_path, 0, trial="roll", roll=angle) for angle in v.ROLL]
    report = v.evaluate(paths)
    assert report["takes"][-1]["frame_audit"][0]["all_reasons"] == ["head_pose_roll"]
    summary = report["summary"]
    assert summary["roll_10_roll_angle_20"]["windows"] == 2
    assert summary["roll_10_roll_angle_25"]["roll_only_frames"] == 600
    assert summary["roll_10_roll_angle_25"]["windows"] == 0
    assert summary["roll_10_roll_angle_25_ungated"]["windows"] == 2


def test_optional_neural_refusal_keeps_classical_denominator(tmp_path):
    class Scanner:
        def analyze_crops(self, crops, seen, t, *, seconds, start_sec):
            assert len(crops) == len(t) == len(seen)
            return v.onnx_rppg.ScanResult("refused", code="low_fps")

    result = v.evaluate([take(tmp_path, 1)], Scanner())["summary"]
    assert result["ordinary_10"]["windows"] == 2
    assert result["ordinary_10_neural_pairs"]["windows"] == 0


def test_unsynchronized_mixed_and_duplicate_rejected(tmp_path):
    a, b = take(tmp_path, 0), take(tmp_path, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        v.evaluate([a, a])
    path = b / "session.json"
    data = json.loads(path.read_bytes())
    data["split"] = "evaluation"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="splits"):
        v.evaluate([a, b])
    (a / "reference.csv").write_text(HEADER + "50,1,ecg\n50.02,2,ecg\n")
    with pytest.raises(ValueError, match="overlap"):
        v.evaluate([a])
