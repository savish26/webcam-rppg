"""Protocol checks with generated signals and disposable archives only."""

import csv
import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from benchmark import run_phase5_heldout as runner
from benchmark.phase5 import models, seal, signals
from benchmark.phase5.evaluation import evaluate, fill_crops, neural_wave, verify_coverage
from benchmark.phase5.statistics import (
    DRAWS,
    PRIMARY,
    SEED,
    aggregate,
    agreement,
    paired_ci,
    select,
    verdict,
)


@pytest.mark.parametrize("seconds", [10, 20])
@pytest.mark.parametrize("bpm", [72, 110, 89.4, 135])
def test_welch_half_bin_accuracy(seconds, bpm):
    time = np.arange(30 * seconds) / 30
    assert abs(signals.bvp_welch_4096(np.sin(2 * np.pi * time * bpm / 60)) - bpm) <= 0.25


def test_clock_alignment_no_right_lookahead():
    t = np.arange(600) / 30
    ref_t = np.arange(1200) / 60
    t[1::3] += 0.003
    ref_t[1::3] -= 0.002
    result = list(signals.windows(dict(t=t, ref_t=ref_t), 10))
    assert len(result) == 2
    for n, grid, a, b in result:
        assert len(grid) == 300 and grid[0] == n * 10
        assert max(t[a]) < (n + 1) * 10 and max(ref_t[b]) < (n + 1) * 10
        np.testing.assert_allclose(signals.uniform(grid, t[a], 2 * t[a]), 2 * grid)
        np.testing.assert_allclose(signals.uniform(grid, ref_t[b], 2 * ref_t[b]), 2 * grid)
    with pytest.raises(ValueError):
        signals.uniform(t, [1, 1], [2, 3])


@pytest.mark.parametrize("length", [180, 181, 300, 360, 578, 600])
def test_chunk_join_before_reconstruction(length):
    indexes = np.arange(length, dtype=float)
    offsets = []

    def forward(s):
        offsets.append(s.start)
        assert s.stop - s.start == 180
        return 17 + indexes[s] * 3

    raw = models.join_raw(length, 180, forward)
    assert offsets[-1] == length - 180
    np.testing.assert_array_equal(raw, 17 + 3 * indexes)
    model = SimpleNamespace(raw=lambda frames: raw)
    wave = neural_wave(model, None, indexes, indexes)
    np.testing.assert_array_equal(wave, np.cumsum(raw))


@pytest.mark.parametrize("kind", ["uint8", "float32", "constant"])
def test_window_preprocessing_matches_reference_and_preserves_crops(kind):
    rng = np.random.default_rng(601)
    frames = rng.integers(0, 256, (181, 8, 8, 3), dtype=np.uint8)
    if kind == "float32":
        frames = frames.astype(np.float32) / 255
    if kind == "constant":
        frames.fill(0)
    original = frames.copy()
    rgb = np.asarray(frames, dtype=np.float32)
    appearance = (rgb - rgb.mean()) / max(float(rgb.std()), 1e-7)
    delta = np.diff(rgb, axis=0) / (rgb[1:] + rgb[:-1] + 1e-7)
    delta /= max(float(delta.std()), 1e-7)
    motion = np.pad(delta, ((0, 1), (0, 0), (0, 0), (0, 0)))
    expected = np.concatenate((motion, appearance), axis=-1)
    for name, reference in (("TS-CAN", expected), ("EfficientPhys", appearance)):
        result = models.prepare(name, frames)
        assert result.dtype == reference.dtype and result.shape == reference.shape
        assert result.tobytes() == reference.tobytes()
        assert not np.shares_memory(result, frames)
        np.testing.assert_array_equal(frames, original)


def test_preprocessing_and_in_window_repair():
    x = np.arange(48).reshape(4, 2, 2, 3)
    out = models.prepare("TS-CAN", x)
    np.testing.assert_allclose(out[..., 3:], models.prepare("EfficientPhys", x))
    assert np.all(out[-1, ..., :3] == 0)
    np.testing.assert_array_equal(fill_crops(x, np.array([0, 1, 0, 1], bool)), x[[1, 1, 1, 3]])
    assert fill_crops(x, np.zeros(4, bool)) is None


@pytest.mark.parametrize("training", ["UBFC-rPPG", None, "unknown"])
def test_unknown_training_rejected_before_loading(training):
    info = json.loads(models.MANIFEST.read_text())[0]
    if training is None:
        del info["training_dataset"]
    else:
        info["training_dataset"] = training
    with pytest.raises(ValueError, match="provenance"):
        models.validate(info)


def test_model_substitution_rejected():
    entry = json.loads(models.MANIFEST.read_text())[0]
    with pytest.raises(ValueError, match="allowlisted"):
        models.validate({**entry, "filename": "substitute.pth"})
    with pytest.raises(ValueError, match="provenance"):
        models.validate({**entry, "validation_dataset": "UBFC-rPPG"})


def test_attempt_guards(tmp_path):
    ids = list(range(1, 35))
    output = tmp_path / "run"
    output.mkdir()
    one = dict(git_commit="a", scripts={"a": "v1"}, weights={"a": "w"})
    two = dict(git_commit="b", scripts={"a": "v2"}, weights={"a": "w"})
    with seal.exclusive(tmp_path):
        with pytest.raises(ValueError):
            seal.begin(tmp_path, one, "no earlier crash")
        first = seal.begin(tmp_path, one)
        assert seal.read(tmp_path / seal.ATTEMPTS) == first
        assert first["start_utc"] and first["fingerprint"] == one
        seal.begin(tmp_path, one)
        with pytest.raises(RuntimeError, match="same hashes"):
            seal.begin(tmp_path, two)
        with pytest.raises(RuntimeError, match="checkpoints"):
            seal.begin(tmp_path, dict(two, weights={}), "changed weights")
        audit = seal.begin(tmp_path, two, "Approved crash fix")
        assert audit["hash_delta"]["scripts"] == {"before": one["scripts"], "after": two["scripts"]}
        assert audit["architect_override"] == "Approved crash fix"
        log = (tmp_path / seal.ATTEMPTS).read_text().splitlines()
        assert len(log) == 3
        with pytest.raises(RuntimeError, match="Incomplete"):
            seal.complete(tmp_path, ids, ids[:-1], two, output)
        assert not (tmp_path / seal.LOCK).exists()
        seal.complete(tmp_path, ids, ids, two, output)
    with pytest.raises(RuntimeError, match="sealed"):
        seal.begin(tmp_path, two)


def test_dirty_tree_is_rejected(monkeypatch):
    monkeypatch.setattr(seal, "git", lambda *args: " M app/core/dsp.py")
    with pytest.raises(RuntimeError, match="dirty"):
        seal.clean_head()


def row(subject, method, sec, error, gated=False):
    w = dict(
        condition="clean",
        subject=subject,
        seconds=sec,
        method=method,
        ok=True,
        gated=gated,
        window=0,
        start_s=0.0,
    )
    for res in signals.RESOLUTIONS:
        w[res + "_gt"] = 60 + subject
        w[res + "_pred"] = 60 + subject + error
    return w


def test_unweighted_and_paired_bootstrap():
    rows = [row(1, "POS", 20, 1)] * 9 + [row(2, "POS", 20, 9)]
    stats, _ = aggregate(rows)
    assert stats[0][PRIMARY]["mae"] == 5
    assert stats[0][PRIMARY]["pooled_window_mae"] == 1.8
    control = {i: i / 8 for i in range(34)}
    neural = {i: i / 4 for i in reversed(range(34))}
    means = np.random.default_rng(20261218).integers(0, 34, size=(10000, 34)).mean(axis=1) / 8
    assert SEED == 20261218 and DRAWS == 10000
    np.testing.assert_allclose(paired_ci(neural, control), np.quantile(means, [0.025, 0.975]))
    with pytest.raises(ValueError, match="paired"):
        paired_ci(neural, {1: 1})


def test_method_average_gate_reports_exceptions():
    rows = [row(1, m, s, 3 if m == "GREEN" else 0) for m in signals.CLASSICAL for s in (10, 20)]
    for w in rows:
        w["toolbox_fft_pred"] = w["toolbox_fft_gt"]
    gates = agreement(aggregate(rows)[0])
    assert all(
        g["passed"] and g["difference"] == 0.75 and g["individual_differences"]["GREEN"] == 3
        for g in gates.values()
    )
    rows[-1][PRIMARY + "_pred"] += 2
    assert not agreement(aggregate(rows)[0])["20"]["passed"]


def profile(p95, update):
    base = dict(median=p95 / 2, p95=p95)
    timings = dict(
        mp_ms=base,
        model_ms=base,
        full_ms=base,
        clip_s=base,
        update_s=dict(median=update / 2, p95=update),
        trials=[dict(clip_s=3)],
    )
    return {
        "cpu": {
            "10": timings,
            "20": timings,
            "peak_ram_mib": 1,
            "peak_vram_mib": None,
            "checkpoint_mb": 1,
        }
    }


@pytest.mark.parametrize(
    "a,b,expected,tier",
    [((20, 1), (33.3, 0.95), "B", 1), ((35, 1), (66.7, 0.2), "A", 2), ((70, 0.1), (74, 2), "A", 3)],
)
def test_selection(a, b, expected, tier):
    profiles = {"A": profile(*a), "B": profile(*b)}
    rows = [
        dict(row(1, m, 20, i), condition=c)
        for i, m in enumerate(("A", "B", "POS"))
        for c in ("clean", "Q40", "Q15")
    ]
    selection = select(aggregate(rows)[0], profiles)
    assert selection["selected"] == expected and selection["tier"] == tier


def test_tie_breakers():
    profiles = {"A": profile(30, 0.2), "B": profile(20, 0.2)}
    rows = [
        dict(row(1, m, 20, 3), condition=c)
        for m in ("A", "B", "POS")
        for c in ("clean", "Q40", "Q15")
    ]
    assert select(aggregate(rows)[0], profiles)["selected"] == "B"
    rows[2][PRIMARY + "_pred"] -= 1
    assert select(aggregate(rows)[0], profiles)["selected"] == "A"


@pytest.mark.parametrize(
    "pos,net,upper,p95,update,gain,clip,expected",
    [
        (4, 3, -0.1, 33.3, 0.99, 0, 20, "A"),
        (1, 0.7, -0.1, 32, 0.8, 0, 20, "B2"),
        (4, 3, 0, 32, 0.8, 0, 20, "B2"),
        (4, 3, -0.1, 32, 1.0, 0, 20, "B2"),
        (4, 5, 2, 66.7, 1.3, 3, 20, "B1"),
        (4, 4.5, 2, 45, 0.5, 2, 20, "B2"),
        (4, 5.1, 2, 40, 0.5, 4, 20, "C"),
        (4, 4.6, 2, 40, 0.5, 2.9, 20, "C"),
        (4, 1, -1, 80, 0.5, 4, 20, "C"),
        (4, 1, -1, 45, 0.5, 4, 20.1, "C"),
    ],
)
def test_decision(pos, net, upper, p95, update, gain, clip, expected):
    out = verdict(pos, net, [-2, upper], p95, update, gain, {"20": 40.0, "10": clip})
    assert out["verdict"] == expected
    assert out["phase5b_authorized"] == (expected != "C")


def test_evaluation_uses_same_schedule_with_and_without_gate():
    t = np.arange(600) / 30
    pulse = np.sin(2 * np.pi * 1.2 * t)
    rgb = np.array([165, 120, 85]) + pulse[:, None] * [0.1, 1, 0.2]
    data = dict(
        t=t,
        ref_t=t,
        bvp=pulse,
        hr=np.where(t < 0.4, 0, 72),
        regions=np.repeat(rgb[:, None, :], 3, axis=1),
        seen=np.ones(600, bool),
        valid=t >= 1.0,
        crops=pulse,
    )
    model = SimpleNamespace(name="test", raw=lambda x: np.diff(x, prepend=0))
    rows = evaluate(
        SimpleNamespace(subject=1),
        data,
        "clean",
        [model],
        lambda *args, **kwargs: (72, 72, 1, None),
        "test",
    )
    methods = [*signals.CLASSICAL, "test"]
    verify_coverage(rows, [1], methods)
    assert len(rows) == 30
    assert all(r["device_dropouts"] == 12 for r in rows if r["ok"] and r["window"] == 0)
    assert all(not r["ok"] for r in rows if r["gated"] and r["window"] == 0)
    with pytest.raises(ValueError):
        verify_coverage(rows[:-1], [1], methods)


@pytest.mark.parametrize("missing_primary", [False, True])
def test_full_disposable_heldout_run(tmp_path, monkeypatch, missing_primary):
    """Exercise the runner without a dataset, GPU, face tracker or real attempt log."""
    ids = list(range(100, 134))
    records = [SimpleNamespace(subject=i) for i in ids]
    candidate = "test"
    selection = dict(
        selected=candidate,
        tier=1,
        pos_compression_mae=2,
        ranking=[
            dict(model=candidate, tier=1, mae=1, compression_mae=1, cpu_p95_ms=11, update_s=0.2)
        ],
    )
    manifest = dict(
        waiver_status=[{"status": "waived_by_architect"}],
        hardware={},
        profiles={candidate: profile(11, 0.2)},
        allowlist={candidate: {}},
        accuracy_device="cpu",
    )
    identity = {"git_commit": "synthetic"}

    def inspect():
        assert seal.read(tmp_path / seal.ATTEMPTS)["fingerprint"] == identity
        assert not (tmp_path / seal.LOCK).exists()
        return records, dict(test=ids, tuning=[])

    def simulate(rec, *args):
        return [
            dict(
                row(rec.subject, m, s, i + rec.subject / 10, g),
                ok=(not g or rec.subject != 100)
                and not (missing_primary and rec.subject == 133 and s == 20),
            )
            for i, m in enumerate([candidate, *signals.CLASSICAL])
            for s in (20, 10)
            for g in (False, True)
        ]

    def fake_tracks(recs, cpu, acquire, pool, trials):
        for _rec in recs[:5]:
            sample = dict(mp_ms=30, model_ms=70, full_ms=100, clip_s=100, update_s=5)
            trials.append({"20": sample, "10": sample})
        return zip(recs, map(acquire, recs), strict=True)

    patches = dict(
        tracks_with_latency=fake_tracks,
        resource_peaks=lambda d: dict(main_process_peak_ram_mib=1, torch_peak_vram_mib=None),
        ARCHIVE=tmp_path,
        ENV={},
        verify_frozen=lambda o: (manifest, identity),
        verify_selection=lambda m: selection,
        configure=lambda: None,
        hardware=dict,
        heldout_records=inspect,
        Predictor=lambda *a: None,
        ProcessPoolExecutor=lambda **kw: nullcontext(SimpleNamespace(map=map)),
        acquire=lambda rec: None,
        matrix_scorer=lambda: None,
        evaluate=simulate,
        recording=lambda rec, *a: dict(subject=rec.subject),
    )
    for attr, val in patches.items():
        monkeypatch.setattr(runner, attr, val)
    monkeypatch.setattr(seal, "ARCHIVE", tmp_path)
    if missing_primary:
        from benchmark.phase5.evaluation import PrimaryCoverageError

        with pytest.raises(PrimaryCoverageError, match="133"):
            runner.run()
        assert not (tmp_path / seal.LOCK).exists()
        assert not list(tmp_path.glob("*/summary.json"))
        assert not list(tmp_path.glob("*/decision_verdict.json"))
        return
    folder = runner.run()
    summary = seal.read(folder / "summary.json")
    assert summary["heldout_cpu_latency"]["20"]["full_ms"]["p95"] == 100
    assert summary["decision"]["cpu_p95_ms"] == 11
    assert all(r["slower_over_25_pct"] for r in summary["latency_comparison"])
    report = (folder / "report.md").read_text(encoding="utf-8")
    assert "Known Limitations & Disclosures" in report and "non-blind" in report
    assert "Subject 3, 10 s, 30" in report and ">25% slower" in report
    assert len(summary["tests"]) == 16
    assert all(t["n"] == 34 and t["p"] <= t["holm_p"] <= 1 for t in summary["tests"])
    assert all(r["n"] == (33 if r["gated"] else 34) for r in summary["results"])
    assert "Verdict A" in (folder / "report.md").read_text(encoding="utf-8")
    assert seal.read(tmp_path / seal.LOCK)["subjects"] == ids
    with pytest.raises(RuntimeError, match="sealed"):
        runner.run()


@pytest.mark.parametrize("n,expected", [(580, [430]), (530, [360, 380]), (510, [360])])
def test_live_update_uses_fixed_boundaries_and_replaces_old_tail(n, expected, monkeypatch):
    from benchmark.phase5 import profile as runtime

    called = []
    crops = np.arange(n + 30)

    def forward(chunk):
        called.append(int(chunk[0]))
        return chunk

    model = SimpleNamespace(chunk=180, tensor=lambda x: x, infer=forward)
    old = crops[:n].copy()
    old[n // 180 * 180 :] = -1000

    def verify(grid, t, x):
        np.testing.assert_array_equal(x, np.cumsum(crops[30:]))
        assert len(grid) == 600
        return grid

    monkeypatch.setattr(runtime, "uniform", verify)
    monkeypatch.setattr(runtime, "bvp_welch_4096", lambda x: 72)
    assert runtime.refresh(model, crops, crops / 30, old, 20) == 72
    assert called == expected


def test_missing_models_skip_and_empty_stops(tmp_path, monkeypatch):
    file = tmp_path / "allowlist.json"
    monkeypatch.setattr(models, "MANIFEST", file)
    file.write_text("[]")
    with pytest.raises(RuntimeError, match="Architect"):
        models.allowlist()
    file.write_text(json.dumps([dict(name="TS-CAN")]))
    monkeypatch.setattr(models, "validate", lambda e: None)
    allowed = models.allowlist()
    assert list(allowed) == ["TS-CAN"]
    assert any("EfficientPhys" in s for s in models.skipped_models(allowed))


@pytest.mark.parametrize("seconds", [10, 20])
def test_matched_implementation_against_original_source(seconds):
    from threadpoolctl import threadpool_limits

    from benchmark.phase5.diagnostics import matched_welch
    from benchmark.setup_toolbox import load_scorer

    t = np.arange(seconds * 30) / 30
    x = np.sin(2 * np.pi * 0.63 * t) + np.sin(2 * np.pi * 1.4 * t) * 0.25
    y = np.sin(2 * np.pi * 3.15 * t) + np.sin(2 * np.pi * 1.2 * t) * 0.36
    with threadpool_limits(limits=1):
        a, b, _, _ = load_scorer()(x, y, fs=30, diff_flag=False, use_bandpass=True, hr_method="FFT")
        assert matched_welch(x) == b and matched_welch(y) == a
        assert b < 42 and a > 180
        assert 42 <= signals.bvp_welch_4096(x) <= 180
        assert 42 <= signals.bvp_welch_4096(y) <= 180


def test_spectral_evidence_requires_distinct_local_maxima():
    from benchmark.phase5.diagnostics import nearby_pair

    t = np.arange(600) / 30
    x = np.sin(2 * np.pi * t) + np.sin(3 * np.pi * t)
    assert nearby_pair(x, "hann", (60, 90), 1)
    assert nearby_pair(x, "hann", (60, 60.1), 1) is None


def test_tuning_limits_trip_independently():
    from benchmark.phase5.diagnostics import check_gates
    from benchmark.run_phase5_tuning import protocol

    limits = protocol()["gate_limits"]
    rows = [row(i, m, s, 2) for s in (10, 20) for m in signals.CLASSICAL for i in range(10)]
    stats = aggregate(rows)[0]
    refs = [
        dict(seconds=s, gap=0, two_peaks=True, matched=70, toolbox=70)
        for s in (20, 10)
        for _ in range(10)
    ]

    def gate():
        return check_gates(stats, dict(reference_windows=refs), limits)["20"]

    refs[0]["gap"] = 5
    assert gate()["passed"]
    refs[1]["gap"] = 5
    assert not gate()["checks"]["fraction"]
    refs[1]["gap"] = 0
    refs[0]["two_peaks"] = False
    assert not gate()["checks"]["two_peaks"]
    refs[0]["two_peaks"] = True
    stats[4][PRIMARY]["pooled_window_mae"] += 1.1
    assert not gate()["checks"]["pooled_each"]


def test_failed_manifest_blocks_access_before_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(seal, "clean_head", lambda: "example")
    monkeypatch.setattr(seal, "FROZEN", tmp_path / "manifest.json")
    seal.save(seal.FROZEN, dict(heldout_permitted=False))
    with pytest.raises(RuntimeError, match="blocked"):
        seal.verify_frozen()
    assert not (tmp_path / seal.ATTEMPTS).exists()


def test_latency_drift_boundary():
    frozen = profile(20, 0.4)["cpu"]
    observed = profile(25, 0.5)["cpu"]
    assert not any(r["slower_over_25_pct"] for r in runner.compare_p95(frozen, observed))
    observed["20"]["update_s"]["p95"] = 0.501
    assert all(
        r["slower_over_25_pct"] == (r["layer"] == "update_s")
        for r in runner.compare_p95(frozen, observed)
    )


@pytest.mark.parametrize("change", ["subject", "window", "extra", "aggregate", "count", "matched"])
@pytest.mark.skipif(not seal.FROZEN.is_file(), reason="Requires the private study archive")
def test_waiver_scope_rejects_additional_failures(change):
    from benchmark.phase5.waiver import verify_scope

    manifest = seal.read(seal.FROZEN)
    gates = manifest["gate"]
    audit = seal.read(seal.ARCHIVE / manifest["tuning_run"] / "peak_audit.json")
    verify_scope(gates, audit)
    row = next(r for r in audit["reference_windows"] if r["gap"] > 3.5 and not r["two_peaks"])
    if change == "subject":
        row["subject"] = 4
    elif change == "window":
        row["start_s"] = 20
    elif change == "extra":
        audit["reference_windows"].append(dict(row, subject=8))
    elif change == "aggregate":
        gates["20"]["checks"]["aggregate"] = False
    elif change == "count":
        gates["20"]["row1_outliers"] += 1
    else:
        audit["matched_predictions"] -= 1
    with pytest.raises(RuntimeError, match="scope"):
        verify_scope(gates, audit)


@pytest.mark.parametrize("key", ["record", "selection", "rule", "hash", "status"])
@pytest.mark.skipif(not seal.FROZEN.is_file(), reason="Requires the private study archive")
def test_waiver_refreeze_is_bound_to_prior_evidence(key):
    from benchmark.phase5.waiver import verify_authorization

    m = seal.read(seal.FROZEN)
    receipt = seal.read(seal.ARCHIVE / m["tuning_run"] / "freeze_receipt.json")
    verify_authorization(m, receipt)
    assert runner.verify_selection(m)["selected"] == "EfficientPhys"
    if key == "record":
        m["waivers"] += " "
    elif key == "selection":
        m["selection"]["selected"] = "TS-CAN"
    elif key == "rule":
        m["settings"]["rules"]["mid_floor"] += 0.01
    elif key == "hash":
        m["hashes"]["scripts"]["benchmark/phase5/signals.py"] = "changed"
    else:
        m["waiver_status"][1]["subject"] = 4
    with pytest.raises(RuntimeError):
        verify_authorization(m, receipt)


def missing_roi_data(cut):
    # Last interval has 234 real observations and retains both endpoints of the clock.
    t = np.r_[np.arange(1500) / 30, np.linspace(50, 60 - 1 / 30, 234)]
    wave = np.sin(2 * np.pi * 1.2 * t)
    rgb = np.array([165, 120, 85]) + wave[:, None] * [0.1, 1, 0.2]
    regions = np.repeat(rgb[:, None, :], 3, axis=1)
    regions[t >= cut] = np.nan
    return dict(
        t=t,
        ref_t=t,
        bvp=wave,
        hr=np.full(len(t), 72),
        regions=regions,
        seen=np.ones(len(t), bool),
        valid=t < cut,
        crops=wave,
    )


def missing_roi_run(cut):
    rec = SimpleNamespace(subject=27)
    model = SimpleNamespace(name="EfficientPhys", raw=lambda x: np.diff(x, prepend=0))
    return evaluate(
        rec, missing_roi_data(cut), "clean", [model], lambda *a, **kw: (72, 72, 1, None), "test"
    )


@pytest.mark.parametrize("cut", [50, 40])
def test_missing_roi_paired_coverage_and_csv(tmp_path, cut):
    from benchmark.phase5.evaluation import UNSUPPORTED
    from benchmark.phase5.report import publish, unsupported_audit

    rows = missing_roi_run(cut)
    methods = [*signals.CLASSICAL, "EfficientPhys"]
    verify_coverage(rows, [27], methods)
    audit = unsupported_audit(tmp_path, rows)
    stats, persons = publish(tmp_path, rows, [])
    assert len(audit) == (1 if cut == 50 else 3)
    with (tmp_path / "unsupported_windows.csv").open(encoding="utf-8") as f:
        last = list(csv.DictReader(f))[-1]
    assert last["subject_id"] == "27" and last["duration_sec"] == "10"
    assert float(last["window_start_s"]) == 50 and float(last["window_end_s"]) == 60
    assert last["tracked_frames"] == last["total_frames"] == "234"
    assert last["neural_crop_available"] == "True"
    assert last["classical_error"].endswith("NoSignalError: No supported regions")
    assert json.loads(last["valid_roi_samples_by_region"]) == dict(
        forehead=0, left_cheek=0, right_cheek=0
    )
    missing = [r for r in rows if r["reason"] == UNSUPPORTED]
    assert len(missing) == 10 * len(audit)
    assert all(not r["ok"] and PRIMARY + "_pred" not in r for r in missing)
    for v in stats:
        if v["gated"]:
            continue
        n = 60 // v["seconds"]
        scored = n - sum(w["duration_sec"] == v["seconds"] for w in audit)
        assert v["n"] == 1 and v["n_scored"] == scored and v["n_total"] == n
        expected = 100 if v["method"] == "EfficientPhys" else 100 * scored / n
        assert v["extraction_coverage_pct"] == pytest.approx(expected)
        assert all(
            p["windows"] == scored
            for p in persons
            if not p["gated"] and p["seconds"] == v["seconds"]
        )
    missing[-1]["reason"] = "low_snr"
    with pytest.raises(ValueError, match="every method"):
        verify_coverage(rows, [27], methods)


def test_no_primary_remains_hard_stop():
    from benchmark.phase5.evaluation import PrimaryCoverageError

    with pytest.raises(PrimaryCoverageError, match="27"):
        missing_roi_run(0)


def test_other_signal_errors_are_not_hidden(monkeypatch):
    from app.core.dsp import NoSignalError
    from benchmark.phase5 import evaluation

    def unrelated(*args):
        raise NoSignalError("unrelated")

    monkeypatch.setattr(evaluation, "classical", unrelated)
    with pytest.raises(NoSignalError, match="unrelated"):
        missing_roi_run(50)


@pytest.mark.skipif(not seal.FROZEN.is_file(), reason="Requires the private study archive")
def test_recovery_attempt_records_refreeze_delta(tmp_path, monkeypatch):
    from benchmark.phase5.waiver import (
        CRASH_COMMIT,
        CRASH_FREEZE,
        RECOVERY_REASON,
        prior_freeze,
        verify_recovery,
    )

    m = seal.read(seal.FROZEN)
    old = dict(git_commit=CRASH_COMMIT, protocol_sha256=CRASH_FREEZE, **prior_freeze()["hashes"])
    new = dict(git_commit="fix", protocol_sha256=models.sha(seal.FROZEN), **m["hashes"])
    seal.begin(tmp_path, old)
    monkeypatch.setattr(seal, "ARCHIVE", tmp_path)
    with pytest.raises(RuntimeError, match="required"):
        seal.begin(tmp_path, new)
    with pytest.raises(RuntimeError, match="required"):
        seal.begin(tmp_path, new, "unrelated")
    event = seal.begin(tmp_path, new, RECOVERY_REASON)
    assert set(event["hash_delta"]) == {"scripts", "git_commit", "protocol_sha256"}
    assert event["architect_override"] == RECOVERY_REASON
    verify_recovery(m)
    m["bugfix_overrides"][0] += "!"
    with pytest.raises(RuntimeError, match="authorization"):
        verify_recovery(m)
