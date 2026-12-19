"""Tuning-only validation. Freeze on a clean evaluator commit before any held-out work."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.phase5.diagnostics import Audit, check_gates
from benchmark.phase5.evaluation import evaluate, recording, verify_coverage
from benchmark.phase5.models import Predictor, allowlist, sha, skipped_models
from benchmark.phase5.preflight import hashes as profile_hashes
from benchmark.phase5.profile import ENV, configure, hardware
from benchmark.phase5.report import publish, render
from benchmark.phase5.seal import (
    ARCHIVE,
    ATTEMPTS,
    FROZEN,
    clean_head,
    directory,
    hashes,
    read,
    save,
    unlocked,
)
from benchmark.phase5.signals import CLASSICAL, SNR_LIMIT
from benchmark.phase5.statistics import DRAWS, RULE, SEED, select
from benchmark.phase5.tracks import (
    CONDITIONS,
    CONFIGS,
    PADDING,
    QUALITY,
    ROOT,
    SIZE,
    records,
    tuning_path,
    warm_all,
)
from benchmark.run_ablations import TUNING, skipped_datasets
from benchmark.setup_toolbox import REVISION, matrix_scorer


def protocol():
    return dict(
        dataset="UBFC-rPPG DATASET_2",
        tuning_subjects=list(TUNING),
        heldout="all remaining 34 distinct subjects",
        duration_s=[20, 10],
        windows="complete nonoverlapping intervals from common start, half-open, no tail clips",
        face="one causal MediaPipe VIDEO track per recording shared by all methods",
        crop=dict(padding=PADDING, pixels=SIZE, square=True, border="replicate", resize="area"),
        inputs="RGB window z-score. TS-CAN prepends relative differences divided by window SD "
        "and zero-padded at end. EfficientPhys repeats final input per chunk.",
        chunks="180 native frames. Backward-align final chunk, discard overlap prefix, "
        "concatenate unscaled raw outputs, cumsum once per window.",
        gate=dict(
            **asdict(QUALITY),
            min_roi_snr_db=SNR_LIMIT,
            max_gap_s=0.5,
            neural="nearest accepted in-window crop for rejected frames, then optical SNR",
            optical="Phase 4 masked dynamic fusion, strongest ROI fallback ungated",
        ),
        classical=list(CLASSICAL),
        conditions=CONDITIONS,
        resampling="recorded timestamps, linear 30 Hz within each window, endpoint holds",
        psd=dict(
            fs=30.0,
            window="hann",
            nperseg="full window",
            nfft=4096,
            noverlap=0,
            peak_search_hz=[0.7, 3.0],
            filter="linear detrend then fourth-order 0.70 to 3 Hz sosfiltfilt once on both",
            target="row 1 BVP",
            toolbox="raw reconstructed wave to pinned native FFT",
            device="row 2 mean without censoring, flag outside [40,200]",
        ),
        bootstrap=dict(
            seed=SEED, samples=DRAWS, unit="paired subject MAE", interval="percentile 95%"
        ),
        primary="20s ungated bvp_welch_4096 unweighted mean of subject MAEs",
        metric_gate="four-method mean gap <=1 BPM per duration, each pooled 20s gap <=1 BPM",
        gate_limits=read(CONFIGS / "phase5_gate.json"),
        matched_check=dict(
            detrend="smoothness priors lambda=100",
            filter="order 1 filtfilt",
            window="boxcar",
            nfft="next power of two",
            band_hz=[0.6, 3.3],
            exact=True,
        ),
        outlier_evidence="distinct local maxima in same 32768-point PSD with intervening valley, "
        "each within half a native bin of a selected peak",
        update="30 new frames, reuse complete fixed-grid chunks only, recompute trailing chunk",
        heldout_timing="descriptive only, first five subjects, CPU, both durations",
        latency="Tuning only, 20s CPU p95 for full ms/frame and 30-frame update in seconds",
        tiers="1 live limits, 2 scan p95, 3 remaining. Rank by tuning MAE, then mean Q40/Q15 MAE, "
        "then CPU p95, then original allowlist order for exact ties.",
        rules=RULE,
        toolbox_revision=REVISION,
    )


def run(profile_path):
    from importlib.metadata import distributions

    import numpy as np
    from threadpoolctl import threadpool_limits

    unlocked(ARCHIVE)
    if FROZEN.exists() or (ARCHIVE / ATTEMPTS).exists():
        raise RuntimeError("Selection cannot change after freeze or any attempt")
    head = clean_head()
    os.environ.update(ENV)
    configure()
    system = hardware()
    profile = read(profile_path)
    if profile["hashes"] != profile_hashes() or profile["hardware"] != system:
        raise RuntimeError("Profile sources or hardware differ")
    entries = allowlist()
    if entries != profile["checkpoints"] or set(entries) != set(profile["profiles"]):
        raise RuntimeError("Missing profiled model")
    for devices in profile["profiles"].values():
        for device in ("cpu", "cuda") if system["cuda_available"] else ("cpu",):
            for s in ("10", "20"):
                if len(devices[device][s]["trials"]) != profile["trials"]:
                    raise RuntimeError("Missing profile trials")
    device = "cuda" if system["cuda_available"] else "cpu"
    config = dict(
        git_commit=head,
        git_commit_role="pre-freeze evaluator, runtime checked by file digests",
        hashes=hashes(),
        allowlist=entries,
        settings=protocol(),
        hardware=system,
        packages={d.name: d.version for d in sorted(distributions(), key=lambda d: d.name)},
        accuracy_device=device,
    )
    run_dir = directory("phase5a_tuning")
    print(run_dir, flush=True)
    save(run_dir / "config.json", config)
    messages = skipped_datasets(ROOT / "benchmark/data")
    messages.extend(skipped_models(entries))
    for msg in messages:
        print(msg)
    warm_all()
    models = [Predictor(e, device) for e in entries.values()]
    audit = Audit()
    rows = []
    sources = []
    with threadpool_limits(limits=1, user_api="blas"):
        scorer = matrix_scorer()
        for condition in CONDITIONS:
            for rec in records():
                with np.load(tuning_path(rec, condition), allow_pickle=False) as file:
                    data = dict(file)
                sources.append(recording(rec, data, condition))
                rows.extend(evaluate(rec, data, condition, models, scorer, "tuning", audit))
                print("Tuning", condition, rec.subject, flush=True)
    verify_coverage(rows, TUNING, [*CLASSICAL, *entries])
    results, _ = publish(run_dir, rows, sources)
    peaks = audit.summary()
    audit.plot(run_dir / "row1_outliers.png")
    if peaks["matched_predictions"] != sum(w["ok"] for w in rows):
        raise RuntimeError("Incomplete matched-settings verification")
    save(run_dir / "peak_audit.json", peaks)
    gate = check_gates(results, peaks, config["settings"]["gate_limits"])
    print("Agreement", gate)
    save(run_dir / "gate.json", gate)
    passed = all(v["passed"] for v in gate.values())
    if len(results) != 64 or any(r["n"] != 8 for r in results if not r["gated"]):
        raise RuntimeError("Incomplete tuning matrix")
    chosen = select(results, profile["profiles"])
    print("Selection", chosen)
    summary = dict(
        git_commit=head,
        split="tuning",
        heldout_permitted=passed,
        subjects=list(TUNING),
        skipped=messages,
        results=results,
        gate=gate,
        selection=chosen,
        profiles=profile["profiles"],
    )
    render(run_dir, summary)
    if head != clean_head() or hashes() != config["hashes"]:
        raise RuntimeError("Evaluator changed while tuning")
    evidence = {p.relative_to(ROOT).as_posix(): sha(p) for p in [*run_dir.iterdir(), profile_path]}
    save(
        FROZEN,
        dict(
            **config,
            heldout_permitted=passed,
            selection=chosen,
            gate=gate,
            evidence=evidence,
            profiles=profile["profiles"],
            tuning_run=run_dir.name,
        ),
    )
    save(
        run_dir / "freeze_receipt.json", dict(protocol_sha256=sha(FROZEN), heldout_permitted=passed)
    )
    print("Frozen", FROZEN, "heldout_permitted", passed)
    if not passed:
        raise SystemExit("STOP for Architect review: failed tuning gate. Held-out access denied.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    run(parser.parse_args().profile.resolve())
