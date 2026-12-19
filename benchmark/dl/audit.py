"""Read-only cross-check of archived Phase 5A tables. No raw recording access."""

import csv
import hashlib
import json

import numpy as np

from benchmark.dl.protocol import ROOT

LOCK = ROOT / "experiments/phase5_heldout_LOCK.json"
SEALED = "f10cd0f84d5b98f6632dc6240fdcb26267509a0c77d4cf620b3e84ce26606610"


def audit():
    digest = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    if digest != SEALED:
        raise ValueError("Unexpected Phase 5A lock")
    lock = json.loads(LOCK.read_bytes())
    folder = LOCK.parent / lock["run"]
    for name, expected in lock["outputs"].items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected sealed artifact {name}")
    summary = json.loads((folder / "summary.json").read_bytes())
    verdict = json.loads((folder / "decision_verdict.json").read_bytes())
    cpu = summary["profiles"]["EfficientPhys"]["cpu"]
    timing = {}
    for sec, maximum in verdict["clip_max_s"].items():
        values = [trial["clip_s"] for trial in cpu[sec]["trials"]]
        p95 = float(np.percentile(values, 95, method="linear"))
        if maximum != max(values) or p95 != cpu[sec]["clip_s"]["p95"]:
            raise ValueError("Timing sources disagree")
        timing[sec] = dict(seconds=values, maximum=maximum, p95=p95)

    def select(name):
        with (folder / name).open(encoding="utf-8", newline="") as f:
            return [
                r
                for r in csv.DictReader(f)
                if r["condition"] == "clean" and r["seconds"] == "20" and r["gated"] == "True"
            ]

    (metric,) = [
        r
        for r in select("aggregate.csv")
        if r["method"] == "POS" and r["resolution"] == "bvp_welch_4096"
    ]
    rows = select("windows.csv")
    pos = [r for r in rows if r["method"] == "POS"]
    ids = {int(x["subject"]) for x in pos}
    kept = [x for x in pos if x["ok"] == "True"]
    lost = ids - {int(x["subject"]) for x in kept}
    neural = {(x["subject"], x["window"]): x for x in rows if x["method"] == "EfficientPhys"}
    evidence = {}
    for x in pos:
        s = int(x["subject"])
        if s not in lost:
            continue
        paired = neural[x["subject"], x["window"]]
        if (
            x["reason"] != "frame_support_or_snr"
            or paired["reason"] != "frame_support"
            or x["n_valid"] != paired["n_valid"]
        ):
            raise ValueError("Cannot attribute the shared support failure")
        count = int(x["n_valid"])
        evidence.setdefault(s, []).append(
            dict(
                start_s=float(x["start_s"]),
                frames=int(x["frames"]),
                valid=count,
                tracked=int(x["n_tracked"]),
                raw_max_gap_s=float(x["max_gap_s"]),
                pos=x["reason"],
                neural=paired["reason"],
                failure="insufficient_valid_frames" if count < 2 else "valid_timestamp_gap",
            )
        )
    if (len(kept), len(pos), len(ids - lost)) != tuple(
        int(metric[k]) for k in ("n_scored", "n_total", "n")
    ):
        raise ValueError("Coverage table mismatch")
    return dict(
        lock_sha256=digest,
        verified_artifacts=len(lock["outputs"]),
        run=lock["run"],
        verdict=verdict["verdict"],
        timing=timing,
        excluded=evidence,
        scored=len(kept),
        total=len(pos),
        subjects=len(ids - lost),
        total_subjects=len(ids),
        coverage_pct=float(metric["coverage_pct"]),
        gated_pos_mae=float(metric["mae"]),
        benchmark_peak_mb=summary["heldout_resources"]["main_process_peak_ram_mib"] * 2**20 / 1e6,
        cpu_profile_peak_mb=cpu["peak_ram_mib"] * 2**20 / 1e6,
    )
