"""Bind the Architect's exceptions to the two observed diagnostics and original freeze."""

import hashlib
import json
import subprocess

from benchmark.phase5.tracks import ROOT

BASE_COMMIT = "124e10d09db17c325547faef315d1832f246450a"
ORIGINAL_SHA256 = "2a5b69c44e84e7d48db1e6beb3f5dcce5c774ac6637ad1a2bf87374de1de7b78"
RECORD_SHA256 = "e50a0e76ab7acd01cc993b176a54c0faa37fa70d04577ff6ed487e604f7824e8"
RECEIPT = "20261218T094612.903476Z_phase5a_refreeze/freeze_receipt.json"
SCOPES = [
    dict(
        diagnostic="row1_outlier_fraction",
        seconds=20,
        outliers=3,
        windows=21,
        checks=["fraction", "two_native_bins_fraction"],
        status="waived_by_architect",
    ),
    dict(
        diagnostic="strict_peak_explanation",
        seconds=10,
        subject=3,
        start_s=30,
        end_s=40,
        checks=["two_peaks"],
        status="waived_by_architect",
    ),
]
REVIEW_FILES = {
    "benchmark/phase5/waiver.py",
    "benchmark/phase5/seal.py",
    "benchmark/phase5/report.py",
    "benchmark/phase5/heldout_timing.py",
    "benchmark/run_phase5_heldout.py",
    "benchmark/tests/test_phase5.py",
}


def verify_scope(gates, audit):
    # The same three windows failed both formulations of the fraction check.
    failures = {
        (sec, key)
        for sec, group in gates.items()
        for key, passed in group["checks"].items()
        if not passed
    }
    covered = {(str(item["seconds"]), check) for item in SCOPES for check in item["checks"]}
    unresolved = [
        (r["seconds"], r["subject"], r["start_s"])
        for r in audit["reference_windows"]
        if r["gap"] > 3.5 and not r["two_peaks"]
    ]
    if (
        failures != covered
        or unresolved != [(10, 3, 30)]
        or (gates["20"]["row1_outliers"], gates["20"]["row1_count"]) != (3, 21)
        or gates["20"]["two_bins_outliers"] != 3
        or (gates["10"]["row1_outliers"], gates["10"]["row1_count"]) != (4, 44)
        or audit["matched_predictions"] != 2019
        or audit["matched_reference_windows"] != 65
    ):
        raise RuntimeError("Diagnostic failure outside Architect waiver scope")


CRASH_COMMIT = "ec02d583e1516437ae69cb95e7aa831bb9ff0e58"
CRASH_FREEZE = "a27c8a146fa5275c2901ce87558d26211ef18ef6af801f94988f55b387695b2a"
RECOVERY_RECEIPT = "20261218T113507.317559Z_phase5a_bugfix/freeze_receipt.json"
RECOVERY_REASON = (
    "Handle benchmark-only NoSignalError on unsupported Subject 27 10s window "
    "via matched exclusion and coverage logging"
)
RECOVERY_DIGEST = "640b8c796e87efab6a012640696ac6aecb5c0ffd3b4d42169e58140784826ad6"
RECOVERY_FILES = {
    "benchmark/phase5/evaluation.py",
    "benchmark/phase5/statistics.py",
    "benchmark/phase5/report.py",
    "benchmark/phase5/seal.py",
    "benchmark/phase5/waiver.py",
    "benchmark/run_phase5_heldout.py",
    "benchmark/tests/test_phase5.py",
}


def prior_freeze():
    original = subprocess.check_output(
        ["git", "show", CRASH_COMMIT + ":benchmark/configs/phase5_frozen_protocol.json"], cwd=ROOT
    )
    if hashlib.sha256(original).hexdigest() != CRASH_FREEZE:
        raise RuntimeError("Crash freeze mismatch")
    return json.loads(original)


def verify_recovery(manifest):
    """Only the recorded authorization and reviewed script digests may differ."""
    prior = prior_freeze()
    records = manifest.get("bugfix_overrides")
    if (
        not isinstance(records, list)
        or len(records) != 1
        or hashlib.sha256(records[0].encode("utf-8")).hexdigest() != RECOVERY_DIGEST
    ):
        raise RuntimeError("Unexpected bugfix authorization")
    before = prior["hashes"]["scripts"]
    after = manifest["hashes"]["scripts"]
    changed = {k for k in before.keys() | after.keys() if before.get(k) != after.get(k)}
    if changed != RECOVERY_FILES:
        raise RuntimeError("Bugfix script changes outside approved scope")
    prior["hashes"]["scripts"] = after
    prior["bugfix_overrides"] = records
    if prior != manifest:
        raise RuntimeError("Bugfix cannot change protocol settings or evidence")


def verify_authorization(manifest, receipt):
    if "bugfix_overrides" in manifest:
        verify_recovery(manifest)
        manifest = prior_freeze()
    original = subprocess.check_output(
        ["git", "show", BASE_COMMIT + ":benchmark/configs/phase5_frozen_protocol.json"], cwd=ROOT
    )
    if hashlib.sha256(original).hexdigest() != ORIGINAL_SHA256 or receipt != {
        "protocol_sha256": ORIGINAL_SHA256,
        "heldout_permitted": False,
    }:
        raise RuntimeError("Original freeze or receipt changed")
    prior = json.loads(original)
    record = manifest.get("waivers", "")
    if hashlib.sha256(record.encode("utf-8")).hexdigest() != RECORD_SHA256:
        raise RuntimeError("Architect record changed")
    before = prior["hashes"]["scripts"]
    after = manifest["hashes"]["scripts"]
    edits = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    if not edits <= REVIEW_FILES:
        raise RuntimeError("Unapproved evaluator changes")
    # Compare every other field to the exact archived manifest, including the raw failed gates.
    prior["hashes"]["scripts"] = after
    prior.update(
        heldout_permitted=True,
        waivers=record,
        waiver_status=SCOPES,
        refreeze=dict(base_commit=BASE_COMMIT, prior_sha256=ORIGINAL_SHA256, receipt=RECEIPT),
    )
    if prior != manifest:
        raise RuntimeError("Unapproved change to frozen protocol")
