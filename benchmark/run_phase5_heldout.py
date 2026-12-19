"""Single authorized UBFC test pass. A completed seal permanently refuses replay."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from threadpoolctl import threadpool_limits

from benchmark.datasets import discover
from benchmark.eval_app_pipeline import check_history, split_subjects
from benchmark.phase5.diagnostics import check_gates
from benchmark.phase5.evaluation import evaluate, recording, require_primary, verify_coverage
from benchmark.phase5.heldout_timing import (
    compare_p95,
    resource_peaks,
    timing_summary,
    tracks_with_latency,
)
from benchmark.phase5.models import Predictor
from benchmark.phase5.profile import ENV, configure, hardware
from benchmark.phase5.report import publish, render, unsupported_audit
from benchmark.phase5.seal import (
    ARCHIVE,
    begin,
    complete,
    directory,
    exclusive,
    read,
    save,
    unlocked,
    verify_frozen,
)
from benchmark.phase5.signals import CLASSICAL
from benchmark.phase5.statistics import PRIMARY, keymap, select, subject_tests, verdict
from benchmark.phase5.tracks import CONFIGS, collect, read_config
from benchmark.phase5.waiver import verify_scope
from benchmark.run_ablations import TUNING
from benchmark.run_phase5_tuning import protocol
from benchmark.setup_toolbox import matrix_scorer


def verify_selection(manifest):
    tune = read(ARCHIVE / manifest["tuning_run"] / "summary.json")
    selected = select(tune["results"], manifest["profiles"])
    audit = read(ARCHIVE / manifest["tuning_run"] / "peak_audit.json")
    gates = check_gates(tune["results"], audit, protocol()["gate_limits"])
    if (
        manifest["settings"] != protocol()
        or manifest["selection"] != selected
        or tune["selection"] != selected
        or manifest["gate"] != tune["gate"]
        or tune["gate"] != gates
        or not manifest.get("heldout_permitted")
        or tune["subjects"] != list(TUNING)
        or set(tune["gate"]) != {"10", "20"}
    ):
        raise RuntimeError("Tuning evidence or selection differs")
    if "waivers" in manifest:
        verify_scope(gates, audit)
    elif not tune.get("heldout_permitted") or not all(g["passed"] for g in gates.values()):
        raise RuntimeError("Unwaived gate failure")
    return selected


def acquire(rec):
    import cv2

    cv2.setNumThreads(1)
    return collect(rec, "clean")


def heldout_records():
    config = read_config(CONFIGS / "ubfc_rppg.yaml", split="test")
    records = discover(Path(config["data_root"]), config["dataset"])
    assignment = split_subjects(records, config["subjects"])
    if (
        assignment["tuning"] != list(TUNING)
        or len(assignment["test"]) != 34
        or set(TUNING).intersection(assignment["test"])
    ):
        raise RuntimeError("Expected the original 8/34 partition")
    check_history(ARCHIVE, config["dataset"], assignment)
    return [r for r in records if r.subject in assignment["test"]], assignment


def decision(results, tests, selection, profiles):
    name = selection["selected"]
    data = keymap(results)
    cpu = profiles[name]["cpu"]
    ci = next(
        t["ci"]
        for t in tests
        if t["seconds"] == 20 and t["resolution"] == PRIMARY and t["baseline"] == "POS"
    )
    out = verdict(
        data["clean", 20, False, "POS"][PRIMARY]["mae"],
        data["clean", 20, False, name][PRIMARY]["mae"],
        ci,
        cpu["20"]["full_ms"]["p95"],
        cpu["20"]["update_s"]["p95"],
        selection["pos_compression_mae"] - selection["ranking"][0]["compression_mae"],
        {s: max(t["clip_s"] for t in cpu[s]["trials"]) for s in ("20", "10")},
    )
    out.update(
        candidate=name,
        n=34,
        endpoint=PRIMARY,
        duration_s=20,
        gated=False,
        latency_source="frozen_tuning_cpu_p95",
    )
    return out


def run(override=None):
    os.environ.update(ENV)
    unlocked(ARCHIVE)
    with exclusive(ARCHIVE):
        unlocked(ARCHIVE)
        manifest, identity = verify_frozen(override)
        selection = verify_selection(manifest)
        name = selection["selected"]
        configure()
        if hardware() != manifest["hardware"]:
            raise RuntimeError("Hardware or PyTorch settings changed")
        # No test recording is inspected, opened or processed before the durable log.
        event = begin(ARCHIVE, identity, override)
        folder = directory("phase5a_classical_vs_dl")
        save(folder / "config.json", dict(attempt=event, protocol=manifest))
        (folder / "git_commit.txt").write_text(
            identity["git_commit"] + "\n", encoding="utf-8", newline="\n"
        )
        recs, assignment = heldout_records()
        subjects = assignment["test"]
        print("Started", folder, "candidate", name, flush=True)
        model = Predictor(manifest["allowlist"][name], manifest["accuracy_device"])
        cpu = Predictor(manifest["allowlist"][name], "cpu")
        timings = []
        rows = []
        sources = []
        with (
            threadpool_limits(limits=1, user_api="blas"),
            ProcessPoolExecutor(max_workers=4) as pool,
        ):
            scorer = matrix_scorer()
            for i, (rec, data) in enumerate(
                tracks_with_latency(recs, cpu, acquire, pool, timings), 1
            ):
                current = evaluate(rec, data, "clean", [model], scorer, "test")
                require_primary(current, [rec.subject])
                rows.extend(current)
                sources.append(recording(rec, data, "clean"))
                print(f"Completed {i}/34", flush=True)
        verify_coverage(rows, subjects, [*CLASSICAL, name])
        exclusions = unsupported_audit(folder, rows)
        results, persons = publish(folder, rows, sources)
        tests = subject_tests(persons, name, subjects)
        result = decision(results, tests, selection, manifest["profiles"])
        save(folder / "decision_verdict.json", result)
        observed = timing_summary(timings)
        save(folder / "descriptive_cpu_latency.json", observed)
        summary = dict(
            git_commit=identity["git_commit"],
            dataset="UBFC-rPPG",
            split="test",
            subjects=assignment,
            evaluated_subjects=subjects,
            results=results,
            profiles=manifest["profiles"],
            selection=selection,
            tests=tests,
            decision=result,
            heldout_cpu_latency=observed,
            unsupported_windows=exclusions,
            excluded_by_duration={
                str(sec): sum(r["duration_sec"] == sec for r in exclusions) for sec in (20, 10)
            },
            latency_comparison=compare_p95(manifest["profiles"][name]["cpu"], observed),
            heldout_resources=resource_peaks(manifest["accuracy_device"]),
            waiver_status=manifest.get("waiver_status", []),
        )
        render(folder, summary)
        if verify_frozen(override)[1] != identity:
            raise RuntimeError("Inputs changed while running")
        complete(ARCHIVE, subjects, [r["subject"] for r in sources], identity, folder)
        print("Sealed", folder, result, flush=True)
        return folder


if __name__ == "__main__":
    raise SystemExit("This study is complete. The UBFC held-out split is permanently retired.")
