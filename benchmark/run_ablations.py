"""Run the subject-locked Phase 4 UBFC tuning matrix and publish an immutable report."""

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.multi_roi import ROI_MODES
from app.core.quality_gate import QualityConfig
from benchmark.datasets import Recording
from benchmark.eval_app_pipeline import (
    ARCHIVE,
    ROOT,
    _provenance,
    check_history,
    read_config,
    split_subjects,
    vision_options,
)
from benchmark.feature_cache import cache_record, gated_trace, make_trace, read_features, view_key
from benchmark.generate_ablation_report import generate
from benchmark.metrics import metrics, write_csv
from benchmark.protocol import score_record
from benchmark.setup_toolbox import matrix_scorer

CONFIGS = Path(__file__).parent / "configs"
TUNING = (1, 3, 4, 5, 8, 9, 10, 11)


def tuning_records(cfg):
    """Resolve only the original tuning paths. Never enumerate other subject folders."""
    if cfg["dataset"] != "UBFC-rPPG" or cfg["split"] != "tuning":
        raise ValueError("Phase 4 is limited to UBFC-rPPG tuning")
    if cfg["subjects"] != {"tuning": list(TUNING), "test": "remaining"}:
        raise ValueError("The Phase 4 subject partition is locked")
    records = []
    for num in TUNING:
        folder = Path(cfg["data_root"]) / f"subject{num}"
        if not folder.exists():
            continue
        for f in [
            folder,
            *(folder / name for name in ("vid.avi", "ground_truth.txt", "frame_times.txt")),
        ]:
            if f.resolve() != f.absolute():
                raise ValueError("Linked dataset paths are not allowed")
        records.append(Recording(num, "1", folder))
    return records


def skipped_datasets(root):
    messages = []
    for dataset in ("PURE", "MMPD"):
        folder = root / dataset
        reason = (
            "missing or empty"
            if not folder.is_dir() or not any(folder.iterdir())
            else "outside the UBFC tuning protocol"
        )
        messages.append(f"SKIP {dataset} ({reason})")
    return messages


def resolve_cases(matrix, cfg):
    if matrix["dataset"] != cfg["dataset"] or matrix["split"] != "tuning":
        raise ValueError("The matrix must use UBFC tuning")
    cases = {}
    for name, override in matrix["cases"].items():
        case = {**matrix["defaults"], **override}
        if set(case) != {
            "roi_mode",
            "gate",
            "algorithms",
            "window_sec",
            "transform",
            "use_skin_mask",
        }:
            raise ValueError(f"Unknown case options in {name}")
        methods = case["algorithms"]
        if (
            not methods
            or len(set(methods)) != len(methods)
            or not set(methods).issubset(cfg["algorithms"])
            or case["roi_mode"] not in ROI_MODES
            or case["gate"] not in ("disabled", "prior", "calibrated")
            or type(case["use_skin_mask"]) is not bool
            or not isinstance(case["window_sec"], (float, int))
            or case["window_sec"] < 1.6
            or not float(30 * case["window_sec"]).is_integer()
        ):
            raise ValueError(f"Invalid matrix case {name}")
        spec = matrix["transforms"][case["transform"]]
        case["intervention"] = spec
        case["synthetic_perturbation"] = spec["kind"] in ("low_light", "mjpeg")
        case["quality_gate"] = dict(cfg["quality_gate"])
        case["min_roi_snr_db"] = cfg["min_roi_snr_db"]
        if case["gate"] == "prior":
            prior = dict(matrix["prior_gate"])
            case["min_roi_snr_db"] = prior.pop("min_roi_snr_db")
            case["quality_gate"].update(prior)
        QualityConfig(**case["quality_gate"])
        cases[name] = case
    return cases


def features_manifest(record, data, spec):
    quality = data["quality"]
    pitch = quality[np.isfinite(quality[:, 6]), 6]
    return dict(
        subject=record.subject,
        session=record.session,
        transform=spec,
        input_sha256=str(data["sha256"]),
        source=str(data["source"]),
        frames=len(quality),
        timestamp_source=str(data["clock"]),
        duplicate_reference_times=int(data["duplicate_times"]),
        max_frame_gap_s=float(np.diff(data["frame_t"]).max()),
        hr_below_40=int((data["hr"] < 40).sum()),
        pitch_median_deg=float(np.median(pitch)) if len(pitch) else None,
        pitch_abs_p99_deg=float(np.percentile(abs(pitch), 99)) if len(pitch) else None,
        quality_flags={},
    )


def evaluate(records, cfg, cases, refresh=False):
    scorer = matrix_scorer()
    skin = vision_options(cfg)["skin"]
    rows = []
    manifest = []
    sources = dict.fromkeys(case["transform"] for case in cases.values())
    for source in sources:
        batch = {name: c for name, c in cases.items() if c["transform"] == source}
        spec = next(iter(batch.values()))["intervention"]
        label = (
            "synthetic perturbation of real video"
            if next(iter(batch.values()))["synthetic_perturbation"]
            else "real video"
        )
        print(f"UBFC tuning | {source} | {label}", flush=True)
        for record in records:
            path = cache_record(record, skin, spec, refresh=refresh)
            data = read_features(path)
            entry = features_manifest(record, data, spec)
            manifest.append(entry)
            for name, case in batch.items():
                mode = case["roi_mode"]
                mask = case["use_skin_mask"]
                gate = case["gate"] != "disabled"
                trace = make_trace(data, mode, mask)
                if gate:
                    trace = gated_trace(trace, data, QualityConfig(**case["quality_gate"]), mask)
                    entry["quality_flags"][name] = trace.diagnostics
                window = {"USE_SMALLER_WINDOW": True, "WINDOW_SIZE": case["window_sec"]}
                results = score_record(
                    record,
                    trace,
                    case["algorithms"],
                    window,
                    scorer,
                    roi_mode=mode,
                    min_roi_snr_db=case["min_roi_snr_db"],
                    use_quality_gate=gate,
                    windowed_static=True,
                )
                for r in results:
                    rows.append(
                        dict(
                            case=name,
                            dataset=cfg["dataset"],
                            split="tuning",
                            transform=source,
                            synthetic_perturbation=case["synthetic_perturbation"],
                            window_sec=case["window_sec"],
                            use_skin_mask=mask,
                            gate=case["gate"],
                            feature_key=view_key(path.stem, mode, mask),
                            **r,
                        )
                    )
    return rows, manifest


def summarize(rows):
    groups, subjects = defaultdict(list), defaultdict(list)
    for r in rows:
        k = r["case"] + "." + r["algorithm"]
        groups[k].append(r)
        subjects[k, r["subject"]].append(r)
    per_subject = [
        dict(
            variant=k,
            subject=sub,
            split="tuning",
            synthetic_perturbation=g[0]["synthetic_perturbation"],
            **metrics(g),
        )
        for (k, sub), g in subjects.items()
    ]
    return groups, per_subject


def run(path, *, archive=ARCHIVE, refresh=False):
    matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = read_config(CONFIGS / "ubfc_rppg.yaml")
    cases = resolve_cases(matrix, cfg)
    records = tuning_records(cfg)
    notices = skipped_datasets(ROOT / "benchmark/data")
    for line in notices:
        print(line)
    if not records:
        print("SKIP UBFC-rPPG (no tuning recordings)")
        return None
    assignment = split_subjects(records, cfg["subjects"])
    check_history(archive, cfg["dataset"], assignment)
    print("Tuning subjects", assignment["tuning"], flush=True)
    now = datetime.now(timezone.utc)
    dest = archive / now.strftime("%Y%m%dT%H%M%S.%fZ_phase4_ablations")
    provenance = _provenance()
    with threadpool_limits(limits=1, user_api="blas"):
        rows, manifest = evaluate(records, cfg, cases, refresh)
    if _provenance() != provenance:
        raise RuntimeError("Source or environment changed during the run")
    groups, per_subject = summarize(rows)
    stats = {k: metrics(g) for k, g in groups.items()}
    summary = dict(
        **provenance,
        dataset=cfg["dataset"],
        split="tuning",
        subjects=assignment,
        started_utc=now.isoformat(),
        skipped=notices,
        synthetic=False,
        conditions=matrix["strata"],
        n_subjects=len(records),
        kalman_applied=False,
        coverage_pct={k: s["coverage_pct"] for k, s in stats.items()},
        rejection_counts={k: s["rejection_counts"] for k, s in stats.items()},
        aggregate={k: s for k, s in stats.items() if not groups[k][0]["synthetic_perturbation"]},
        synthetic_perturbations={
            k: s for k, s in stats.items() if groups[k][0]["synthetic_perturbation"]
        },
        calibration={k: s for k, s in stats.items() if k.startswith("gate_")},
    )
    archive.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=archive, prefix=".phase4-") as temp:
        staging = Path(temp) / "run"
        staging.mkdir()

        def save(filename, obj):
            (staging / filename).write_text(
                json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

        snapshot = dict(
            matrix=matrix,
            dataset_config=cfg,
            resolved_cases=cases,
            grid_hz=30,
            welch_nfft=4096,
            tracking_gap_s=0.5,
            ungated_paired_gap_s=1.0,
            reference="native HR row 2 arithmetic mean or BVP Welch when absent",
            short_tail="preceding context to 48 samples only for ungated projection",
        )
        (staging / "config.yaml").write_text(
            yaml.safe_dump(snapshot, sort_keys=False), encoding="utf-8"
        )
        (staging / "git_commit.txt").write_text(provenance["git_commit"] + "\n", encoding="utf-8")
        save("recordings.json", manifest)
        write_csv(staging / "windows.csv", rows)
        write_csv(staging / "per_subject_metrics.csv", per_subject)
        write_csv(
            staging / "aggregate.csv",
            [
                dict(variant=k, synthetic_perturbation=groups[k][0]["synthetic_perturbation"], **s)
                for k, s in stats.items()
            ],
        )
        prev = os.environ.get("MPLCONFIGDIR")
        try:
            os.environ["MPLCONFIGDIR"] = str(Path(temp) / "mpl")
            summary["wilcoxon"] = generate(staging, groups, summary, manifest)
        finally:
            if prev is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prev
        save("summary.json", summary)
        check_history(archive, cfg["dataset"], assignment)
        staging.rename(dest)
    print("Saved", dest)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS / "ablation_matrix.yaml")
    parser.add_argument("--refresh-cache", action="store_true")
    args = parser.parse_args(argv)
    run(args.config, refresh=args.refresh_cache)


if __name__ == "__main__":
    main()
