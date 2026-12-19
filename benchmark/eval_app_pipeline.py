"""Run the app's optical projections under the pinned rPPG-Toolbox FFT protocol."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import dsp
from app.core.multi_roi import ROI_MODES
from app.core.pipeline import ALGORITHMS, MAX_GAP_SEC
from app.core.quality_gate import QualityConfig
from app.core.skin_mask import SkinConfig
from benchmark.datasets import MMPD_NOMINAL_FPS, NOMINAL_CLOCK, discover, load_trace
from benchmark.dl.protocol import require_tuning
from benchmark.metrics import export
from benchmark.protocol import score_record
from benchmark.setup_toolbox import REVISION, SOURCE_SHA256, load_scorer

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "experiments"
DATASETS = ("UBFC-rPPG", "PURE", "MMPD", "MOCK-UBFC")


def _ids(values):
    if not isinstance(values, list):
        raise ValueError("Expected a list of subject IDs")
    result = set()
    for value in values:
        token = re.fullmatch(r"(?:subject)?(\d+)", str(value), re.I)
        if not token or int(token[1]) < 1:
            raise ValueError(f"Invalid subject ID {value!r}")
        subject = int(token[1])
        if subject in result:
            raise ValueError(f"Duplicate subject ID {subject}")
        result.add(subject)
    return result


def split_subjects(records, subjects):
    if not isinstance(subjects, dict) or set(subjects) != {"tuning", "test"}:
        raise ValueError("Declare tuning and test subjects")
    all_ids = {item.subject for item in records}
    tuning = _ids(subjects["tuning"])
    test = all_ids - tuning if subjects["test"] == "remaining" else _ids(subjects["test"])
    if tuning & test:
        raise ValueError(f"Subject leakage across tuning and test: {sorted(tuning & test)}")
    if all_ids - tuning - test:
        raise ValueError(f"Unassigned subjects: {sorted(all_ids - tuning - test)}")
    return {"tuning": sorted(all_ids & tuning), "test": sorted(all_ids & test)}


def check_history(archive, dataset, assignment):
    """Reject cross-run reassignment even after YAML edits or a change of input root."""
    for file in archive.glob("*/summary.json"):
        previous = json.loads(file.read_text(encoding="utf-8"))
        if previous.get("dataset") != dataset or "subjects" not in previous:
            continue
        prior = previous["subjects"]
        moved = set(prior["test"]) & set(assignment["tuning"])
        moved |= set(prior["tuning"]) & set(assignment["test"])
        if moved:
            raise ValueError(f"Subject leakage relative to {file.parent.name}: {sorted(moved)}")


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def _provenance():
    files = sorted(
        [
            *ROOT.glob("app/core/*.py"),
            *ROOT.glob("benchmark/*.py"),
            *ROOT.glob("benchmark/ablations/*.py"),
            *ROOT.glob("benchmark/tests/*.py"),
            ROOT / "benchmark/requirements.txt",
        ]
    )
    digest = hashlib.sha256()
    for file in files:
        digest.update(file.relative_to(ROOT).as_posix().encode())
        digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "git_commit": _git("rev-parse", "--verify", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", "app", "benchmark", "pyproject.toml")),
        "source_sha256": digest.hexdigest(),
        "toolbox_commit": REVISION,
        "toolbox_scorer_sha256": SOURCE_SHA256,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {d.name: d.version for d in sorted(distributions(), key=lambda d: d.name)},
    }


def vision_options(cfg):
    return dict(
        use_skin_mask=cfg["use_skin_mask"],
        use_quality_gate=cfg["use_quality_gate"],
        skin=SkinConfig(**cfg["skin_mask"]),
        quality=QualityConfig(**cfg["quality_gate"]),
    )


def read_config(
    path,
    data_root=None,
    split=None,
    enable_mmpd=False,
    *,
    window_sec=None,
    roi_mode=None,
    use_skin_mask=None,
    use_quality_gate=None,
    min_roi_snr_db=None,
    allow_nominal_fps=None,
):
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    required = {
        "experiment_name",
        "dataset",
        "data_root",
        "algorithms",
        "subjects",
        "INFERENCE",
        "enabled",
    }
    defaults = dict(
        roi_mode="static_3roi",
        use_skin_mask=False,
        use_quality_gate=False,
        min_roi_snr_db=0.0,
        skin_mask={},
        quality_gate={},
        allow_nominal_fps=False,
    )
    optional = set(defaults) | {"split", "window_sec"}
    if not isinstance(cfg, dict) or required - cfg.keys() or cfg.keys() - required - optional:
        raise ValueError(
            "Unexpected config fields. See benchmark/configs for the supported schema."
        )
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", cfg["experiment_name"])
        or cfg["dataset"] not in DATASETS
    ):
        raise ValueError("Invalid experiment name or dataset")
    if enable_mmpd and cfg["dataset"] == "MMPD":
        cfg["enabled"] = True
    if cfg["enabled"] is not True:
        raise ValueError("Dataset disabled. Use --enable-mmpd for the optional MMPD track.")
    cfg = {**defaults, **cfg}
    for key, value in dict(
        roi_mode=roi_mode,
        use_skin_mask=use_skin_mask,
        use_quality_gate=use_quality_gate,
        min_roi_snr_db=min_roi_snr_db,
        allow_nominal_fps=allow_nominal_fps,
    ).items():
        if value is not None:
            cfg[key] = value
    for key in ("allow_nominal_fps", "use_skin_mask", "use_quality_gate"):
        if not isinstance(cfg[key], bool):
            raise ValueError(f"{key} must be a YAML boolean")
    if cfg["allow_nominal_fps"] and cfg["dataset"] != "MMPD":
        raise ValueError("Nominal FPS is restricted to unclocked MMPD recordings")
    if cfg["roi_mode"] not in ROI_MODES or not np.isfinite(cfg["min_roi_snr_db"]):
        raise ValueError("Invalid ROI settings")
    try:
        settings = vision_options(cfg)
        cfg["quality_gate"] = asdict(settings["quality"])
        cfg["skin_mask"] = asdict(settings["skin"])
        for channel in ("cr", "cb"):
            cfg["skin_mask"][channel] = list(cfg["skin_mask"][channel])
    except TypeError as error:
        raise ValueError(f"Invalid vision configuration: {error}") from error
    methods = cfg["algorithms"]
    if (
        not isinstance(methods, list)
        or not methods
        or len(set(methods)) != len(methods)
        or (set(methods) - set(ALGORITHMS))
    ):
        raise ValueError(f"Choose unique algorithms from {ALGORITHMS}")
    inf = cfg["INFERENCE"]
    window = inf["EVALUATION_WINDOW"]
    if window_sec is not None:
        cfg["window_sec"] = window_sec
        window["USE_SMALLER_WINDOW"] = True
    cfg.setdefault("window_sec", window.get("WINDOW_SIZE"))
    window["WINDOW_SIZE"] = cfg["window_sec"]
    if (
        inf["EVALUATION_METHOD"] != "FFT"
        or not isinstance(window["USE_SMALLER_WINDOW"], bool)
        or type(window["WINDOW_SIZE"]) not in (float, int)
        or not np.isfinite(window["WINDOW_SIZE"])
        or window["WINDOW_SIZE"] <= 0
        or not np.isclose(
            window["WINDOW_SIZE"] * dsp.FS, round(window["WINDOW_SIZE"] * dsp.FS), rtol=0, atol=1e-8
        )
    ):
        raise ValueError(
            "Expected FFT and positive window seconds covering a whole number of 30 Hz samples"
        )
    cfg["split"] = split or cfg.get("split", "test")
    if cfg["split"] not in ("tuning", "test"):
        raise ValueError("Expected tuning or test partition")
    cfg["data_root"] = str((ROOT / (data_root or cfg["data_root"])).resolve())
    return cfg


def run(cfg, archive=ARCHIVE):
    dataset, split = cfg["dataset"], cfg["split"]
    data_root = Path(cfg["data_root"])
    synthetic = dataset == "MOCK-UBFC"
    if dataset == "UBFC-rPPG":
        if split != "tuning":
            raise ValueError("The UBFC-rPPG held-out split is permanently retired")
        for subject in _ids(cfg["subjects"]["tuning"]):
            require_tuning(subject)
    records = discover(data_root, dataset)
    assignment = split_subjects(records, cfg["subjects"])
    check_history(archive, dataset, assignment)
    selected = [r for r in records if r.subject in assignment[split]]
    if not selected:
        raise ValueError(f"No {split} subjects found. Check the configured split and data root.")
    window = cfg["INFERENCE"]["EVALUATION_WINDOW"]
    known = None
    if synthetic:
        marker = json.loads((data_root / "synthetic.json").read_text(encoding="utf-8"))
        if not cfg["experiment_name"].startswith("synthetic_") or marker["source"] != "synthetic":
            raise ValueError("Fixture requires its matching synthetic name")
        known = marker
    scorer = load_scorer()
    started = datetime.now(timezone.utc)
    name = started.strftime("%Y%m%dT%H%M%S.%fZ_") + cfg["experiment_name"]
    destination = archive / name
    metadata = dict(
        **_provenance(),
        experiment_name=cfg["experiment_name"],
        started_utc=started.isoformat(),
        dataset=dataset,
        split=split,
        synthetic=synthetic,
        subjects=assignment,
        n_subjects=len(assignment[split]),
        n_recordings=len(selected),
        fs_hz=dsp.FS,
        max_gap_sec=MAX_GAP_SEC,
        roi="synthetic_color_strips" if synthetic else "app_face_roi",
        roi_mode=cfg["roi_mode"],
        use_skin_mask=cfg["use_skin_mask"],
        use_quality_gate=cfg["use_quality_gate"],
        min_roi_snr_db=cfg["min_roi_snr_db"],
        window_sec=cfg["window_sec"] if window["USE_SMALLER_WINDOW"] else None,
        kalman_applied=False,
        aggregation="per_algorithm_pooled_paired_windows",
        protocol="rPPG-Toolbox unsupervised FFT, raw PPG, bandpass on",
    )
    if not synthetic:
        from app.core.face_roi import MODEL_SHA256

        metadata["face_model_sha256"] = MODEL_SHA256
    else:
        metadata["fixture"] = marker
    windows, manifest = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for record in selected:
            print(
                f"{dataset}  {split}  subject {record.subject}  session {record.session}",
                flush=True,
            )
            trace = load_trace(
                record,
                dataset,
                vision=vision_options(cfg),
                allow_nominal_fps=cfg["allow_nominal_fps"],
            )
            rows = score_record(
                record,
                trace,
                cfg["algorithms"],
                window,
                scorer,
                known,
                roi_mode=cfg["roi_mode"],
                min_roi_snr_db=cfg["min_roi_snr_db"],
                use_quality_gate=cfg["use_quality_gate"],
            )
            windows.extend(rows)
            manifest.append(
                {
                    "subject": record.subject,
                    "session": record.session,
                    "split": split,
                    "path": record.path.relative_to(data_root).as_posix(),
                    "input_sha256": trace.fingerprint(data_root),
                    "clock": trace.clock,
                    "timestamp_source": trace.clock,
                    "duplicate_reference_times": trace.duplicate_times,
                    **trace.diagnostics,
                    "frames": len(trace.frame_t),
                    "ppg_samples": len(trace.ppg_t),
                    "tracked_frames": int(np.isfinite(trace.rgb).all(axis=1).sum()),
                    "video_bounds_s": [float(trace.frame_t[0]), float(trace.frame_t[-1])],
                    "reference_bounds_s": [float(trace.ppg_t[0]), float(trace.ppg_t[-1])],
                }
            )

    clocks = sorted({r["clock"] for r in manifest})
    metadata["timestamp_sources"] = clocks
    metadata["timestamp_source"] = clocks[0] if len(clocks) == 1 else "mixed"
    if NOMINAL_CLOCK in clocks:
        metadata["nominal_fps"] = MMPD_NOMINAL_FPS
    archive.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive, prefix=".building-") as temp:
        staging = Path(temp) / "run"
        staging.mkdir()

        (staging / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        (staging / "git_commit.txt").write_text(metadata["git_commit"] + "\n", encoding="utf-8")
        (staging / "recordings.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        previous_cache = os.environ.get("MPLCONFIGDIR")
        try:
            os.environ["MPLCONFIGDIR"] = str(Path(temp) / "mpl-cache")
            summary = export(staging, windows, metadata)
        finally:
            if previous_cache is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous_cache
        check_history(archive, dataset, assignment)
        if destination.exists():
            raise FileExistsError(destination)
        staging.rename(destination)
    return destination, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--data-root", type=Path, help="Override dataset location, relative to repo"
    )
    parser.add_argument("--split", choices=("tuning", "test"))
    parser.add_argument("--enable-mmpd", action="store_true")
    parser.add_argument(
        "--window-sec", type=float, help="Override the YAML evaluation window in seconds"
    )
    parser.add_argument("--roi-mode", choices=ROI_MODES)
    parser.add_argument("--use-skin-mask", action=argparse.BooleanOptionalAction)
    parser.add_argument("--use-quality-gate", action=argparse.BooleanOptionalAction)
    parser.add_argument("--min-roi-snr-db", type=float)
    parser.add_argument(
        "--allow-nominal-fps",
        action=argparse.BooleanOptionalAction,
        help="Only for paired MMPD recordings with no recorded time fields",
    )
    args = parser.parse_args(argv)
    try:
        cfg = read_config(
            args.config,
            args.data_root,
            args.split,
            args.enable_mmpd,
            window_sec=args.window_sec,
            roi_mode=args.roi_mode,
            use_skin_mask=args.use_skin_mask,
            use_quality_gate=args.use_quality_gate,
            min_roi_snr_db=args.min_roi_snr_db,
            allow_nominal_fps=args.allow_nominal_fps,
        )
        output, summary = run(cfg)
    except (
        KeyError,
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        yaml.YAMLError,
    ) as e:
        parser.error(str(e))
    print("SYNTHETIC FIXTURE ONLY" if summary["synthetic"] else summary["dataset"])
    print(json.dumps(summary["aggregate"], indent=2, allow_nan=False))
    print(f"Saved {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
