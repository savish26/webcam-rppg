"""Decision replay against Phase 4 features and pre-refactor tuning decisions."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from app.core.quality_gate import QualityReport, frame_checks
from benchmark.dl.protocol import ROOT, SUBJECTS, require_tuning
from benchmark.dl.source import load_subject
from benchmark.feature_cache import CACHE, gated_trace, make_trace, read_features
from benchmark.phase5 import tracks
from benchmark.protocol import score_record
from benchmark.setup_toolbox import matrix_scorer

PHASE4 = ROOT / "experiments/20261218T011052.381887Z_phase4_ablations"


def key(row):
    return require_tuning(int(row["subject"])), row["algorithm"], int(row["window"])


def check_frames(data, prior, trace):
    events = []
    np.testing.assert_array_equal(data["frame_t"], prior["t"])
    for i, (lap, y, clip, skin, speed, yaw, pitch, roll) in enumerate(data["quality"]):
        if not np.isfinite(lap):
            codes = ("no_face",)
        else:
            angles = (yaw, pitch, roll) if np.isfinite(yaw) else (None, None, None)
            warnings, axes, _ = frame_checks(tracks.QUALITY, lap, y, clip, skin, speed, angles)
            codes = QualityReport(not warnings, 0, warnings, {}, axes).reason_codes
        if bool(codes) == bool(prior["valid"][i]) or set(codes) != set(trace.frame_codes[i]):
            raise ValueError(f"Frame decision or cause mismatch at frame {i}")
        if codes:
            events.append(
                dict(
                    index=i,
                    t=float(data["frame_t"][i]),
                    causes=codes,
                    primary_reason=codes[0],
                    all_reasons=list(codes),
                )
            )
    return events


def verify():
    expected = {}
    with (PHASE4 / "windows.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            k = key(row)
            if row["case"] == "gate_after":
                expected[k] = row["status"]
    sources = {}
    for item in json.loads((PHASE4 / "recordings.json").read_bytes()):
        s = require_tuning(item["subject"])
        if item["transform"]["kind"] == "clean":
            sources[s] = item["source"]
    actual = {}
    methods = sorted({k[1] for k in expected})
    scorer = matrix_scorer()
    reasons = Counter()
    frame_log = {}
    rejected = []
    for record in tracks.records():
        s = require_tuning(record.subject)
        if load_subject(s) != record.path.resolve():
            raise ValueError("Unexpected recording path")
        data = read_features(CACHE / (sources[s] + ".npz"))
        signature = json.loads(str(data["signature"]))
        if any(Path(path).parent != record.path.resolve() for path, _, _ in signature["inputs"]):
            raise ValueError("Unmatched feature source")
        mode = "dynamic_snr_weighted"
        trace = gated_trace(make_trace(data, mode, True), data, tracks.QUALITY)
        with np.load(tracks.tuning_path(record, "clean"), allow_pickle=False) as f:
            prior = {name: f[name] for name in ("t", "valid")}
        events = check_frames(data, prior, trace)
        reasons.update(c for event in events for c in event["causes"])
        frame_log[s] = dict(frames=len(prior["t"]), rejections=events)
        rows = score_record(
            record,
            trace,
            methods,
            {"USE_SMALLER_WINDOW": True, "WINDOW_SIZE": 20},
            scorer,
            roi_mode=mode,
            min_roi_snr_db=-1.0,
            use_quality_gate=True,
            windowed_static=True,
        )
        for row in rows:
            actual[key(row)] = row["status"]
            if row["status"] != "ok":
                rejected.append(
                    {
                        k: row[k]
                        for k in (
                            "subject",
                            "algorithm",
                            "window",
                            "status",
                            "reason_codes",
                            "frame_causes",
                        )
                    }
                )
    if actual != expected or set(frame_log) != set(SUBJECTS):
        raise ValueError("Phase 4 window decision mismatch")
    coverage = {}
    for method in methods:
        group = [v for k, v in actual.items() if k[1] == method]
        kept = group.count("ok")
        coverage[method] = dict(n=kept, total=len(group), pct=100 * kept / len(group))
    golden = ROOT / "benchmark/configs/phase5b2_golden.json"
    digest = hashlib.sha256(golden.read_bytes()).hexdigest()
    if digest != "268a3b754a5672e65faee3347c7732d94ebf694a12b5f27825b2d76708eefafb":
        raise ValueError("Pre-refactor snapshot failed integrity check")
    snapshot = json.loads(golden.read_bytes())
    current = {}
    for subject, log in frame_log.items():
        lost = {event["index"] for event in log["rejections"]}
        current[str(require_tuning(subject))] = "".join(
            "0" if i in lost else "1" for i in range(log["frames"])
        )
    windows = sorted([*k, int(v == "ok")] for k, v in actual.items())
    if current != snapshot["frames"] or windows != snapshot["windows"]:
        raise ValueError("Decisions differ from the golden snapshot")
    return dict(
        golden_sha256=digest,
        roll_only=sum(
            event["all_reasons"] == ["head_pose_roll"]
            for log in frame_log.values()
            for event in log["rejections"]
        ),
        checked_windows=len(actual),
        checked_frames=sum(f["frames"] for f in frame_log.values()),
        decision_mismatches=0,
        coverage=coverage,
        reason_counts=dict(reasons),
        rejected_windows=rejected,
        frame_log=frame_log,
    )
