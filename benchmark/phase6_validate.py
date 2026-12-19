"""Offline hook for synchronized Phase 6B raw data. No acquisition or model downloads."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import dsp, onnx_rppg
from benchmark.phase5 import signals

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("POS", "CHROM", "OMIT")
CANDIDATES = METHODS[1:]
SEED = 62026
DRAWS = 10000
TONES = {"light", "medium", "dark"}
ROLL = (0, 10, 15, 20, 25, 30)
REFERENCE = ["timestamp_sec", "ppg_or_ecg_value", "signal_type"]
OUTPUT = ROOT / "experiments"
PROTOCOL = ROOT / "docs/phase6_webcam_protocol.md"


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def check_clock(t):
    if t.ndim != 1 or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("A nonempty, finite, strictly increasing acquisition clock is required")
    return (len(t) - 1) / (t[-1] - t[0])


def read_reference(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        if next(reader, None) != REFERENCE:
            raise ValueError("Expected raw waveform CSV. Display HR is inadmissible.")
        rows = list(reader)
    if not rows or any(len(r) != 3 for r in rows):
        raise ValueError("Empty or malformed raw waveform")
    kinds = {r[2] for r in rows}
    if len(kinds) != 1 or not kinds <= {"ppg", "ecg"}:
        raise ValueError("Require a single raw ppg or ecg waveform")
    t, x = np.asarray([r[:2] for r in rows], dtype=float).T
    if check_clock(t) < 25 - 1e-9 or not np.isfinite(x).all() or np.ptp(x) <= 1e-12:
        raise ValueError("Require a varying, finite raw waveform at >= 25 Hz")
    return t, x, kinds.pop()


def metadata(path):
    m = json.loads(path.read_bytes())
    options = dict(
        split={"evaluation", "synthetic"},
        trial={"ordinary", "roll"},
        stream={"high_quality", "compressed"},
        skin_tone_stratum=TONES,
        lighting={"bright_indoor", "dim_indoor", "daylight"},
        motion={"stationary", "speech_movement"},
    )
    if any(m.get(k) not in values for k, values in options.items()):
        raise ValueError("Invalid split, trial or acquisition stratum")
    fields = (
        "subject_id",
        "camera",
        "backend",
        "requested_fourcc",
        "fourcc",
        "skin_tone_scheme",
        "alignment",
        "units",
    )
    if any(not isinstance(m.get(k), str) or not m[k].strip() for k in fields):
        raise ValueError("Supply full camera, subject and synchronization metadata")
    if m.get("raw_reference") is not True or m["units"].lower().strip() in ("bpm", "hr"):
        raise ValueError("Raw reference provenance required. Display HR is inadmissible.")
    if (
        not {"camera_index", "resolution", "reported_fps", "effective_fps", "bitrate", "roll_angle"}
        <= m.keys()
    ):
        raise ValueError("Incomplete acquisition metadata")
    if m["trial"] == "roll" and m["roll_angle"] not in ROLL:
        raise ValueError("Unregistered roll sweep angle")
    return m


def load_take(folder, neural):
    m = metadata(folder / "session.json")
    rt, ref, kind = read_reference(folder / "reference.csv")
    keys = {"t", "regions", "valid", "roll_deg", "primary_reason", "all_reasons"}
    if neural:
        keys.update(("crops", "seen"))
    with np.load(folder / "frames.npz", allow_pickle=False) as source:
        if not keys <= set(source.files):
            raise ValueError(f"Missing frame data {sorted(keys - set(source.files))}")
        data = {k: source[k] for k in keys}
    t = data["t"]
    measured = check_clock(t)
    n = len(t)
    if not np.isclose(measured, m["effective_fps"], rtol=0.001):
        raise ValueError("Recorded effective FPS disagrees with camera timestamps")
    if data["regions"].shape != (n, 3, 3) or np.isinf(data["regions"]).any():
        raise ValueError("Expected RGB means shaped (N,3,3)")
    if any(data[k].shape != (n,) for k in ("valid", "roll_deg", "primary_reason", "all_reasons")):
        raise ValueError("Inconsistent frame counts")
    if data["valid"].dtype != np.bool_:
        raise ValueError("Expected a Boolean validity mask")
    if neural and (
        data["crops"].shape != (n, 72, 72, 3)
        or data["crops"].dtype != np.uint8
        or data["seen"].shape != (n,)
        or data["seen"].dtype != np.bool_
    ):
        raise ValueError("Invalid native crops or tracking flags")
    if any(data[k].dtype.kind != "U" for k in ("primary_reason", "all_reasons")):
        raise ValueError("Expected Unicode reason codes")
    for primary, all_codes, ok in zip(
        data["primary_reason"], data["all_reasons"], data["valid"], strict=True
    ):
        if primary != all_codes.split("|")[0] or bool(primary) == ok:
            raise ValueError("Frame decision and reason codes disagree")
    if min(rt[-1], t[-1]) <= max(rt[0], t[0]):
        raise ValueError("No synchronized overlap")
    return m, data, rt, ref, kind


def classical(grid, t, regions, valid, gated):
    values = {}
    for method in METHODS:
        try:
            pulse = signals.classical(grid, t, regions, valid, [method], gated)[method]
            if pulse is not None:
                values[method] = signals.bvp_welch_4096(pulse)
        except dsp.NoSignalError:
            continue
    return values


def score_take(m, data, rt, ref, scanner):
    t = data["t"]
    # A complete half-open clip ends one native interval before the boundary.
    # Use observed spacing so a 25 Hz camera does not lose its last full window.
    period = float(np.median(np.diff(t)))
    for duration in (10, 20):
        n = int(np.floor((t[-1] - t[0] + max(period, 1 / signals.FS) + 1e-9) / duration))
        for i in range(n):
            start = float(t[0] + i * duration)
            grid = start + np.arange(duration * signals.FS) / signals.FS
            row = dict(
                subject=m["subject_id"],
                seconds=duration,
                start=start,
                trial=m["trial"],
                roll_angle=m["roll_angle"],
                lighting=m["lighting"],
                motion=m["motion"],
                stream=m["stream"],
                fourcc=m["fourcc"],
                skin_tone_stratum=m["skin_tone_stratum"],
                scores={},
                shadow={},
                reason="",
            )
            a, b = np.searchsorted(rt, [start, start + duration])
            times = rt[a:b]
            if (
                len(times) < 2
                or check_clock(times) < 25 - 1e-9
                or not signals.support(grid, times, np.ones(len(times), bool))
            ):
                row["reason"] = "reference_support"
                yield row
                continue
            try:
                row["reference"] = signals.bvp_welch_4096(signals.uniform(grid, times, ref[a:b]))
            except dsp.NoSignalError:
                row["reason"] = "reference_signal"
                yield row
                continue
            ix = slice(*np.searchsorted(t, [start, start + duration]))
            if not signals.support(grid, t[ix], np.ones(len(t[ix]), bool)):
                row["reason"] = "capture_support"
                yield row
                continue
            args = (grid, t[ix], data["regions"][ix], data["valid"][ix])
            row["scores"] = classical(*args, True)
            if m["trial"] == "roll":
                row["shadow"] = classical(*args, False)
            if not set(METHODS) <= row["scores"].keys():
                row["reason"] = "classical_support"
            if scanner is not None:
                result = scanner.analyze_crops(
                    data["crops"][ix], data["seen"][ix], t[ix], seconds=duration, start_sec=start
                )
                if result.status == "ok":
                    row["scores"]["EfficientPhys"] = result.bpm
                else:
                    row["neural_reason"] = result.code or result.reason
            yield row


def holm(p):
    prior = 0.0
    adjusted = {}
    for rank, key in enumerate(sorted(p, key=p.get)):
        prior = max(prior, min(1.0, (len(p) - rank) * p[key]))
        adjusted[key] = prior
    return adjusted


def passes(improvement, baseline, ci, p):
    return improvement >= max(0.35, 0.25 * baseline) and max(ci) < 0 and p < 0.05


def compare(subject_errors, eligible):
    """Columns are subject MAEs for POS, CHROM and OMIT respectively."""
    x = np.asarray(subject_errors, float)
    draws = np.random.default_rng(SEED).integers(0, len(x), (DRAWS, len(x)))
    differences = x[:, 1:] - x[:, [0]]
    p = {}
    for method, diff in zip(CANDIDATES, differences.T, strict=True):
        p[method] = float(wilcoxon(diff, alternative="two-sided").pvalue) if diff.any() else 1.0
    adj = holm(p)
    cis = np.percentile(differences[draws].mean(axis=1), [2.5, 97.5], axis=0)
    tests = {}
    for i, method in enumerate(CANDIDATES):
        improvement = float(-differences[:, i].mean())
        ci = cis[:, i].tolist()
        tests[method] = dict(
            pos_minus_candidate=improvement,
            ci_candidate_minus_pos=ci,
            p=p[method],
            holm_p=adj[method],
            qualifies=bool(
                eligible and len(x) >= 20 and passes(improvement, x[:, 0].mean(), ci, adj[method])
            ),
        )
    winners = [k for k, v in tests.items() if v["qualifies"]]
    return tests, min(winners, key=lambda k: x[:, METHODS.index(k)].mean(), default="POS")


def summarize(rows, takes, sec, *, field="scores", neural=False, primary=False):
    split = takes[0]["split"]
    methods = (*METHODS, "EfficientPhys") if neural else METHODS
    cohort = {m["subject_id"] for m in takes}
    trials = [r for r in rows if r["seconds"] == sec]
    by_id = defaultdict(list)
    for row in trials:
        if set(methods) <= row[field].keys():
            by_id[row["subject"]].append([abs(row[field][k] - row["reference"]) for k in methods])
    retained = sum(map(len, by_id.values()))
    summary = dict(
        split=split,
        seconds=sec,
        n=len(by_id),
        N=len(cohort),
        windows=retained,
        total_windows=len(trials),
        coverage_pct=100 * retained / len(trials) if trials else 0.0,
        exclusions=dict(
            Counter(
                r.get("neural_reason") or r["reason"] or "unsupported"
                for r in trials
                if not set(methods) <= r[field].keys()
            )
        ),
    )
    if by_id:
        errors = np.array([np.mean(by_id[s], axis=0) for s in sorted(by_id)])
        summary["mae"] = dict(zip(methods, errors.mean(axis=0).tolist(), strict=True))
        summary["subject_mae"] = dict(zip(sorted(by_id), errors.tolist(), strict=True))
        if primary:
            tones = {m["skin_tone_stratum"] for m in takes if m["subject_id"] in by_id}
            eligible = split == "evaluation" and sec == 10 and tones == TONES
            summary["tests"], summary["recommendation"] = compare(errors, eligible)
    return summary


def summarize_all(takes, rows, neural):
    result = {}
    for trial in ("ordinary", "roll"):
        group = [m for m in takes if m["trial"] == trial]
        obs = [r for r in rows if r["trial"] == trial]
        if not group:
            continue
        for sec in (10, 20):
            key = f"{trial}_{sec}"
            result[key] = summarize(obs, group, sec, primary=trial == "ordinary")
            if neural:
                result[key + "_neural_pairs"] = summarize(obs, group, sec, neural=True)
            fields = (
                ("roll_angle",)
                if trial == "roll"
                else ("skin_tone_stratum", "lighting", "motion", "stream", "fourcc")
            )
            for field in fields:
                for value in sorted({m[field] for m in group}):
                    subset = [m for m in group if m[field] == value]
                    windows = [r for r in obs if r[field] == value]
                    name = f"{key}_{field}_{value}"
                    result[name] = summarize(windows, subset, sec)
                    if trial == "roll":
                        result[name]["roll_only_frames"] = sum(m["roll_only"] for m in subset)
                        result[name + "_ungated"] = summarize(windows, subset, sec, field="shadow")
    return result


def evaluate(folders, scanner=None):
    takes = []
    rows = []
    subjects = {}
    files = set()
    for folder in folders:
        folder = Path(folder).resolve()
        if folder in files:
            raise ValueError("Duplicate session")
        files.add(folder)
        m, data, rt, ref, kind = load_take(folder, scanner is not None)
        if takes and m["split"] != takes[0]["split"]:
            raise ValueError("Never pool distinct splits")
        sid = m["subject_id"]
        if subjects.setdefault(sid, m["skin_tone_stratum"]) != m["skin_tone_stratum"]:
            raise ValueError("Inconsistent subject stratum")
        m["sha256"] = {
            k: digest(folder / k) for k in ("session.json", "frames.npz", "reference.csv")
        }
        m["reference_type"] = kind
        m["roll_only"] = int((data["all_reasons"] == "head_pose_roll").sum())
        if m["trial"] == "roll":
            m["frame_audit"] = [
                dict(
                    t=float(t),
                    roll_deg=float(angle) if np.isfinite(angle) else None,
                    primary_reason=str(p),
                    all_reasons=a.split("|") if a else [],
                )
                for t, angle, p, a in zip(
                    data["t"],
                    data["roll_deg"],
                    data["primary_reason"],
                    data["all_reasons"],
                    strict=True,
                )
            ]
        takes.append(m)
        rows.extend(dict(row, take=len(takes) - 1) for row in score_take(m, data, rt, ref, scanner))
    if not rows:
        raise ValueError("No complete camera windows")
    return dict(takes=takes, windows=rows, summary=summarize_all(takes, rows, scanner is not None))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path, nargs="+")
    parser.add_argument("--approved-model-sha256", help="Opt into the verified local FP32 graph")
    args = parser.parse_args(argv)
    scanner = None
    try:
        if args.approved_model_sha256:
            scanner = onnx_rppg.RecordedScan(
                enabled=True, expected_sha256=args.approved_model_sha256
            )
            if scanner.session is None:
                raise ValueError(scanner.problem.reason)
        result = evaluate(args.sessions, scanner)
        result["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        result["config"] = dict(
            seed=SEED,
            draws=DRAWS,
            protocol_sha256=digest(PROTOCOL),
            endpoint="bvp_welch_4096",
            approved_model_sha256=args.approved_model_sha256,
        )
        text = json.dumps(result, indent=2, allow_nan=False)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        directory = OUTPUT / f"{stamp}_phase6_validate"
        directory.mkdir()
        with (directory / "summary.json").open("x", encoding="utf-8") as f:
            f.write(text + "\n")
        for name, summary in result["summary"].items():
            print(name, json.dumps({k: v for k, v in summary.items() if k != "subject_mae"}))
        print(directory)
    except (OSError, TypeError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
