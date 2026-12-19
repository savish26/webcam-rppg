"""One tuning-only source and fail-closed provenance check for both environments."""

import hashlib
import json
import subprocess
from pathlib import Path

from app.core.onnx_rppg import DEFAULT_MODEL, verified_bytes
from benchmark.dl.protocol import ROOT, SUBJECTS, require_tuning

FROZEN = ROOT / "benchmark/configs/phase5_frozen_protocol.json"
DATA = ROOT / "benchmark/data/UBFC-rPPG/DATASET_2"
B = ROOT / "experiments/20261218T121520.526879Z_phase5b_onnx"
SIDECAR = DEFAULT_MODEL.with_suffix(".onnx.json")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def load_subject(subject):
    path = DATA / f"subject{require_tuning(subject)}"
    for p in (path, path / "vid.avi", path / "ground_truth.txt", path / "frame_times.txt"):
        if p.resolve() != p.absolute():
            raise ValueError("Linked recording path")
    if not (path / "vid.avi").is_file() or not (path / "ground_truth.txt").is_file():
        raise FileNotFoundError(path)
    return path


def reference_file():
    frozen = json.loads(FROZEN.read_bytes())
    p = ROOT / "experiments" / frozen["tuning_run"] / "windows.csv"
    if sha(p) != frozen["evidence"][p.relative_to(ROOT).as_posix()]:
        raise ValueError("Frozen 5A tuning table hash mismatch")
    return p


def provenance(expected):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    actual = git("rev-parse", "HEAD")
    if actual != expected or git("status", "--porcelain"):
        raise RuntimeError("Expected the full measured commit and a clean tree")
    verified_bytes(DEFAULT_MODEL)
    model_hash = sha(DEFAULT_MODEL)
    if model_hash != json.loads((B / "config.json").read_bytes())["fp32_sha256"]:
        raise ValueError("Expected the original FP32 export")
    for s in SUBJECTS:
        load_subject(s)
    return dict(
        git_commit=actual,
        tree_hash=git("rev-parse", "HEAD^{tree}"),
        clean=True,
        onnx_sha256=model_hash,
        manifest_sha256=sha(SIDECAR),
        phase5a_reference_sha256=sha(reference_file()),
        frozen_sha256=sha(FROZEN),
    )


def save(path, stamp, **data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump({**stamp, **data}, f, allow_nan=False, indent=2)
        f.write("\n")


def checked(path, stamp):
    data = json.loads(path.read_bytes())
    if any(data.get(k) != v for k, v in stamp.items()):
        raise ValueError("Artifact provenance mismatch")
    for row in data.get("windows", []):
        require_tuning(row["subject"])
    for rows in data.get("trials", {}).values():
        for row in rows:
            require_tuning(row["subject"])
    return data
