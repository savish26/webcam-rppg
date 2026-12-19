"""Commit-bound protocol, exclusive execution, append-only attempts and completion seal."""

import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from datetime import datetime, timezone

from app.core.face_roi import MODEL_SHA256
from benchmark.phase5.models import allowlist, sha
from benchmark.phase5.tracks import ROOT
from benchmark.phase5.waiver import (
    CRASH_COMMIT,
    CRASH_FREEZE,
    RECEIPT,
    RECOVERY_REASON,
    RECOVERY_RECEIPT,
    prior_freeze,
    verify_authorization,
)

ARCHIVE = ROOT / "experiments"
FROZEN = ROOT / "benchmark/configs/phase5_frozen_protocol.json"
ATTEMPTS = "phase5_heldout_ATTEMPTS.jsonl"
LOCK = "phase5_heldout_LOCK.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def directory(label):
    d = ARCHIVE / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ_") + label)
    d.mkdir(exist_ok=False)
    return d


def save(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def clean_head():
    if git(
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        ".",
        f":(exclude)experiments/{ATTEMPTS}",
        f":(exclude)experiments/{LOCK}",
    ):
        raise RuntimeError("Refusing a dirty working tree")
    return git("rev-parse", "HEAD")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def hashes():
    files = git("ls-files", "app/core", "benchmark", "pyproject.toml", "uv.lock").splitlines()
    code = {f: sha(ROOT / f) for f in files if f.endswith(".py")}
    configs = {
        f: sha(ROOT / f)
        for f in files
        if (ROOT / f) != FROZEN and f.endswith((".json", ".yaml", ".txt", ".in", ".toml", ".lock"))
    }
    if sha(ROOT / "app/models/face_landmarker.task") != MODEL_SHA256:
        raise RuntimeError("Landmarker digest mismatch")
    return dict(
        landmarker_sha256=MODEL_SHA256,
        scripts=code,
        configs=configs,
        config_sha256=digest(configs),
        weights={m: v["sha256"] for m, v in allowlist().items()},
    )


def verify_frozen(override=None):
    head = clean_head()
    manifest = read(FROZEN)
    if not manifest.get("heldout_permitted"):
        raise RuntimeError("Tuning gate blocked held-out access")
    git("ls-files", "--error-unmatch", str(FROZEN))
    receipt = read(ARCHIVE / manifest["tuning_run"] / "freeze_receipt.json")
    if "waivers" in manifest:
        verify_authorization(manifest, receipt)
        receipt = read(ARCHIVE / RECEIPT)
        if "bugfix_overrides" in manifest:
            if receipt != {"protocol_sha256": CRASH_FREEZE, "heldout_permitted": True}:
                raise RuntimeError("Original Architect receipt mismatch")
            if override is not None and override != RECOVERY_REASON:
                raise RuntimeError("Unexpected recovery reason")
            receipt = read(ARCHIVE / RECOVERY_RECEIPT)
    elif not all(g["passed"] for g in manifest["gate"].values()):
        raise RuntimeError("Tuning gate blocked held-out access")
    if receipt != {"protocol_sha256": sha(FROZEN), "heldout_permitted": True}:
        raise RuntimeError("Frozen file digest differs from the tuning receipt")
    current = hashes()
    for field in ("landmarker_sha256", "weights", "configs", "config_sha256", "scripts"):
        if current[field] != manifest["hashes"][field]:
            raise RuntimeError(f"Mismatch in frozen {field}")
    for rel, expected in manifest["evidence"].items():
        if sha(ROOT / rel) != expected:
            raise RuntimeError("Tuning evidence changed")
    if manifest["allowlist"] != allowlist():
        raise RuntimeError("Checkpoint manifest differs")
    return manifest, dict(git_commit=head, protocol_sha256=sha(FROZEN), **current)


@contextmanager
def exclusive(archive):
    """OS lock is released by the kernel even if a worker crashes."""
    with (archive / "phase5_heldout.guard").open("a+b") as f:
        if not f.tell():
            f.write(b"0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def unlocked(archive):
    if (archive / LOCK).exists():
        raise RuntimeError("Held-out evaluation already sealed")


def begin(archive, fingerprint, override=None):
    unlocked(archive)
    path = archive / ATTEMPTS
    history = (
        [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )
    old = history[-1]["fingerprint"] if history else None
    if (
        "protocol_sha256" in fingerprint
        and archive == ARCHIVE
        and "bugfix_overrides" in read(FROZEN)
    ):
        if not old:
            raise RuntimeError("Recovery requires a prior crash log")
        if old != fingerprint:
            if override != RECOVERY_REASON:
                raise RuntimeError("The recorded Architect override is required")
            prior = dict(
                git_commit=CRASH_COMMIT, protocol_sha256=CRASH_FREEZE, **prior_freeze()["hashes"]
            )
            if old != prior or any(e["fingerprint"] != prior for e in history):
                raise RuntimeError("Different prior attempt fingerprint")
    if old and old != fingerprint and not override:
        raise RuntimeError("Incomplete attempt requires exactly the same hashes")
    delta = {}
    if override is not None:
        if not override.strip() or old is None or old == fingerprint:
            raise ValueError("An override requires a prior crash, a changed commit and a reason")
        for key in old.keys() | fingerprint.keys():
            if old.get(key) != fingerprint.get(key):
                refreeze = (
                    key == "protocol_sha256"
                    and override == RECOVERY_REASON
                    and old[key] == CRASH_FREEZE
                    and fingerprint[key] == sha(FROZEN)
                    and old.get("git_commit") == CRASH_COMMIT
                )
                if key not in ("git_commit", "scripts") and not refreeze:
                    raise RuntimeError("Bug fixes cannot change frozen settings or checkpoints")
                delta[key] = dict(before=old[key], after=fingerprint[key])
        if "scripts" not in delta:
            raise ValueError("Override requires an actual code fix")
    event = dict(
        start_utc=utc(), fingerprint=fingerprint, architect_override=override, hash_delta=delta
    )
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(event, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return event


def complete(archive, subjects, finished, fingerprint, run):
    if len(set(subjects)) != 34 or sorted(subjects) != sorted(finished):
        raise RuntimeError("Incomplete held-out set, refusing to seal")
    save(
        archive / LOCK,
        dict(
            completed_utc=utc(),
            subjects=sorted(subjects),
            run=run.name,
            fingerprint=fingerprint,
            outputs={p.name: sha(p) for p in run.iterdir() if p.is_file()},
        ),
    )
