"""Measure one model and device at a time after preparing the tuning tracks."""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from benchmark.phase5.models import MANIFEST, allowlist, sha, skipped_models
from benchmark.phase5.profile import ENV, REPEATS, configure, hardware, run_profiles
from benchmark.phase5.tracks import ROOT, warm_all

SOURCES = [
    *map(
        Path,
        [
            "benchmark/phase5/" + name + ".py"
            for name in ("signals", "tracks", "models", "profile", "preflight")
        ],
    ),
    MANIFEST,
]


def hashes():
    return {p.name: sha(p) for p in SOURCES}


def main():
    folder = (
        ROOT
        / "experiments"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ_phase5a_profile")
    )
    folder.mkdir()
    print(folder, flush=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("Commit the measurement code first")
    os.environ.update(ENV)
    entries = allowlist()
    skipped = skipped_models(entries)
    for message in skipped:
        print(message, flush=True)
    warm_all()
    configure()
    system = hardware()
    print(system, flush=True)
    config = dict(
        hardware=system,
        git_commit=rev,
        hashes=hashes(),
        warmups=1,
        trials=REPEATS,
        checkpoints=entries,
        skipped=skipped,
        live_update="fixed 180-frame grid, discard previous partial tail, recompute last chunk",
        split="tuning",
    )
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    profiles = run_profiles(folder, system)
    if config["hashes"] != hashes():
        raise RuntimeError("Measurement code changed")
    (folder / "summary.json").write_text(
        json.dumps({**config, "profiles": profiles}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
