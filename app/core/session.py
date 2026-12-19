"""Local provenance for live spectral SNR. No frame, RGB trace or BPM is written."""

import json
import logging
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import dsp
from .face_roi import MODEL_SHA256

ROOT = Path(__file__).resolve().parents[2]


def _git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, text=True, stderr=subprocess.PIPE, timeout=5
    ).strip()


def open_session(pipeline, locks, camera_index, directory=ROOT / "app" / "sessions"):
    """Start a new exclusive JSONL file for a real camera session only."""
    try:
        commit = _git("rev-parse", "--verify", "HEAD")
        dirty = bool(_git("status", "--porcelain", "--", "app", "pyproject.toml", "uv.lock"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Live SNR logging requires Git and a local project commit") from exc
    now = datetime.now(timezone.utc)
    config = {
        "source": "live_camera",
        "started_utc": now.isoformat(),
        "git_commit": commit,
        "dirty": dirty,
        "camera_index": camera_index,
        "driver_locks": locks,
        "model_sha256": MODEL_SHA256,
        "window_sec": pipeline.window_sec,
        "roi_mode": pipeline.roi_mode,
        "min_roi_snr_db": pipeline.min_roi_snr_db,
        "display_kalman": pipeline.stabilize,
        "vision": pipeline.vision_settings,
        "min_sec": pipeline.min_sec,
        "update_sec": pipeline.update_sec,
        "fs_hz": dsp.FS,
        "band_hz": [dsp.LOW_HZ, dsp.HIGH_HZ],
        "nfft": dsp.NFFT,
        "welch_segment_fraction": dsp.WELCH_FRACTION,
        "snr_half_width_hz": dsp.SNR_HALF_WIDTH_HZ,
    }
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / now.strftime("%Y%m%dT%H%M%S.%fZ.jsonl")
    logging.getLogger(__name__).info("Local SNR and configuration log: %s", path)
    stream = path.open("x", encoding="utf-8", buffering=1)
    stream.write(json.dumps(config) + "\n")
    return stream


def log_estimate(stream, estimate):
    record = {
        "monotonic_sec": estimate.timestamp,
        "algorithm": estimate.algorithm,
        "snr_db": estimate.snr_db if estimate.snr_db != float("inf") else "Infinity",
    }
    if estimate.roi_snr_db:
        record["roi_snr_db"] = {
            k: v if v != float("inf") else "Infinity" for k, v in estimate.roi_snr_db.items()
        }
        record["weights"] = estimate.weights
    stream.write(json.dumps(record, allow_nan=False) + "\n")
