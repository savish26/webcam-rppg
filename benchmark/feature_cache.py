"""Local UBFC feature store. One detector pass produces all ROI/mask views."""

import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from app.core.face_roi import MODEL_SHA256, ROI_INDICES, FaceROI, measure_regions
from app.core.multi_roi import ROI_MODES
from app.core.quality_gate import reason_codes
from benchmark.datasets import Trace, _read_ubfc

CACHE = Path(__file__).parent / ".cache"
FIELDS = (
    "laplacian_var",
    "mean_y",
    "clipped_fraction",
    "skin_fraction",
    "velocity_widths_s",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def identity(record, skin, intervention):
    files = [record.path / n for n in ("vid.avi", "ground_truth.txt", "frame_times.txt")]
    inputs = [
        (str(f.resolve()), f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.exists()
    ]
    return dict(
        inputs=inputs,
        schema=1,  # Bump when changing the feature extraction or video preprocessing.
        skin=asdict(skin),
        transform=intervention,
        model=MODEL_SHA256,
        versions={p: version(p) for p in ("opencv-python", "av", "numpy", "scipy", "mediapipe")},
    )


def view_key(source, mode, masked):
    if mode not in ROI_MODES:
        raise ValueError("Unknown ROI mode")
    return digest([source, mode, masked])


def intervention_filter(record, spec):
    """Transform decoded BGR frames before face tracking. No processed video is saved."""
    name = spec["kind"]
    if name == "clean":
        return lambda frame: frame
    if name == "low_light":
        gain = spec["gain"]
        if not 0 < gain < 1:
            raise ValueError("Expected attenuation in (0,1)")
        lut = np.rint(np.arange(256) * gain).astype(np.uint8)
        return lambda frame: cv2.LUT(frame, lut)
    if name == "mjpeg":
        q = spec["quality"]
        if not 1 <= q < 100:
            raise ValueError("Invalid MJPEG quality")

        def roundtrip(frame):
            ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])
            if not ok:
                raise ValueError("JPEG encoding failed")
            return cv2.imdecode(data, cv2.IMREAD_COLOR)

        return roundtrip
    if name == "evm":
        from benchmark.ablations.evm import Magnifier

        evm = Magnifier(alpha=spec["alpha"], level=spec["level"])
        _read_ubfc(record.path, evm.observe)
        return evm.prepare()
    raise ValueError(f"Unknown video intervention {name}")


def extract(record, skin, spec):
    transform = intervention_filter(record, spec)
    quality, pixels, masked, plain = [], [], [], []
    missing = np.full(3, np.nan)

    def rgb(regions):
        return [regions[k].rgb if k in regions else missing for k in ROI_INDICES]

    with FaceROI(use_skin_mask=True, use_quality_gate=True, skin=skin) as tracker:

        def observe(frame, timestamp):
            frame = transform(frame)
            regions, landmarks = tracker.observe(frame, timestamp)
            raw = measure_regions(frame, landmarks) if landmarks is not None else {}
            stats = tracker.report.metrics
            quality.append([stats.get(k, np.nan) for k in FIELDS])
            pixels.append([tracker.pixel_counts[k] for k in ROI_INDICES])
            masked.append(rgb(regions))
            plain.append(rgb(raw))
            return missing

        t = _read_ubfc(record.path, observe).validate()
    return dict(
        frame_t=t.frame_t,
        ppg_t=t.ppg_t,
        ppg=t.ppg,
        hr=t.hr,
        duplicate_times=t.duplicate_times,
        clock=t.clock,
        sha256=t.fingerprint(record.path.parent),
        masked=np.asarray(masked),
        plain=np.asarray(plain),
        quality=np.asarray(quality, float),
        pixels=np.asarray(pixels),
    )


def cache_record(record, skin, spec, cache=CACHE, refresh=False):
    """Store numeric arrays only. Publish atomically, with stat-based invalidation."""
    signature = identity(record, skin, spec)
    source = digest(signature)
    path = cache / (source + ".npz")
    if refresh or not path.exists():
        arrays = extract(record, skin, spec)
        if signature != identity(record, skin, spec):
            raise ValueError("Recording changed during extraction")
        cache.mkdir(parents=True, exist_ok=True)
        views = {
            view_key(source, m, s): ("masked" if s else "plain")
            for m in ROI_MODES
            for s in (True, False)
        }
        with NamedTemporaryFile(dir=cache, delete=False) as f:
            temp = Path(f.name)
            np.savez_compressed(
                f,
                **arrays,
                source=source,
                views=json.dumps(views),
                signature=json.dumps(signature, sort_keys=True),
            )
        temp.replace(path)
        print(f"Extracted {spec['kind']} tuning subject {record.subject}", flush=True)
    return path


def read_features(path):
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if str(data["source"]) != path.stem or digest(json.loads(str(data["signature"]))) != path.stem:
        raise ValueError("Feature key mismatch")
    return data


def make_trace(data, mode, mask):
    key = view_key(str(data["source"]), mode, mask)
    colors = data[json.loads(str(data["views"]))[key]]
    valid = np.isfinite(colors).all(axis=-1)
    n = valid.sum(axis=1, keepdims=True)
    rgb = np.divide(np.nansum(colors, axis=1), n, out=np.full((len(n), 3), np.nan), where=n > 0)
    regions = {k: colors[:, i] for i, k in enumerate(ROI_INDICES)}
    return Trace(
        data["frame_t"],
        rgb,
        data["ppg_t"],
        data["ppg"],
        str(data["clock"]),
        [],
        regions=regions,
        hr=data["hr"],
        duplicate_times=int(data["duplicate_times"]),
    )


def gated_trace(trace, data, config, masked=True):
    """Replay frame rejection on raw features, without changing the clock or cache."""
    from dataclasses import replace

    lap, y, clipped, skin, velocity, yaw, pitch, roll = data["quality"].T
    pose = (np.abs(yaw) > config.max_rotation_deg) | (np.abs(roll) > config.max_rotation_deg)
    pose |= np.abs(pitch) > (config.max_pitch_deg or config.max_rotation_deg)
    missing = ~np.isfinite(lap)
    flags = dict(
        NO_FACE=missing,
        BLUR=lap < config.min_laplacian_var,
        LOW_LIGHT=y < config.min_mean_y,
        OVEREXPOSED=clipped > config.max_clipped_fraction,
        OCCLUDED_SKIN=(skin < config.min_skin_fraction) & masked,
        EXCESSIVE_ROTATION=pose,
        POSE_UNAVAILABLE=~missing & ~np.isfinite(yaw),
        EXCESSIVE_MOTION=velocity > config.max_velocity,
    )
    bad = np.logical_or.reduce(list(flags.values()))
    reasons = [()] * len(bad)
    codes = [()] * len(bad)
    for i in np.flatnonzero(bad):
        reasons[i] = tuple(k for k, flag in flags.items() if flag[i])
        axes = tuple(
            "head_pose_" + k
            for k, value, limit in (
                ("pitch", pitch[i], config.max_pitch_deg or config.max_rotation_deg),
                ("yaw", yaw[i], config.max_rotation_deg),
                ("roll", roll[i], config.max_rotation_deg),
            )
            if abs(value) > limit
        )
        codes[i] = reason_codes(reasons[i], axes)
    return replace(
        trace,
        rgb=np.where(bad[:, None], np.nan, trace.rgb),
        regions={k: np.where(bad[:, None], np.nan, v) for k, v in trace.regions.items()},
        frame_reasons=reasons,
        frame_codes=codes,
        diagnostics={k: int(f.sum()) for k, f in flags.items()},
    )
