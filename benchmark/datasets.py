"""Read synchronized optical traces without retaining decoded video in the harness."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import av
import cv2
import h5py
import numpy as np
from scipy.io import loadmat


@dataclass(frozen=True)
class Recording:
    subject: int
    session: str
    path: Path


@dataclass
class Trace:
    frame_t: np.ndarray
    rgb: np.ndarray
    ppg_t: np.ndarray
    ppg: np.ndarray
    clock: str
    files: list[Path]
    regions: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    duplicate_times: int = 0
    hr: np.ndarray | None = None
    frame_reasons: list[tuple[str, ...]] = field(default_factory=list)
    frame_codes: list[tuple[str, ...]] = field(default_factory=list)

    def validate(self):
        for name, t, values in [
            ("frame", self.frame_t, self.rgb),
            ("reference", self.ppg_t, self.ppg),
        ]:
            if t.ndim != 1 or len(t) != len(values) or len(t) < 2:
                raise ValueError(f"{name} timestamps must match the sample count")
            if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                raise ValueError(f"{name} timestamps must be finite and strictly increasing")
        if self.ppg.ndim != 1 or not np.isfinite(self.ppg).all():
            raise ValueError("Invalid reference waveform")
        if self.hr is not None and (
            self.hr.shape != self.ppg.shape or not np.isfinite(self.hr).all()
        ):
            raise ValueError("Invalid device HR row")
        if self.rgb.shape != (len(self.frame_t), 3):
            raise ValueError("Invalid optical samples")
        return self

    def fingerprint(self, root):
        """Hash all input bytes and relative paths without putting patient data in logs."""
        digest = hashlib.sha256()
        for file in self.files:
            digest.update(file.relative_to(root).as_posix().encode("utf-8") + b"\0")
            with file.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
        return digest.hexdigest()


def discover(root, dataset):
    if not root.is_dir():
        raise ValueError(f"Dataset directory not found: {root}")
    if (root / "synthetic.json").exists() != (dataset == "MOCK-UBFC"):
        raise ValueError(
            "Fixture marker and dataset disagree. Use the mock config only for the fixture."
        )
    records = []
    seen = set()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        pattern = r"(\d+)-(\d+)" if dataset == "PURE" else r"subject(\d+)"
        match = re.fullmatch(pattern, folder.name, re.I)
        if not match:
            continue
        subject = int(match[1])
        if dataset == "MMPD":
            paths = sorted(folder.glob("*.mat"))
            if not paths:
                raise ValueError(f"No MAT recordings in {folder}")
        else:
            paths = [folder]
        for path in paths:
            if path.resolve() != path.absolute():
                raise ValueError(f"Linked recording paths are ambiguous: {path}")
            session = "1"
            if dataset == "MMPD":
                name = re.fullmatch(r"p(\d+)_(\d+)", path.stem, re.I)
                if not name or int(name[1]) != subject:
                    raise ValueError(f"MAT file and subject directory disagree: {path}")
                session = str(int(name[2]))
            elif dataset == "PURE":
                session = str(int(match[2]))
            if (subject, session) in seen:
                raise ValueError(f"Duplicate subject/session: {path}")
            seen.add((subject, session))
            records.append(Recording(subject, session, path))
    if not records:
        raise ValueError(f"No {dataset} subjects found in {root}")
    return sorted(records, key=lambda r: (r.subject, int(r.session)))


def _read_ubfc(folder, sample):
    video, ref = folder / "vid.avi", folder / "ground_truth.txt"
    rows = np.loadtxt(ref)
    if rows.ndim != 2 or rows.shape[0] != 3:
        raise ValueError(f"Expected UBFC waveform, device HR and seconds rows in {ref}")
    ppg, hr, seconds = rows
    files = [video, ref]
    sidecar = folder / "frame_times.txt"
    samples, times = [], []
    # UBFC can contain two frame-aligned samples on one millisecond tick.
    # Preserve the first original pair. Never jitter duplicates into invented times.
    keep = np.r_[True, np.diff(seconds) != 0]
    if np.any(np.diff(seconds) < 0):
        raise ValueError("UBFC reference clock moves backward")
    decoded = 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        # Use acquisition times when one synchronized reference sample accompanies each frame.
        frame_t = None
        if sidecar.exists():
            frame_t, clock = np.loadtxt(sidecar, ndmin=1), "frame_times.txt"
            files.append(sidecar)
        elif stream.frames == len(seconds):
            frame_t, clock = seconds, "paired_ubfc_row_3"
        else:
            clock = "video_pts"
        for i, frame in enumerate(container.decode(stream)):
            decoded += 1
            if clock == "paired_ubfc_row_3" and not keep[i]:
                continue
            if frame_t is not None:
                if i >= len(frame_t):
                    raise ValueError("Missing frame timestamps")
                t = frame_t[i]
            elif frame.pts is not None and frame.time_base is not None:
                t = float(frame.pts * frame.time_base)
            else:
                raise ValueError("Missing presentation times. Provide frame_times.txt in seconds")
            times.append(t)
            samples.append(sample(frame.to_ndarray(format="bgr24"), t))
        if stream.frames and decoded != stream.frames:
            raise ValueError("Incomplete AVI decode")
        if frame_t is not None and decoded != len(frame_t):
            raise ValueError("AVI frame and timestamp counts differ")
    return Trace(
        np.array(times),
        np.array(samples),
        seconds[keep],
        ppg[keep],
        clock,
        files,
        duplicate_times=int((~keep).sum()),
        hr=hr[keep],
    )


def _read_pure(folder, sample):
    name = folder.name
    reference = folder / f"{name}.json"
    raw = json.loads(reference.read_text(encoding="utf-8-sig"))
    entries = raw.get("/FullPackage", raw.get("FullPackage"))
    if not entries:
        raise ValueError(f"Missing /FullPackage in {reference}")
    frames = []
    for path in (folder / name).glob("*.png"):
        match = re.fullmatch(r"(?:Image)?(\d+)", path.stem, re.I)
        if not match:
            raise ValueError(f"Missing PURE nanosecond timestamp in {path}")
        frames.append((int(match[1]), path))
    if not frames:
        raise ValueError(f"No PURE frames for {folder}")
    frames.sort()
    origin = frames[0][0]
    if any("Timestamp" not in e and "TimeStamp" not in e for e in entries):
        raise ValueError(f"Missing PURE reference timestamps in {reference}")
    ppg_t = np.array(
        [(int(e.get("Timestamp", e.get("TimeStamp"))) - origin) / 1e9 for e in entries]
    )
    ppg = np.array([float(e["Value"]["waveform"]) for e in entries])
    t = np.array([(ts - origin) / 1e9 for ts, _ in frames])
    rgb = []
    for (_, path), seconds in zip(frames, t, strict=True):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot read {path}")
        rgb.append(sample(image, seconds))
    return Trace(t, np.array(rgb), ppg_t, ppg, "pure_ns", [reference, *(p for _, p in frames)])


MMPD_NOMINAL_FPS = 30.0
NOMINAL_CLOCK = "nominal_fps_dataset_spec"


def _read_mmpd(path, sample, *, allow_nominal_fps=False):
    # v7.3 stores MATLAB dimensions in reverse order. Stream those frames one at a time.
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as mat:
            return _mat_trace(path, sample, mat, hdf=True, allow_nominal_fps=allow_nominal_fps)
    fields = ["video", "GT_ppg", "frame_times_s", "ppg_times_s"]
    return _mat_trace(
        path,
        sample,
        loadmat(path, variable_names=fields),
        hdf=False,
        allow_nominal_fps=allow_nominal_fps,
    )


def _mat_trace(path, sample, mat, hdf, *, allow_nominal_fps=False):
    files = [path]

    def read_clock(key):
        if key + "_s" in mat:
            return np.asarray(mat[key + "_s"], dtype=float).reshape(-1)
        sidecar = path.with_suffix("." + key + ".txt")
        if sidecar.is_file():
            files.append(sidecar)
            return np.loadtxt(sidecar, ndmin=1)
        return None

    t = read_clock("frame_times")
    ppg = np.asarray(mat["GT_ppg"], dtype=float).reshape(-1)
    ppg_t = read_clock("ppg_times")
    video = mat["video"]
    dims = video.shape[::-1] if hdf else video.shape
    if len(dims) != 4 or dims[-1] != 3:
        raise ValueError("Expected MMPD RGB video in (T,H,W,3) layout")
    clock = "mmpd_seconds"
    if t is None and ppg_t is not None and len(ppg_t) == len(ppg) == dims[0]:
        t = ppg_t
        clock = "mmpd_paired_ppg_seconds"
    if t is None:
        if allow_nominal_fps is not True or ppg_t is not None or len(ppg) != dims[0]:
            raise ValueError(
                f"Missing MMPD frame times for {path.name}. The nominal FPS option "
                "requires an explicitly enabled, untimed, frame-paired MMPD file."
            )
        t = np.arange(dims[0], dtype=float) / MMPD_NOMINAL_FPS
        clock = NOMINAL_CLOCK
        print(f"{path.name} timestamp_source={clock} ({MMPD_NOMINAL_FPS:g} Hz)")
    if ppg_t is None:
        if len(ppg) != len(t):
            raise ValueError("MMPD requires recorded ppg_times_s for unpaired reference samples")
        ppg_t = t
    if dims[0] != len(t):
        raise ValueError("Expected one MMPD RGB frame per timestamp")
    samples = []
    for i, timestamp in enumerate(t):
        frame = video[..., i].transpose(2, 1, 0) if hdf else video[i]
        if np.issubdtype(frame.dtype, np.floating):
            if not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError("Expected normalized floating point MMPD pixels")
            frame = np.rint(frame * 255).astype(np.uint8)
        if frame.dtype != np.uint8:
            raise ValueError("Unsupported MMPD pixel type")
        samples.append(sample(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), timestamp))
    return Trace(t, np.array(samples), ppg_t, ppg, clock, files)


def load_trace(record, dataset, *, vision=None, allow_nominal_fps=False):
    """Keep the per-region signals and the Phase 2 RGB mean on one frame clock."""
    from app.core.face_roi import ROI_INDICES, FaceROI, Region
    from app.core.skin_mask import SkinConfig, skin_mask

    settings = vision or {}
    series = {name: [] for name in ROI_INDICES}
    warnings = Counter()
    frame_reasons = []
    frame_codes = []
    scores = []
    counts = {name: [] for name in series}

    def collect(regions):
        for name, trace in series.items():
            trace.append(regions[name].rgb if name in regions else np.full(3, np.nan))
        if not regions:
            return np.full(3, np.nan)
        return np.mean([region.rgb for region in regions.values()], axis=0)

    if dataset == "MOCK-UBFC":
        if settings.get("use_quality_gate"):
            raise ValueError("The flat mock patch has no face or pose. Use the quality gate tests.")
        skin = settings.get("skin", SkinConfig())

        def colour_patch(frame, timestamp):
            # Three disjoint image strips exercise the same fusion interface without
            # pretending the test pattern contains a detected human face.
            regions = {}
            for name, part in zip(series, np.array_split(frame, 3, axis=1), strict=True):
                mask = skin_mask(part, config=skin) if settings.get("use_skin_mask") else None
                count = (
                    cv2.countNonZero(mask) if mask is not None else part.shape[0] * part.shape[1]
                )
                counts[name].append(count)
                if mask is None or count >= skin.min_pixels:
                    rgb = np.array(cv2.mean(part, mask=mask)[:3][::-1])
                    regions[name] = Region(rgb, np.empty((0, 2)), count)
            return collect(regions)

        result = _read_ubfc(record.path, colour_patch)
    else:
        with FaceROI(**settings) as tracker:
            start = None

            def sample(frame, timestamp):
                nonlocal start
                if start is None:
                    start = timestamp
                regions = tracker.process(frame, float(timestamp - start))
                report = getattr(tracker, "report", None)
                frame_reasons.append(tuple(report.warnings) if report else ())
                frame_codes.append(getattr(report, "reason_codes", ()))
                if report is not None:
                    warnings.update(report.warnings)
                    scores.append(report.sqi_score_0_to_100)
                for key, pixels in getattr(tracker, "pixel_counts", {}).items():
                    counts[key].append(pixels)
                return collect(regions)

            loader = {
                "UBFC-rPPG": _read_ubfc,
                "PURE": _read_pure,
                "MMPD": partial(_read_mmpd, allow_nominal_fps=allow_nominal_fps),
            }[dataset]
            result = loader(record.path, sample)

    result.frame_reasons = frame_reasons
    result.frame_codes = frame_codes
    result.regions = {name: np.asarray(samples) for name, samples in series.items()}
    result.diagnostics = {
        "warning_counts": dict(warnings),
        "mean_sqi": float(np.mean(scores)) if scores else None,
        "accepted_roi_frames": {
            name: int(np.isfinite(rows).all(axis=1).sum()) for name, rows in result.regions.items()
        },
        "median_roi_pixels": {
            name: float(np.median(pixels)) if pixels else None for name, pixels in counts.items()
        },
    }
    return result.validate()
