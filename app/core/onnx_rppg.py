"""Experimental local analysis of one completed recording. No live engine or camera."""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from . import dsp
from .face_roi import FaceROI
from .quality_gate import QualityConfig

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/efficientphys_pure_fp32.onnx"
CHUNK = 180
FS = 30
SIZE = 72
NFFT = 4096


@dataclass(frozen=True)
class ScanResult:
    status: str
    reason: str = ""
    bpm: float | None = None
    fps: float | None = None
    model_seconds: float | None = None
    waveform: np.ndarray | None = None
    native_waveform: np.ndarray | None = None
    filtered: np.ndarray | None = None
    code: str | None = None


def square(frame, points, *, order="BGR"):
    """Match the locked benchmark crop, including rounding, padding and RGB order."""
    if order not in ("BGR", "RGB"):
        raise ValueError("Specify BGR or RGB")
    h, w = frame.shape[:2]
    coords = np.array([(p.x * w, p.y * h) for p in points])
    a, b = coords.min(axis=0), coords.max(axis=0)
    cx, cy = (a + b) / 2
    half = max(1, round(max(b - a) * 1.5 / 2))
    x, y = round(cx) - half, round(cy) - half
    cut = frame[max(y, 0) : y + 2 * half, max(x, 0) : x + 2 * half]
    cut = cv2.copyMakeBorder(
        cut,
        max(-y, 0),
        max(y + 2 * half - h, 0),
        max(-x, 0),
        max(x + 2 * half - w, 0),
        cv2.BORDER_REPLICATE,
    )
    patch = cv2.resize(cut, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(patch, cv2.COLOR_BGR2RGB) if order == "BGR" else patch


class Refusal(ValueError):
    def __init__(self, code, reason):
        super().__init__(reason)
        self.code = code


def _check_gap(t, limit, code):
    # Tolerate floating point round-off at the inclusive boundary.
    largest = float(np.diff(t).max(initial=0))
    if largest > limit + 1e-12:
        raise Refusal(code, f"{code}: {largest:.6f} s exceeds {limit:g} s.")


def clock(timestamps, seconds=None, *, start_sec=None, max_frame_gap_sec=0.5):
    """Effective FPS = (N - 1) / (t_last - t_first), before any interpolation."""
    t = np.asarray(timestamps, dtype=float)
    if t.ndim != 1 or len(t) < 2:
        raise Refusal("too_few_frames", "At least 180 recorded frames are required.")
    if not np.isfinite(t).all():
        raise Refusal("nonfinite_timestamp", "Expected finite capture timestamps.")
    dt = np.diff(t)
    if (dt == 0).any():
        raise Refusal(
            "duplicate_timestamp", "Duplicate timestamps. Expected strictly increasing times."
        )
    if (dt < 0).any() or t[-1] <= t[0]:
        raise Refusal("nonmonotonic_timestamp", "Expected strictly increasing capture timestamps.")
    if max_frame_gap_sec not in (0.5, 1.0):
        raise Refusal("invalid_gap_limit", "Only the default or explicit benchmark limit is valid.")
    fps = float((len(t) - 1) / (t[-1] - t[0]))
    if fps < 25.0:
        raise Refusal("low_fps", f"Measured {fps:.6f} fps. At least 25.0 fps is required.")
    if len(t) < CHUNK:
        raise Refusal("too_few_frames", "At least 180 recorded frames are required.")
    _check_gap(t, max_frame_gap_sec, "capture_frame_gap_exceeded")
    start = t[0] if start_sec is None else start_sec
    duration = len(t) / fps if seconds is None else seconds
    if not np.isfinite([start, duration]).all() or duration <= 0:
        raise Refusal("invalid_duration", "Invalid window start or duration.")
    if seconds is not None:
        if start_sec is None:
            incomplete = abs(len(t) / fps - seconds) > 1 / 25 + 1e-8
        else:
            incomplete = not (
                0 <= t[0] - start <= max_frame_gap_sec
                and 0 < start + seconds - t[-1] <= max_frame_gap_sec
            )
        if incomplete:
            raise Refusal("invalid_duration", "Timestamps do not cover the requested duration.")
    count = round(duration * FS)
    if not 28 <= count <= NFFT:
        raise Refusal("invalid_duration", "Recording must span 28 to 4096 samples at 30 Hz.")
    return t, fps, start + np.arange(count) / FS


def native_faces(crops, seen, t, max_frame_gap_sec=0.5):
    """Leave observed crops untouched. Fill only short losses, as in Phase 5A."""
    mask = np.asarray(seen, dtype=bool)
    if mask.shape != t.shape or len(crops) != len(t):
        raise Refusal("length_mismatch", "Expected one tracking flag and crop per timestamp.")
    valid = np.flatnonzero(mask)
    if len(valid) < 2:
        raise Refusal("no_face", "No tracked face pair in this recording.")
    _check_gap(t[valid], max_frame_gap_sec, "face_dropout_gap_exceeded")
    if len(valid) == len(t):
        return crops
    i = np.arange(len(t))
    k = np.searchsorted(valid, i).clip(0, len(valid) - 1)
    a, b = valid[(k - 1).clip(0)], valid[k]
    return crops[np.where(abs(a - i) <= abs(b - i), a, b)]


def prepare(crops):
    """Fit one scalar mean and SD over all channels and frames of the complete window."""
    # Own the buffer even for float32 inputs. Finish the SD reduction before
    # centering so its scratch space never overlaps another clip-sized temporary.
    x = np.array(crops, dtype=np.float32, copy=True)
    scale = max(float(x.std()), 1e-7)
    x -= x.mean()
    x /= scale
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


CONTRACT = {
    "input": {"name": "frames", "shape": [CHUNK, 3, SIZE, SIZE], "dtype": "float32"},
    "output": {"name": "diff", "shape": [CHUNK, 1], "dtype": "float32"},
}
CPU = "CPUExecutionProvider"


def verified_bytes(path):
    """Check integrity. A matching sidecar cannot authenticate the source of both files."""
    sidecar = path.with_suffix(".onnx.json")
    if not sidecar.is_file():
        raise ValueError(f"Missing export manifest {sidecar.name}")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("filename") != path.name:
        raise ValueError("Manifest filename mismatch")
    if manifest.get("bytes") != path.stat().st_size:
        raise ValueError("ONNX file size mismatch")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest.get("sha256"):
        raise ValueError("ONNX SHA-256 mismatch")
    if any(manifest.get(key) != value for key, value in CONTRACT.items()):
        raise ValueError("Manifest tensor contract mismatch")
    versions = manifest.get("versions")
    if (
        not isinstance(versions, dict)
        or versions.get("opset") != 17
        or not all(
            isinstance(versions.get(k), str) and versions[k]
            for k in ("torch", "onnx", "onnxruntime")
        )
    ):
        raise ValueError("Missing export versions or unexpected opset")
    return payload


def load_session(path, threads=4, *, expected_sha256=None):
    if not Path(path).is_file():
        raise FileNotFoundError(f"Missing local ONNX model at {path}. Export it locally first.")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("Install the optional onnx extra to enable ONNX Runtime.") from exc
    payload = verified_bytes(Path(path))
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Model changed after confirmation. Verify and approve its new hash.")
    if threads != 4:
        raise ValueError("This CPU profile requires four intra-op threads.")
    if CPU not in ort.get_available_providers():
        raise ValueError("CPUExecutionProvider required")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(payload, options, providers=[CPU])
    session.disable_fallback()
    if session.get_providers() != [CPU]:
        raise ValueError("Only CPUExecutionProvider is supported")
    for key, tensors in (("input", session.get_inputs()), ("output", session.get_outputs())):
        spec = CONTRACT[key]
        if (
            len(tensors) != 1
            or tensors[0].name != spec["name"]
            or tensors[0].shape != spec["shape"]
            or tensors[0].type != "tensor(float)"
        ):
            raise ValueError(f"Invalid {key} tensor name, shape or dtype")
    logging.getLogger(__name__).info(
        "ONNX %s intra_op_num_threads=%d inter_op_num_threads=%d",
        CPU,
        options.intra_op_num_threads,
        options.inter_op_num_threads,
    )
    return session


def predict_raw(session, x):
    """One fixed graph call per chunk. The graph contains the repeated last frame."""
    if len(x) < CHUNK:
        raise ValueError("A full 180-frame chunk is required.")
    parts = []
    for i in range(0, len(x), CHUNK):
        start = min(i, len(x) - CHUNK)
        (out,) = session.run(["diff"], {"frames": x[start : start + CHUNK]})
        parts.append(out[i - start :, 0])
    return np.concatenate(parts)


def reconstruct(raw, t, grid):
    """Integrate the native differences once, then align the one-dimensional pulse."""
    if len(raw) != len(t) or not np.isfinite(raw).all():
        raise Refusal("invalid_output", "Need one finite difference per native timestamp.")
    native = np.cumsum(raw, dtype=float)
    return native, np.interp(grid, t, native)


def bpm_from_filtered(band):
    """Single-segment Welch peak. Constant PSD scaling cancels in the argmax."""
    if not np.isfinite(band).all() or np.ptp(band) <= 1e-12 or len(band) > NFFT:
        raise dsp.NoSignalError("No supported finite pulse.")
    spectrum = np.fft.rfft(band * np.hanning(len(band) + 1)[:-1], n=NFFT)
    freq = np.fft.rfftfreq(NFFT, 1 / FS)
    keep = (freq >= 0.70) & (freq <= 3.0)
    return float(60 * freq[keep][np.argmax(abs(spectrum[keep]) ** 2)])


class RecordedScan:
    """Opt in explicitly. Each call consumes one finite clip, yielding only a final result."""

    def __init__(self, *, enabled=False, model_path=DEFAULT_MODEL, threads=4, expected_sha256=None):
        self.session = None
        self.problem = ScanResult("disabled", "Experimental recorded scans are off by default.")
        if enabled:
            try:
                self.session = load_session(model_path, threads, expected_sha256=expected_sha256)
            except ValueError as exc:
                self.problem = ScanResult("refused", str(exc))
            except Exception as exc:
                # Native runtime exceptions depend on the installed provider and ABI.
                self.problem = ScanResult("unavailable", str(exc))

    def _tracker(self):
        return FaceROI(quality=QualityConfig(max_pitch_deg=28.0))

    def analyze_crops(
        self, crops, seen, timestamps, *, seconds=None, start_sec=None, max_frame_gap_sec=0.5
    ):
        """Analyze one completed native crop buffer. A 1 s limit is for audit runs only."""
        if self.session is None:
            return self.problem
        try:
            t, fps, grid = clock(
                timestamps, seconds, start_sec=start_sec, max_frame_gap_sec=max_frame_gap_sec
            )
            x = prepare(native_faces(crops, seen, t, max_frame_gap_sec))
            start = perf_counter()
            raw = predict_raw(self.session, x)
            elapsed = perf_counter() - start
            native, wave = reconstruct(raw, t, grid)
            band = dsp.bandpass(wave)
            return ScanResult(
                "ok",
                bpm=bpm_from_filtered(band),
                fps=fps,
                model_seconds=elapsed,
                native_waveform=native,
                waveform=wave,
                filtered=band,
            )
        except ValueError as exc:
            return ScanResult("refused", str(exc), code=getattr(exc, "code", "no_signal"))

    def analyze(self, frames_bgr, timestamps, *, seconds=None, max_frame_gap_sec=0.5):
        if self.session is None:
            return self.problem
        try:
            t, _, _ = clock(timestamps, seconds, max_frame_gap_sec=max_frame_gap_sec)
            crops = np.zeros((len(t), SIZE, SIZE, 3), np.uint8)
            seen = np.zeros(len(t), bool)
            # Never retain a caller's frame while requesting its successor.
            stream = iter(frames_bgr)
            with self._tracker() as tracker:
                for i, ts in enumerate(t):
                    frame = next(stream, None)
                    if frame is None:
                        raise ValueError("Fewer frames than timestamps.")
                    _, points = tracker.observe(frame, ts)
                    if points:
                        crops[i] = square(frame, points)
                        seen[i] = True
                    del frame
                if next(stream, None) is not None:
                    raise ValueError("More frames than timestamps.")
            return self.analyze_crops(
                crops, seen, t, seconds=seconds, max_frame_gap_sec=max_frame_gap_sec
            )
        except (ValueError, cv2.error) as exc:
            return ScanResult("refused", str(exc), code=getattr(exc, "code", "invalid_frames"))
        except (OSError, RuntimeError) as exc:
            return ScanResult("unavailable", str(exc))
