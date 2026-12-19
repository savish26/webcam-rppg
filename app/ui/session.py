"""Local capture negotiation, acquisition clock and explicit summary-only export."""

import csv
import hashlib
import math
import subprocess
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2

ROOT = Path(__file__).resolve().parents[2]
FIELDS = (
    "timestamp_sec",
    "engine",
    "live_bpm",
    "sqi",
    "primary_reason",
    "all_reasons",
    "effective_fps",
    "scan_seconds",
    "pos_bpm",
    "efficientphys_bpm",
    "disagreement_warning",
    "scan_code",
    "scan_message",
    "region_mode",
    "frame_reasons",
    "window_reasons",
    "buffer_sec",
    "yaw_deg",
    "pitch_deg",
    "roll_deg",
    "mean_y",
    "skin_fraction",
    "snr_timestamp_sec",
    "snr_floor_db",
    "forehead_snr_db",
    "left_cheek_snr_db",
    "right_cheek_snr_db",
    "combined_snr_db",
    "forehead_px",
    "left_cheek_px",
    "right_cheek_px",
    "matched_snr_timestamp_sec",
    "matched_checks",
    "regional_passes",
    "combined_passes",
)
UNCOMPRESSED = ("YUY2", "NV12")


def source_hash():
    """Identify local app edits even when two runs share the same Git HEAD."""
    digest = hashlib.sha256()
    package = ROOT / "app"
    for folder in (package, package / "core", package / "ui"):
        for path in sorted(folder.glob("*.py")):
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def version():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            timeout=2,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "heart-project 0.1.0"


def camera_name(index):
    """OpenCV omits friendly names. Avoid guessing between multiple Windows cameras."""
    if sys.platform == "win32" and index == 0:
        import winreg

        key = (
            r"SYSTEM\CurrentControlSet\Control\DeviceClasses\{e5323777-f976-4f5b-9b55-b94699c46e44}"
        )
        names = set()
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as devices:
                for i in range(winreg.QueryInfoKey(devices)[0]):
                    part = winreg.EnumKey(devices, i).split("#")
                    if len(part) < 5:
                        continue
                    path = "SYSTEM\\CurrentControlSet\\Enum\\" + "\\".join(part[-4:-1])
                    try:
                        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as device:
                            names.add(winreg.QueryValueEx(device, "FriendlyName")[0])
                    except OSError:
                        continue
        except OSError:
            pass
        if len(names) == 1:
            return names.pop()
    return f"Camera {index} (name unreported)"


def is_lossy(codec):
    return codec.upper() in {
        "MJPG",
        "JPEG",
        "MJPE",
        "H264",
        "AVC1",
        "X264",
        "H265",
        "HEVC",
        "MP4V",
        "XVID",
        "DIVX",
        "VP80",
        "VP90",
    }


def fourcc(number):
    if math.isfinite(number) and 0 < number < 2**32:
        chars = int(number).to_bytes(4, "little").decode("ascii", errors="replace")
        if chars.isascii() and chars.isprintable():
            return chars
    return "Unknown"


def read_frame(cap):
    ok, frame = cap.read()
    t = perf_counter()
    if not ok or frame is None or not frame.size:
        raise RuntimeError("No frames from camera. Check permissions or close other camera apps.")
    return frame, t


def open_camera(index, factory=None, *, alternate=None):
    """Try verified raw formats first, including DirectShow when Windows defaults fail."""
    prefer_directshow = factory is None and sys.platform == "win32"
    if factory is None:
        factory = cv2.VideoCapture
        if sys.platform == "win32" and alternate is None:

            def directshow(device):
                return cv2.VideoCapture(device, cv2.CAP_DSHOW)

            alternate = directshow
    backends = [factory] if alternate is None else [factory, alternate]
    if prefer_directshow:
        backends.reverse()
    attempts = [(fmt, backend) for fmt in UNCOMPRESSED for backend in backends]
    attempts.append(("default", factory))
    for request, backend in attempts:
        try:
            cap = backend(index)
        except cv2.error:
            continue
        accepted = False
        try:
            if not cap.isOpened():
                continue
            direct = cap.getBackendName() == "DSHOW" and request == "YUY2"
            if direct:
                # Resolution changes can silently switch this backend to MJPG.
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
            if request != "default" and not cap.set(
                cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*request)
            ):
                continue
            frame, _ = read_frame(cap)
            actual = fourcc(cap.get(cv2.CAP_PROP_FOURCC))
            if request != "default" and actual != request:
                continue
            height, width = frame.shape[:2]
            if direct and (width, height) != (640, 480):
                continue
            rate = cap.get(cv2.CAP_PROP_FPS)
            bitrate = cap.get(cv2.CAP_PROP_BITRATE)
            metadata = dict(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                app_git_version=version(),
                app_source_sha256=source_hash(),
                camera_name=camera_name(index),
                camera_index=index,
                backend=cap.getBackendName(),
                requested_fourcc=request,
                negotiated_fourcc=actual,
                resolution=f"{width}x{height}",
                requested_fps=30 if direct else "default",
                reported_fps=rate if rate > 0 else "unknown",
                auto_wb="unknown",
                exposure="unknown",
                isp_locked="pending" if cap.getBackendName() == "DSHOW" else "unsupported_backend",
                bitrate_kbps=bitrate if bitrate > 0 else "unknown",
                window_sec=10,
            )
            accepted = True
            return cap, metadata
        except (cv2.error, RuntimeError):
            continue
        finally:
            if not accepted:
                cap.release()
    raise RuntimeError(f"Cannot open camera {index}. Check permissions or close other camera apps.")


class Rate:
    def __init__(self):
        self.times = deque(maxlen=90)

    def update(self, t):
        self.times.append(t)
        span = t - self.times[0]
        return (len(self.times) - 1) / span if span > 0 else 0.0


def export_csv(path, metadata, rows):
    """Only the explicit export action writes session data. No image or raw signal fields."""
    if not rows:
        raise ValueError("Run a camera session before exporting.")
    header = dict(
        metadata, active_engine=rows[-1]["engine"], effective_fps=rows[-1]["effective_fps"]
    )
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        for key, value in header.items():
            writer.writerow(["# " + key, value])
        out = csv.DictWriter(f, fieldnames=FIELDS)
        out.writeheader()
        out.writerows(rows)
