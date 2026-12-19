"""Webcam acquisition. Capture times are independent of preview and DSP speed."""

import logging
import math
from time import perf_counter

import cv2

LOG = logging.getLogger(__name__)


def _read_control(capture, prop):
    try:
        value = capture.get(prop)
        return value if value is not None and math.isfinite(value) else None
    except cv2.error:
        return None


def _set_control(capture, prop, value):
    try:
        return bool(capture.set(prop, value))
    except cv2.error:
        return False


def restore_white_balance(capture):
    """Request automatic WB before release, even after a partial control failure."""
    ok = _set_control(capture, cv2.CAP_PROP_AUTO_WB, 1.0)
    return ok and _read_control(capture, cv2.CAP_PROP_AUTO_WB) == 1.0


def _hold_dshow(capture, metadata):
    # Many DirectShow devices return -1 for the AE mode even with manual EV support.
    # Ask for the current exposure itself. An echoed setting is not proof of stability.
    current = _read_control(capture, cv2.CAP_PROP_EXPOSURE)
    wb_set = _set_control(capture, cv2.CAP_PROP_AUTO_WB, 0.0)
    exp_set = current is not None and _set_control(capture, cv2.CAP_PROP_EXPOSURE, current)
    exposure = _read_control(capture, cv2.CAP_PROP_EXPOSURE)
    wb = _read_control(capture, cv2.CAP_PROP_AUTO_WB)
    held = exp_set and exposure is not None and math.isclose(exposure, current, abs_tol=1e-4)
    fixed = wb_set and wb == 0.0
    if metadata is not None:
        metadata.update(
            auto_wb=wb if wb in (0, 1) else "unknown",
            exposure=exposure if exposure is not None else "unknown",
            auto_exposure_mode=_read_control(capture, cv2.CAP_PROP_AUTO_EXPOSURE),
            exposure_hold=held,
            isp_locked="readback_confirmed"
            if held and fixed
            else "partial"
            if held or fixed
            else "unconfirmed",
        )
    LOG.info("DSHOW exposure_hold=%s exposure=%s WB_disable=%s wb=%s", held, exposure, fixed, wb)
    return {"auto_exposure": held, "auto_white_balance": fixed}


def lock_auto_controls(capture, *, metadata=None) -> dict[str, bool]:
    """Report what the driver accepted and read back, not a physical guarantee."""
    try:
        backend = capture.getBackendName().upper()
    except cv2.error:
        backend = "UNKNOWN"
    # V4L2 exposes a menu (manual=1), possibly mapped to 0..1 by OpenCV.
    if backend == "DSHOW":
        return _hold_dshow(capture, metadata)
    exposure = 0.0
    if backend.startswith("V4L"):
        try:
            normalized = capture.get(cv2.CAP_PROP_MODE) == 1
        except cv2.error:
            normalized = False
        exposure = 0.25 if normalized else 1.0

    status = {}
    for label, prop, value in [
        ("auto_exposure", cv2.CAP_PROP_AUTO_EXPOSURE, exposure),
        ("auto_white_balance", cv2.CAP_PROP_AUTO_WB, 0.0),
    ]:
        try:
            accepted = capture.set(prop, value)
            actual = capture.get(prop)
            status[label] = bool(accepted) and math.isclose(actual, value, abs_tol=0.01)
            LOG.info(
                "%s %s lock %s (set=%s, readback=%s)",
                backend,
                label,
                "accepted" if status[label] else "unconfirmed",
                accepted,
                actual,
            )
        except cv2.error as exc:
            status[label] = False
            LOG.warning("%s %s lock failed: %s", backend, label, exc)
    return status


class Camera:
    def __init__(self, index=0):
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            self.close()
            raise RuntimeError(f"Could not open camera {index}. Check permissions and camera use.")

    def read(self):
        ok, frame = self.capture.read()
        timestamp = perf_counter()
        if not ok or frame is None or not frame.size:
            raise RuntimeError("Camera stopped delivering frames")
        return frame, timestamp

    def close(self):
        self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
