"""OpenCV-only preview. The HUD is drawn after the RGB samples have been read."""

from collections import deque

import cv2
import numpy as np

from .dsp import FS

INK = (29, 22, 14)
MINT = (186, 240, 80)
WHITE = (247, 248, 242)
MUTED = (198, 184, 165)
AMBER = (111, 203, 255)


class FrameRate:
    """Effective capture/processing throughput over the last second."""

    def __init__(self):
        self.times = deque()

    def update(self, time):
        self.times.append(time)
        while len(self.times) > 2 and self.times[1] <= time - 1:
            self.times.popleft()
        span = time - self.times[0]
        return (len(self.times) - 1) / span if span > 0 else 0.0


def _oscilloscope(canvas, bounds, result, now, interval, scale):
    x0, y0, x1, y1 = bounds
    for y in np.linspace(y0, y1, 5, dtype=int):
        cv2.line(canvas, (x0, y), (x1, y), (66, 57, 39), 1)
    for x in np.linspace(x0, x1, 17, dtype=int):
        cv2.line(canvas, (x, y0), (x, y1), (59, 49, 34), 1)
    if result is None:
        return
    # Reveal already computed samples between estimates. Never predict future samples.
    lag = max(0.0, interval - (now - result.timestamp))
    end = max(1, len(result.waveform) - round(lag * FS))
    pulse = result.waveform[max(0, end - int(4 * FS)) : end]
    if len(pulse) < 2:
        return
    center = (y0 + y1) / 2
    amplitude = max(np.max(np.abs(pulse)), 1e-12)
    xs = np.linspace(x0, x1, len(pulse))
    ys = center - (y1 - y0) * 0.47 * pulse / amplitude
    points = np.rint(np.column_stack((xs, ys))).astype(np.int32)
    cv2.polylines(canvas, [points], False, MINT, max(1, round(1.6 * scale)), cv2.LINE_AA)
    cv2.circle(canvas, points[-1], max(2, round(3 * scale)), MINT, -1, cv2.LINE_AA)


def render_preview(frame, regions, pipeline, fps, now):
    """Return a preview with a telemetry header and a translucent pulse strip."""
    height, width = frame.shape[:2]
    scale = width / 720

    def px(n):
        return round(n * scale)

    header, footer = px(78), min(px(118), height // 3)
    canvas = cv2.copyMakeBorder(frame, header, 0, 0, 0, cv2.BORDER_CONSTANT, value=INK)
    bottom = len(canvas)
    strip = canvas[-footer:]
    cv2.addWeighted(strip, 0.18, np.full_like(strip, INK), 0.82, 0, dst=strip)
    for region in regions.values():
        cv2.polylines(
            canvas, [region.polygon + (0, header)], True, MINT, max(1, px(1.8)), cv2.LINE_AA
        )

    def label(text, x, y, size=0.44, color=MUTED, weight=1):
        cv2.putText(
            canvas,
            text,
            (px(x), y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size * scale,
            color,
            max(1, px(weight)),
            cv2.LINE_AA,
        )

    report = pipeline.report
    rejected = report is not None and not report.is_valid
    result = pipeline.latest
    bpm = f"{result.display_bpm:.1f}" if result else "--"
    snr = f"{result.snr_db:+.1f}" if result else "--"
    for x, name, value in [
        (22, "PULSE  /  BPM", bpm),
        (208, "SNR  /  dB", snr),
        (386, "ALGORITHM", pipeline.algorithm),
        (579, "FPS", f"{fps:.1f}"),
    ]:
        label(name, x, px(23))
        label(value, x, px(60), 0.97, MINT if x == 22 else WHITE, 2)

    y = bottom - footer + px(24)
    if rejected:
        status = {
            "BLUR": "Hold still / focus camera",
            "EXCESSIVE_ROTATION": "Look toward the camera",
            "LOW_LIGHT": "Increase lighting",
            "OVEREXPOSED": "Reduce glare",
            "EXCESSIVE_MOTION": "Hold still",
            "OCCLUDED_SKIN": "Uncover face",
            "NO_FACE": "Center one face in view",
        }.get(report.warnings[0], "Adjust face position")
        if result:
            status = "Hold  /  " + status
    elif not regions:
        status = "Center one face in view"
    elif pipeline.duration < pipeline.min_sec:
        status = f"Collecting  {pipeline.duration:.1f} / {pipeline.min_sec:g} s"
    elif result is None:
        status = "Waiting for signal"
    else:
        status = (
            f"Pulse waveform   /   SQI {report.sqi_score_0_to_100:.0f}"
            if report
            else "Pulse waveform"
        )
    label(status, 22, y, 0.49, MINT if result and not rejected else AMBER)
    label("[A] Algorithm     [R] Reset     [Q] Quit", 392, y, 0.45, WHITE)
    _oscilloscope(
        canvas,
        (px(22), y + px(14), width - px(22), bottom - px(14)),
        result,
        now,
        pipeline.update_sec,
        scale,
    )
    return canvas
