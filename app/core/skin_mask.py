"""Polygon-constrained YCrCb skin support. OpenCV orders channels Y, Cr, Cb."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SkinConfig:
    cr: tuple[int, int] = (133, 173)
    cb: tuple[int, int] = (77, 127)
    adaptive: bool = True
    min_pixels: int = 40

    def __post_init__(self):
        for lo, hi in (self.cr, self.cb):
            if not 0 <= lo <= hi <= 255:
                raise ValueError("Chroma bounds must be ordered within [0, 255]")
        if not isinstance(self.adaptive, bool):
            raise ValueError("adaptive must be a boolean")
        if type(self.min_pixels) is not int or self.min_pixels < 1:
            raise ValueError("min_pixels must be positive")


def skin_mask(frame_bgr, polygon=None, exclusions=(), config=SkinConfig()):
    """Return a uint8 support mask. All polygon vertices are in local pixel coordinates."""
    support = np.zeros(frame_bgr.shape[:2], np.uint8)
    if polygon is None:
        support.fill(255)
    else:
        cv2.fillPoly(support, [np.asarray(polygon, np.int32)], 255)
    # Fill separately so overlapping exclusion contours never punch holes in one another.
    for feature in exclusions:
        cv2.fillConvexPoly(support, np.asarray(feature, np.int32), 0)
    y, cr, cb = cv2.split(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb))
    visible = (support != 0) & (y >= 16) & (y <= 245)
    lo_r, hi_r = config.cr
    lo_b, hi_b = config.cb
    chroma = (cr >= lo_r) & (cr <= hi_r) & (cb >= lo_b) & (cb <= hi_b)
    if config.adaptive:
        # At low luminance chroma contracts towards neutral. Only learn from warm
        # pixels, never from the whole rectangle or an unbounded colour distribution.
        seed = (
            visible
            & (cr >= max(130, lo_r - 6))
            & (cr <= hi_r)
            & (cb >= lo_b)
            & (cb <= min(128, hi_b + 4))
            & (cr > cb)
        )
        if np.count_nonzero(seed) >= config.min_pixels:
            center_y = np.median(y[seed])
            visible &= y >= 0.40 * center_y
            if center_y < 120:
                center_r, center_b = np.median(cr[seed]), np.median(cb[seed])
                chroma |= seed & (np.abs(cr - center_r) <= 12) & (np.abs(cb - center_b) <= 12)
    return np.where(visible & chroma, np.uint8(255), np.uint8(0))
