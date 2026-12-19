"""Local MediaPipe Tasks VIDEO tracking and skin-colour sampling."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .quality_gate import QualityConfig, QualityGate, QualityReport
from .skin_mask import SkinConfig, skin_mask

DEFAULT_SKIN = SkinConfig()
DEFAULT_QUALITY = QualityConfig(max_pitch_deg=28.0)

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

# Subject's anatomical left and right, before any display mirroring.
ROI_INDICES = {
    "forehead": [69, 108, 151, 337, 299, 296, 336, 9, 107, 66],
    "left_cheek": [329, 348, 347, 346, 280, 411, 425, 266],
    "right_cheek": [100, 119, 118, 117, 50, 187, 205, 36],
}


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Only open a verified, manually provided local task file."""
    if not path.is_file():
        raise FileNotFoundError(f"Place the Face Landmarker task at {path}. See README.md.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
        raise RuntimeError(f"Invalid model checksum. Move {path} aside and retry.")
    return path


@dataclass(frozen=True)
class Region:
    rgb: np.ndarray
    polygon: np.ndarray
    pixel_count: int = 0


# Hull each contour separately. The two nasal contours exclude the nostril openings.
_connections = mp.tasks.vision.FaceLandmarksConnections
FEATURES = [
    sorted(
        {
            i
            for line in getattr(_connections, "FACE_LANDMARKS_" + name)
            for i in (line.start, line.end)
        }
    )
    for name in ("LEFT_EYE", "RIGHT_EYE", "LEFT_EYEBROW", "RIGHT_EYEBROW", "LIPS")
] + [[48, 64, 98, 97, 2, 49], [278, 294, 327, 326, 2, 279]]


def _pixels(landmarks, indices, size):
    return np.rint([(landmarks[i].x * size[0], landmarks[i].y * size[1]) for i in indices]).astype(
        np.int32
    )


def measure_regions(
    frame_bgr,
    landmarks,
    *,
    use_skin_mask=False,
    config=DEFAULT_SKIN,
    coverage=None,
    exposure_mask=None,
):
    """Measure RGB on supported skin, preserving unmasked exposure evidence for the gate."""
    height, width = frame_bgr.shape[:2]
    size = width - 1, height - 1
    regions = {}
    exclusions = []
    if use_skin_mask:
        for indices in FEATURES:
            if all(i < len(landmarks) and landmarks[i] is not None for i in indices):
                exclusions.append(cv2.convexHull(_pixels(landmarks, indices, size)).reshape(-1, 2))
    for name, indices in ROI_INDICES.items():
        coords = np.array([(landmarks[i].x, landmarks[i].y) for i in indices])
        if not np.isfinite(coords).all() or np.any((coords < 0) | (coords > 1)):
            if use_skin_mask:
                continue
            return {}
        pixels = np.rint(coords * size).astype(np.int32)
        hull = cv2.convexHull(pixels).reshape(-1, 2)
        if cv2.contourArea(hull) < 16:
            if use_skin_mask:
                continue
            return {}
        x, y, w, h = cv2.boundingRect(hull)
        offset = np.array([x, y], dtype=np.int32)
        patch = frame_bgr[y : y + h, x : x + w]
        if exposure_mask is not None:
            cv2.fillConvexPoly(exposure_mask, hull, 255)
        if use_skin_mask:
            mask = skin_mask(patch, hull - offset, [e - offset for e in exclusions], config)
        else:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, hull - offset, 255)
        count = cv2.countNonZero(mask)
        if coverage is not None:
            coverage[name] = count
        if count < (config.min_pixels if use_skin_mask else 1):
            continue
        b, g, r, _ = cv2.mean(patch, mask=mask)
        regions[name] = Region(np.array([r, g, b]), hull, count)
    return regions


class FaceROI:
    def __init__(
        self,
        *,
        use_skin_mask=True,
        use_quality_gate=True,
        skin=DEFAULT_SKIN,
        quality=DEFAULT_QUALITY,
    ):
        self.use_skin_mask = use_skin_mask
        self.use_quality_gate = use_quality_gate
        self.skin = skin
        self.gate = QualityGate(quality)
        self.report = None
        self.pixel_counts = {}
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model())),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self._tracker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def process(self, frame_bgr, timestamp: float) -> dict[str, Region]:
        regions, _ = self.observe(frame_bgr, timestamp)
        return regions if self.report is None or self.report.is_valid else {}

    def observe(self, frame_bgr, timestamp):
        """Expose pre-gate observations for offline calibration without another inference."""
        self._last_ms = max(self._last_ms + 1, int(timestamp * 1000))
        image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        )
        result = self._tracker.detect_for_video(image, self._last_ms)
        self.pixel_counts = dict.fromkeys(ROI_INDICES, 0)
        self.report = None
        if not result.face_landmarks:
            self.gate.reset()
            self.report = QualityReport(False, 0, ["NO_FACE"], {})
            return {}, None
        landmarks = result.face_landmarks[0]
        h, w = frame_bgr.shape[:2]
        exposure = np.zeros((h, w), np.uint8) if self.use_quality_gate else None
        regions = measure_regions(
            frame_bgr,
            landmarks,
            use_skin_mask=self.use_skin_mask,
            config=self.skin,
            coverage=self.pixel_counts,
            exposure_mask=exposure,
        )
        if not self.use_quality_gate:
            return regions, landmarks
        points = np.array([(p.x * (w - 1), p.y * (h - 1)) for p in landmarks])
        if not np.isfinite(points).all():
            self.gate.reset()
            self.report = QualityReport(False, 0, ["INVALID_LANDMARKS"], {})
            return {}, None
        x, y, cw, ch = cv2.boundingRect(np.clip(points, [0, 0], [w - 1, h - 1]).astype(np.int32))
        area = cv2.countNonZero(exposure)
        fraction = min(1.0, sum(r.pixel_count for r in regions.values()) / max(1, area))
        matrices = result.facial_transformation_matrixes
        self.report = self.gate.evaluate(
            frame_bgr[y : y + ch, x : x + cw],
            roi_mask=exposure[y : y + ch, x : x + cw],
            landmarks_px=points,
            timestamp=timestamp,
            transform=matrices[0] if matrices else None,
            require_pose=True,
            skin_fraction=fraction,
        )
        return regions, landmarks

    def close(self):
        self._tracker.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
