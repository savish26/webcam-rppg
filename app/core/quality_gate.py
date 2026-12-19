"""Per-frame quality checks. State contains only the last landmark coordinates and time."""

from dataclasses import dataclass

import cv2
import numpy as np

FRAME_CODES = {
    "BLUR": "blur",
    "LOW_LIGHT": "low_light",
    "OVEREXPOSED": "overexposed",
    "NO_FACE": "no_face",
    "INVALID_LANDMARKS": "invalid_landmarks",
    "OCCLUDED_SKIN": "low_skin_pixels",
    "POSE_UNAVAILABLE": "pose_unavailable",
    "EXCESSIVE_MOTION": "motion",
    "EXCESSIVE_ROTATION": "head_pose",
}


def reason_codes(warnings, axes=()):
    """Retain simultaneous causes while preserving the original warning vocabulary."""
    return tuple(
        code
        for w in warnings
        for code in (
            axes if w == "EXCESSIVE_ROTATION" and axes else (FRAME_CODES.get(w, w.lower()),)
        )
    )


@dataclass(frozen=True)
class QualityReport:
    is_valid: bool
    sqi_score_0_to_100: float
    warnings: list[str]
    metrics: dict
    pose_failures: tuple[str, ...] = ()

    @property
    def reason_codes(self):
        return reason_codes(self.warnings, self.pose_failures)

    @property
    def primary_reason(self):
        return next(iter(self.reason_codes), None)

    @property
    def all_reasons(self):
        return list(self.reason_codes)


@dataclass(frozen=True)
class QualityConfig:
    min_laplacian_var: float = 25.0
    min_mean_y: float = 40.0
    max_clipped_fraction: float = 0.10
    max_rotation_deg: float = 20.0
    max_pitch_deg: float | None = None
    max_velocity: float = 0.85  # face widths per second
    min_skin_fraction: float = 0.35

    def __post_init__(self):
        if not (
            0 < self.min_mean_y <= 255
            and 0 < self.max_clipped_fraction <= 1
            and 0 < self.min_skin_fraction <= 1
            and self.min_laplacian_var > 0
            and 0 < self.max_rotation_deg <= 180
            and (self.max_pitch_deg is None or 0 < self.max_pitch_deg <= 180)
            and self.max_velocity > 0
        ):
            raise ValueError("Invalid quality thresholds")


def pose_angles(transform):
    """Return yaw, pitch and roll in degrees for the face-to-camera rotation."""
    matrix = np.asarray(transform, dtype=float)
    if matrix.shape not in ((3, 3), (4, 4)) or not np.isfinite(matrix).all():
        raise ValueError("Invalid face transformation")
    # Strip similarity scale before decomposing Rz(roll) Ry(yaw) Rx(pitch).
    u, s, vt = np.linalg.svd(matrix[:3, :3])
    rotation = u @ vt
    if s[-1] < 1e-8 or np.linalg.det(rotation) < 0:
        raise ValueError("Invalid face rotation")
    pitch, yaw, roll = cv2.RQDecomp3x3(rotation)[0]
    return float(yaw), float(pitch), float(roll)


def frame_checks(
    cfg,
    sharpness,
    mean_y,
    clipped,
    skin_fraction,
    velocity,
    angles,
    *,
    has_pixels=True,
    require_pose=True,
):
    """Apply the original live comparisons, including the angle tolerance."""
    warnings = []
    if sharpness < cfg.min_laplacian_var:
        warnings.append("BLUR")
    if mean_y < cfg.min_mean_y:
        warnings.append("LOW_LIGHT")
    if clipped > cfg.max_clipped_fraction:
        warnings.append("OVEREXPOSED")
    if not has_pixels or skin_fraction < cfg.min_skin_fraction:
        warnings.append("OCCLUDED_SKIN")
    axes = ()
    rotation = 0.0
    if angles[0] is not None:
        ratios = (
            abs(angles[0]) / cfg.max_rotation_deg,
            abs(angles[1]) / (cfg.max_pitch_deg or cfg.max_rotation_deg),
            abs(angles[2]) / cfg.max_rotation_deg,
        )
        rotation = max(ratios)
        if rotation > 1 + 1e-8:
            warnings.append("EXCESSIVE_ROTATION")
            axes = tuple(
                "head_pose_" + axis
                for axis, ratio in zip(("yaw", "pitch", "roll"), ratios, strict=True)
                if ratio > 1 + 1e-8
            )
    elif require_pose:
        warnings.append("POSE_UNAVAILABLE")
    if velocity > cfg.max_velocity:
        warnings.append("EXCESSIVE_MOTION")
    return warnings, axes, rotation


class QualityGate:
    def __init__(self, config=QualityConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self._last = None

    def evaluate(
        self,
        face_bgr,
        *,
        roi_mask=None,
        landmarks_px=None,
        timestamp=None,
        transform=None,
        skin_fraction=1.0,
        require_pose=False,
    ) -> QualityReport:
        """Evaluate a face crop and its pre-mask luminance, plus image-space landmark motion."""
        cfg = self.config
        y = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(y, cv2.CV_64F).var())
        histogram = cv2.calcHist([y], [0], roi_mask, [256], [0, 256]).ravel()
        count = float(histogram.sum())
        mean_y = float(histogram @ np.arange(256) / count) if count else 0.0
        clipped = float(histogram[246:].sum() / count) if count else 0.0
        angles = (None, None, None)
        if transform is not None or require_pose:
            try:
                angles = pose_angles(transform)
            except ValueError:
                pass

        velocity = 0.0
        if landmarks_px is not None:
            points = np.asarray(landmarks_px, dtype=float)
            if timestamp is None or not np.isfinite(timestamp) or not np.isfinite(points).all():
                raise ValueError("Motion requires finite image landmarks and timestamp")
            if self._last is not None:
                previous, t = self._last
                dt = timestamp - t
                if dt <= 0:
                    raise ValueError("Motion timestamps must increase")
                width = max(1.0, float(np.ptp(previous[:, 0])))
                delta = np.linalg.norm(points[:, :2] - previous[:, :2], axis=1)
                velocity = float(np.median(delta) / (width * dt))
            self._last = (points.copy(), timestamp)
        warnings, axes, rotation = frame_checks(
            cfg,
            sharpness,
            mean_y,
            clipped,
            skin_fraction,
            velocity,
            angles,
            has_pixels=bool(count),
            require_pose=transform is not None or require_pose,
        )
        metrics = dict(
            laplacian_var=sharpness,
            mean_y=mean_y,
            clipped_fraction=clipped,
            skin_fraction=float(skin_fraction),
            velocity_widths_s=velocity,
            yaw_deg=angles[0],
            pitch_deg=angles[1],
            roll_deg=angles[2],
        )
        # The weakest factor controls the score. Half-scale marks each rejection boundary.
        margin = min(
            sharpness / cfg.min_laplacian_var,
            mean_y / cfg.min_mean_y,
            2 - clipped / cfg.max_clipped_fraction,
            skin_fraction / cfg.min_skin_fraction,
            2 - rotation,
            2 - velocity / cfg.max_velocity,
        )
        score = float(np.clip(50 * margin, 0, 100)) if "POSE_UNAVAILABLE" not in warnings else 0.0
        return QualityReport(not warnings, score, warnings, metrics, axes)
