"""Create a deterministic, non-human optical test pattern in UBFC recording format."""

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent / "mock_ubfc"


def generate(root=ROOT):
    subject = root / "subject1"
    subject.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4102)
    rates = np.array([72, 88, 110, 78, 96, 67])
    seconds = 20
    duration = len(rates) * seconds
    # Row three is the acquisition clock. The AVI transport clock is independent.
    t = np.arange(duration * 25) / 25.0
    t[1:] += rng.uniform(-0.004, 0.004, len(t) - 1)
    hr = rates[(t // seconds).astype(int)]
    phase = 2 * np.pi * np.cumsum(hr * np.diff(t, prepend=0)) / 60
    reference = np.sin(phase) + 0.13 * np.sin(2 * phase) + rng.normal(0, 0.018, len(t))
    optical = np.sin(phase - 0.45) + 0.09 * np.sin(2 * phase - 0.8)
    rgb = np.array([157, 112, 86]) + optical[:, None] * np.array([0.9, 4.3, 0.55])
    rgb += (0.9 * np.sin(2 * np.pi * 0.92 * t) + 0.7 * np.sin(t))[:, None]
    rgb += rng.normal(0, 0.35, rgb.shape)
    video = subject / "vid.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25.0, (80, 60))
    if not writer.isOpened():
        raise RuntimeError("FFV1 lossless AVI encoder unavailable")
    try:
        for colour in rgb:
            frame = np.full((60, 80, 3), np.rint(colour[::-1]), dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    np.savetxt(subject / "ground_truth.txt", [reference, hr, t], fmt="%.10f")
    info = {"source": "synthetic", "window_sec": seconds, "bpm": rates.tolist(), "seed": 4102}
    (root / "synthetic.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return video


if __name__ == "__main__":
    print(f"Synthetic test fixture: {generate()}")
