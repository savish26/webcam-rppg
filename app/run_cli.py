"""Local webcam rPPG preview. Run as python -m app.run_cli or python app/run_cli.py."""

import argparse
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.camera import Camera, lock_auto_controls
from app.core.face_roi import DEFAULT_QUALITY, DEFAULT_SKIN, FaceROI
from app.core.multi_roi import ROI_MODES
from app.core.pipeline import ALGORITHMS, PulsePipeline
from app.core.preview import FrameRate, render_preview
from app.core.quality_gate import QualityReport
from app.core.session import log_estimate, open_session

WINDOW = "Heart Project | Local rPPG"


def smoke_test():
    """Exercise the real VIDEO task and preview without device access or a GUI."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    with FaceROI() as tracker:
        regions = tracker.process(frame, 0.0)
        regions = tracker.process(frame, 0.04)
    preview = render_preview(frame, regions, PulsePipeline(), 0.0, 0.04)
    if regions or preview.size == 0:
        raise RuntimeError("Unexpected result on blank-frame smoke test")
    print("PASS: Face Landmarker VIDEO and OpenCV preview on blank frames. No webcam opened.")


def run_preview(args, pipeline):
    fps = FrameRate()
    # Finish any model download before opening the camera.
    vision = {
        key: getattr(args, key)
        for key in ("use_skin_mask", "use_quality_gate")
        if hasattr(args, key)
    }
    with FaceROI(**vision) as tracker, Camera(args.camera) as camera:
        pipeline.vision_settings = {
            **vision,
            "skin": asdict(DEFAULT_SKIN),
            "quality_gate": asdict(DEFAULT_QUALITY),
        }
        locks = lock_auto_controls(camera.capture) if args.lock_controls else None
        with open_session(pipeline, locks, args.camera) as session:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            try:
                while True:
                    frame, timestamp = camera.read()
                    regions = tracker.process(frame, timestamp)
                    samples = {name: r.rgb for name, r in regions.items()}
                    report = tracker.report
                    estimate = pipeline.update_regions(
                        timestamp, samples, report if isinstance(report, QualityReport) else None
                    )
                    if estimate is not None:
                        log_estimate(session, estimate)
                    canvas = render_preview(
                        frame, regions, pipeline, fps.update(timestamp), timestamp
                    )
                    cv2.imshow(WINDOW, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    if key in (ord("a"), ord("A")):
                        pipeline.cycle_algorithm()
                    elif key in (ord("r"), ord("R")):
                        pipeline.reset()
            finally:
                cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local webcam pulse preview using classical rPPG.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0)")
    parser.add_argument("--algorithm", type=str.upper, choices=ALGORITHMS, default="POS")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--roi-mode", choices=ROI_MODES, default="dynamic_snr_weighted")
    parser.add_argument("--min-roi-snr-db", type=float, default=0.0)
    parser.add_argument("--use-skin-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-quality-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stabilize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-sec", type=float, default=5.0)
    parser.add_argument(
        "--lock-controls",
        action="store_true",
        help="Request manual exposure and white balance from the camera driver",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Load model and render blank frames without opening a webcam or window",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        pipeline = PulsePipeline(
            args.algorithm,
            args.window_sec,
            args.min_sec,
            roi_mode=args.roi_mode,
            min_roi_snr_db=args.min_roi_snr_db,
            stabilize=args.stabilize,
            use_quality_gate=args.use_quality_gate,
        )
        if args.smoke:
            smoke_test()
        else:
            run_preview(args, pipeline)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, cv2.error) as exc:
        logging.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
