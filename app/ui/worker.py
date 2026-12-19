"""Single-owner capture and computation. The GUI polls a one-item preview mailbox."""

from collections import deque
from queue import SimpleQueue
from threading import Event

import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from app.core.camera import lock_auto_controls, restore_white_balance
from app.core.face_roi import DEFAULT_QUALITY, ROI_INDICES, FaceROI
from app.core.multi_roi import pool_skin_pixels
from app.core.onnx_rppg import Refusal
from app.core.pipeline import PulsePipeline

from . import session
from .scan import MODEL, Clip, load_scanner

LIVE = ("POS", "CHROM", "OMIT")


class LiveTrack:
    """One independent live buffer. A rejection never borrows the other track's BPM."""

    def __init__(self, algorithm):
        self.pipeline = PulsePipeline(algorithm, roi_mode="dynamic_snr_weighted")
        self.causes = ()

    def update(self, t, samples, report, *, check_due=True):
        p = self.pipeline
        p.update_regions(t, samples, report, check_due=check_due)
        if p.latest is not None or p.duration < p.min_sec:
            self.causes = ()
        elif report.is_valid and p.window_reasons:
            self.causes = p.window_reasons


class Stream:
    """Compare regional and spatially averaged signals on one unmirrored acquisition."""

    def __init__(self, algorithm, average=False):
        if algorithm not in LIVE:
            raise ValueError("Unsupported live engine")
        self.average = average
        self.regional = LiveTrack(algorithm)
        self.combined = LiveTrack(algorithm)
        self.last_partial = -np.inf
        self.matched = 0
        self.regional_passes = 0
        self.combined_passes = 0

    @property
    def pipeline(self):
        return (self.combined if self.average else self.regional).pipeline

    def comparison(self, t):
        regional = self.regional.pipeline
        combined = self.combined.pipeline
        # Never compare across distinct analysis endpoints or different frame support.
        # The last partial frame must have aged out of the whole analysis interval.
        aligned = (
            regional.snr_timestamp is not None
            and regional.snr_timestamp == combined.snr_timestamp
            and regional.duration == combined.duration
            and self.last_partial < regional.snr_timestamp - regional.window_sec
            and regional.roi_snr_db.keys() == ROI_INDICES.keys()
            and "combined" in combined.roi_snr_db
        )
        if aligned and regional.snr_timestamp == t:
            self.matched += 1
            self.regional_passes += int(regional.latest is not None)
            self.combined_passes += int(combined.latest is not None)
        return dict(
            matched_snr_timestamp_sec=regional.snr_timestamp if aligned else None,
            matched_checks=self.matched,
            regional_passes=self.regional_passes,
            combined_passes=self.combined_passes,
        )

    def observe(self, tracker, frame, t, fps, clip):
        regions, points = tracker.observe(frame, t)
        report = tracker.report
        rgb = {k: r.rgb for k, r in regions.items()}
        if clip is not None:
            clip.append(t, frame, points, rgb, report.is_valid)
        pooled = {}
        weighted = pool_skin_pixels(regions, ROI_INDICES)
        if weighted is not None:
            pooled["combined"] = weighted
        elif report.is_valid and rgb:
            self.last_partial = t
        self.regional.update(t, rgb, report)
        self.combined.update(t, pooled, report, check_due=self.regional.pipeline.snr_timestamp == t)
        pair = self.comparison(t)
        active = self.combined if self.average else self.regional
        p = active.pipeline
        samples = pooled if self.average else rgb
        frame_codes = report.all_reasons
        if not samples and not frame_codes:
            frame_codes = ["missing_region" if self.average else "low_skin_pixels"]
        window_codes = list(dict.fromkeys([*p.window_reasons, *active.causes]))
        reasons = list(dict.fromkeys([*frame_codes, *window_codes]))
        estimate = p.latest if not reasons else None
        scores = p.roi_snr_db
        if pair["matched_snr_timestamp_sec"] is not None:
            scores = {**self.regional.pipeline.roi_snr_db, **self.combined.pipeline.roi_snr_db}
        row = dict(
            timestamp_sec=t,
            engine=p.algorithm,
            sqi=round(report.sqi_score_0_to_100, 1),
            effective_fps=round(fps, 3),
            live_bpm=estimate.display_bpm if estimate else None,
            primary_reason=reasons[0] if reasons else "",
            all_reasons="|".join(reasons),
            region_mode="combined" if self.average else "dynamic",
            frame_reasons="|".join(frame_codes),
            window_reasons="|".join(window_codes),
            buffer_sec=round(p.duration, 3),
            snr_floor_db=p.min_roi_snr_db,
            snr_timestamp_sec=p.snr_timestamp,
            **pair,
            **{
                name + "_px": regions[name].pixel_count
                if name in regions and hasattr(regions[name], "pixel_count")
                else 0
                for name in ROI_INDICES
            },
            **{f"{k}_snr_db": v for k, v in scores.items()},
            **{
                k: report.metrics.get(k)
                for k in ("yaw_deg", "pitch_deg", "roll_deg", "mean_y", "skin_fraction")
            },
        )
        image = QImage(
            frame.data,
            frame.shape[1],
            frame.shape[0],
            frame.strides[0],
            QImage.Format.Format_BGR888,
        ).copy()
        return image, row, estimate, p.duration


class Worker(QThread):
    opened = Signal(object)
    failure = Signal(str)
    approval = Signal(str, str)
    scan_state = Signal(str)
    completion = Signal(object, str)

    def __init__(
        self,
        index,
        algorithm,
        store,
        *,
        camera=session.open_camera,
        tracker=FaceROI,
        stabilize_isp=True,
    ):
        super().__init__()
        self.index = index
        self.engine = algorithm
        self.stabilize_isp = stabilize_isp
        self._control_attempted = False
        self.store = store
        self.camera = camera
        self.tracker = tracker
        self.commands = SimpleQueue()
        self.preview = deque(maxlen=1)
        self.rows = []
        self.metadata = {}
        self.answered = Event()
        self.accepted = False

    def confirm(self, path, digest):
        self.answered.clear()
        self.approval.emit(str(path), digest)
        while not self.answered.wait(0.1):
            if self.isInterruptionRequested():
                return False
        return self.accepted and not self.isInterruptionRequested()

    def answer(self, approved):
        self.accepted = approved
        self.answered.set()

    def run(self):
        cap = None
        try:
            with self.tracker() as tracker:
                cap, self.metadata = self.camera(self.index)
                self.metadata.update(
                    pooling="pixel_count_weighted", max_pitch_deg=DEFAULT_QUALITY.max_pitch_deg
                )
                if not self.stabilize_isp:
                    self.metadata["isp_locked"] = "disabled"
                self.opened.emit(dict(self.metadata))
                self.process(cap, tracker)
        except Exception as exc:
            self.failure.emit(str(exc) or type(exc).__name__)
        finally:
            if cap is not None:
                try:
                    if self._control_attempted:
                        self.metadata["auto_wb_restored"] = restore_white_balance(cap)
                finally:
                    cap.release()
            self.preview.clear()

    def process(self, cap, tracker):
        rate = session.Rate()
        stream = Stream(self.engine)
        clip = scanner = None
        last = None
        warm_since = None
        while not self.isInterruptionRequested():
            while not self.commands.empty():
                cmd, arg = self.commands.get()
                if cmd == "engine":
                    stream = Stream(arg, stream.average)
                elif cmd == "average":
                    stream.average = arg
                elif cmd == "record" and clip is None:
                    try:
                        scanner = load_scanner(MODEL, self.store, self.confirm)
                        clip = Clip(arg)
                        rate = session.Rate()
                        stream = Stream(stream.pipeline.algorithm, stream.average)
                        self.scan_state.emit("Recording • hold still")
                    except (OSError, ValueError) as exc:
                        self.completion.emit(None, f"{getattr(exc, 'code', 'unavailable')} — {exc}")
            if self.isInterruptionRequested():
                break
            frame, t = session.read_frame(cap)
            if not np.isfinite(t) or (last is not None and t <= last):
                code = (
                    "nonfinite_timestamp"
                    if not np.isfinite(t)
                    else ("duplicate_timestamp" if t == last else "nonmonotonic_timestamp")
                )
                raise Refusal(
                    code, code + " — camera clock must be finite and strictly increasing."
                )
            last = t
            if clip is not None and clip.times and t - clip.times[0] >= clip.seconds:
                del frame
                self.finish_scan(clip, scanner)
                clip = scanner = None
                rate = session.Rate()
                stream = Stream(stream.pipeline.algorithm, stream.average)
                continue
            image, row, estimate, duration = stream.observe(tracker, frame, t, rate.update(t), clip)
            del frame
            if (
                self.stabilize_isp
                and self.metadata.get("backend") == "DSHOW"
                and not self._control_attempted
            ):
                # Avoid locking a dark or empty scene, or changing settings mid-scan.
                if clip is not None or row["frame_reasons"] or (row["mean_y"] or 0) < 60:
                    warm_since = None
                elif warm_since is None:
                    warm_since = t
                elif t - warm_since >= 1.5:
                    self._control_attempted = True
                    self.metadata.update(isp_timestamp_sec=t, mean_y_before_lock=row["mean_y"])
                    lock_auto_controls(cap, metadata=self.metadata)
                    # No spectral window should span the exposure transition.
                    stream = Stream(stream.pipeline.algorithm, stream.average)
            elif self._control_attempted and row["mean_y"] is not None:
                self.metadata.setdefault("mean_y_after_lock", row["mean_y"])
            self.rows.append(row)
            remaining = None if clip is None else clip.seconds - (t - clip.times[0])
            self.preview.append((image, row, estimate, duration, remaining))

    def finish_scan(self, clip, scanner):
        self.scan_state.emit("Analyzing the paired window…")
        row = self.rows[-1]
        row["scan_seconds"] = clip.seconds
        try:
            pair = clip.analyze(scanner)
        except Exception as exc:
            code = getattr(exc, "code", "analysis_error")
            row.update(scan_code=code, scan_message=str(exc))
            self.completion.emit(None, f"{code} — {exc}")
        else:
            row.update(
                pos_bpm=pair.pos,
                efficientphys_bpm=pair.efficientphys,
                disagreement_warning=pair.warning,
                scan_code="ok",
            )
            self.completion.emit(pair, "")


class Exporter(QThread):
    # Capture rows are append-only outside a scan. Freeze the exported prefix at click time.
    def __init__(self, path, worker):
        super().__init__()
        self.path = path
        self.metadata = worker.metadata
        self.rows = worker.rows
        self.n = len(self.rows)
        self.message = ""

    def run(self):
        try:
            session.export_csv(self.path, self.metadata, self.rows[: self.n])
            self.message = f"Saved session to {self.path}"
        except (ValueError, OSError) as exc:
            self.message = f"Export failed — {exc}"
        finally:
            self.rows = []
