"""Main-thread rendering and explicit user choices only."""

import os
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import session
from .scan import availability
from .style import STYLE
from .widgets import Mark, Preview, Waveform
from .worker import LIVE, Exporter, Worker

RECORD = (
    "On clean held-out video, EfficientPhys and POS are equivalent within the CI "
    "(-0.013 BPM, 95% CI [-0.246, +0.198], p = 0.68). On tuning data with synthetic "
    "compression, EfficientPhys is worse (-11.98 BPM, 8 subjects)."
)
GUIDE = {
    "no_face": "Center one face in the frame",
    "invalid_landmarks": "Face the camera directly",
    "low_skin_pixels": "Uncover your cheeks and forehead",
    "missing_region": "Uncover both cheeks and forehead or disable averaging",
    "low_light": "Increase lighting",
    "overexposed": "Reduce direct light and glare",
    "blur": "Hold still and check focus",
    "motion": "Reduce motion",
    "head_pose_yaw": "Turn toward the camera",
    "head_pose_pitch": "Look straight ahead (pitch limit ±28°)",
    "head_pose_roll": "Hold head level (roll > 20°)",
    "pose_unavailable": "Face the camera in even light",
    "temporal_frame_support": "Hold still while the signal recovers",
    "rejected_frame_gap": "Tracking interrupted. Hold still to refill the buffer",
    "clock_gap": "Camera gap detected. Close other camera apps",
    "low_snr": "Use steady front light and hold still",
    "no_signal": "Check lighting and face position",
    "flat_signal": "No color variation. Check camera and lighting",
    "no_band_power": "No pulse-band power. Check camera and lighting",
    "short_window": "Keep still while more samples arrive",
}


def label(text="", style="", wrap=False):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    w.setObjectName(style)
    w.setWordWrap(wrap)
    return w


def button(text, handler, style=""):
    w = QPushButton(text)
    w.setObjectName(style)
    w.clicked.connect(handler)
    w.setCursor(Qt.CursorShape.PointingHandCursor)
    return w


def line(parent, *items):
    row = QHBoxLayout()
    row.setSpacing(10)
    parent.addLayout(row)
    for item in items:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(item)
    return row


def card(column, stretch=0):
    frame = QFrame()
    frame.setObjectName("card")
    column.addWidget(frame, stretch)
    inner = QVBoxLayout(frame)
    inner.setSpacing(9)
    inner.setContentsMargins(18, 16, 18, 16)
    return inner


class Window(QMainWindow):
    def __init__(self, index=0, worker_factory=Worker):
        super().__init__()
        self.index = index
        self.factory = worker_factory
        self.worker = None
        self.writer = None
        self.closing = False
        self.scanning = False
        self.setWindowTitle("Heart Project  /  Face pulse")
        self.resize(1110, 790)
        self.setMinimumSize(650, 480)
        if os.name == "nt" and not QFontDatabase.families():
            # Windows Qt offscreen may start without a system font database.
            for name in ("segoeui", "segoeuib", "seguisb", "consola"):
                font = Path(os.environ["WINDIR"]) / "Fonts" / (name + ".ttf")
                QFontDatabase.addApplicationFont(str(font))
        self.setStyleSheet(STYLE)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.setCentralWidget(scroll)
        self.root = QWidget()
        self.root.setObjectName("root")
        scroll.setWidget(self.root)
        body = QVBoxLayout(self.root)
        body.setContentsMargins(22, 18, 22, 14)
        body.setSpacing(14)
        self.start = button("Start camera", self.toggle, "primary")
        self.export = button("Export session CSV", self.save)
        self.export.setEnabled(False)
        line(
            body,
            Mark(),
            label("Heart Project", "brand"),
            None,
            button("Benchmark && provenance", self.info),
            self.export,
            self.start,
        )
        columns = QHBoxLayout()
        body.addLayout(columns, 1)
        columns.setSpacing(14)
        left, right = QVBoxLayout(), QVBoxLayout()
        columns.addLayout(left, 3)
        columns.addLayout(right, 2)
        left.setSpacing(14)
        right.setSpacing(14)
        self.build_camera(left)
        self.build_live(right)
        self.build_advanced(right)
        self.notice = label("Camera off  •  Processing stays on this device", "muted", True)
        line(
            body,
            self.notice,
            label("Wellness & research only. Not for medical use.", "muted"),
        )
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)

    def build_camera(self, column):
        panel = card(column, 3)
        self.preview = Preview()
        self.mirror = QCheckBox("Mirror Preview")
        self.mirror.setChecked(True)
        self.mirror.toggled.connect(self.preview.set_mirror)
        self.camera = label("CAMERA   /   OFF", "eyebrow")
        line(panel, self.camera, None, self.mirror)
        panel.addWidget(self.preview, 1)
        self.codec = label("Format pending", "mono")
        self.rate = label("— fps", "mono")
        line(panel, self.codec, None, self.rate)
        self.lossy = label(
            "Compressed video • Primary accuracy risk. Prefer YUY2 or NV12.", "caution", True
        )
        self.lossy.hide()
        panel.addWidget(self.lossy)
        graph = card(column, 1)
        self.range = label("10 s window", "muted")
        line(graph, label("Filtered pulse", "title"), None, self.range)
        self.wave = Waveform()
        graph.addWidget(self.wave, 1)

    def build_live(self, column):
        panel = card(column, 1)
        self.live = label("LIVE PULSE   /   POS   /   REGIONAL", "eyebrow")
        self.bpm = label("—", "big")
        panel.addWidget(self.live)
        line(panel, self.bpm, label("BPM", "muted"), None)
        self.score = label("— / 100", "mono")
        line(panel, label("Camera quality (SQI)"), None, self.score)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        self.bar.setValue(0)
        panel.addWidget(self.bar)
        self.strength = label("Pulse SNR  —", "mono")
        self.yaw = label("Yaw  —", "mono")
        line(panel, self.strength, None, self.yaw)
        self.strength.setToolTip("Active signal at the last check. Live POS requires ≥0 dB.")
        self.comparison = label("Both modes will be checked on the same frames.", "muted", True)
        panel.addWidget(self.comparison)
        self.yaw.setToolTip("Turn toward the lens to bring yaw closer to 0°. Limit ±20°.")
        self.guidance = label("Start the camera to see your pulse.", "", True)
        panel.addWidget(self.guidance)
        self.details = label("", "mono", True)
        self.details.hide()
        self.more = button("Show all checks", self.toggle_details, "text")
        panel.addWidget(self.more)
        panel.addWidget(self.details)

    def build_advanced(self, column):
        box = card(column)
        self.advanced = label("Advanced / Experimental", "title")
        box.addWidget(self.advanced)
        self.engine = QComboBox()
        self.engine.addItems(LIVE)
        self.engine.currentTextChanged.connect(self.switch)
        line(box, label("Live engine", "muted"), None, self.engine)
        self.average = QCheckBox("Average three regions by pixel count • live only")
        self.average.setToolTip(
            "Experimental. Weight each patch by its retained skin pixels before pulse extraction. "
            "May reduce independent noise. Requires all three regions. Only affects live BPM."
        )
        self.average.toggled.connect(self.change_average)
        box.addWidget(self.average)
        box.addWidget(label("EfficientPhys (ONNX — Record-Then-Analyze Only)", "", True))
        self.seconds = QComboBox()
        self.seconds.addItems(["20 s", "10 s"])
        self.record = button("Record paired scan", self.record_scan)
        self.record.setEnabled(False)
        line(box, self.seconds, self.record)
        self.short = label("10 s scans are sensitive to 0.5 s gaps. Prefer 20 s.", "caution", True)
        self.short.hide()
        self.seconds.currentIndexChanged.connect(lambda i: self.short.setVisible(i == 1))
        box.addWidget(self.short)
        self.scan_note = label(availability(), "muted", True)
        box.addWidget(self.scan_note)
        self.pos = label("—", "numbers")
        self.neural = label("—", "numbers")
        line(
            box, label("POS", "muted"), self.pos, None, label("EfficientPhys", "muted"), self.neural
        )
        self.warning = label(
            "Difference exceeds 5 BPM. Compression or motion can affect the scan. "
            "Prefer POS and repeat in steady light.",
            "warning",
            True,
        )
        self.warning.hide()
        box.addWidget(self.warning)

    def info(self):
        QMessageBox.information(
            self,
            "Benchmark & provenance",
            RECORD + "\n\nPhase 5A • UBFC-rPPG held-out split • 20 s\n"
            "Ungated n = 34. Gated n = 27/34, approximately 68% of windows retained. "
            "Verdict B2 applies to Phase 5A only. The 34 subjects are retired.\n\n"
            "Live POS uses a 10 s rolling window and a smoothed display. Paired scans use "
            "a single recorded window, with no display smoothing. Only the preview is mirrored. "
            "No video is saved. CSV export writes local measurements only.",
        )

    def toggle_details(self):
        show = self.details.isHidden()
        self.details.setVisible(show)
        self.more.setText("Hide checks" if show else "Show all checks")

    def clear_live(self):
        self.bpm.setText("—")
        self.strength.setText("Pulse SNR  —")
        self.comparison.setText("Waiting for matched samples…")
        self.yaw.setText("Yaw  —")
        self.details.clear()
        self.wave.samples = []
        self.wave.update()
        self.range.setText("10 s window")

    def display_engine(self):
        mode = "AVERAGED" if self.average.isChecked() else "REGIONAL"
        self.live.setText(f"LIVE PULSE   /   {self.engine.currentText()}   /   {mode}")

    def change_average(self, enabled):
        self.display_engine()
        self.clear_live()
        if self.worker and self.worker.isRunning():
            self.worker.commands.put(("average", enabled))

    def switch(self, name):
        self.display_engine()
        self.clear_live()
        if self.worker and self.worker.isRunning():
            self.worker.commands.put(("engine", name))

    def toggle(self):
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.start.setEnabled(False)
            self.record.setEnabled(False)
            self.start.setText("Stopping…")
            return
        if self.worker:
            self.worker.deleteLater()
        data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        w = self.worker = self.factory(
            self.index, self.engine.currentText(), Path(data) / "trusted.json"
        )
        if self.average.isChecked():
            w.commands.put(("average", True))
        w.opened.connect(self.opened)
        w.approval.connect(self.confirm)
        w.failure.connect(self.fail)
        w.scan_state.connect(self.scan_note.setText)
        w.completion.connect(self.completed)
        w.finished.connect(self.stopped)
        self.start.setText("Stop camera")
        self.export.setEnabled(False)
        self.notice.setText("Opening local camera…")
        self.guidance.setText("Starting face tracking…")
        self.completed(None, availability())
        self.record.setEnabled(False)
        self.export.setEnabled(False)
        w.start()

    def opened(self, m):
        self.camera.setText(f"CAMERA {m['camera_index']}   /   {m['backend']}")
        self.codec.setText(f"{m['negotiated_fourcc']}   •   {m['resolution']}")
        codec = m["negotiated_fourcc"]
        self.lossy.setText(
            "Camera format unreported • Compression unknown."
            if codec == "Unknown"
            else "Compressed video • Primary accuracy risk. Prefer YUY2 or NV12."
        )
        self.lossy.setVisible(codec == "Unknown" or session.is_lossy(codec))
        self.notice.setText(m["camera_name"] + "  •  On-device processing")
        self.record.setEnabled(True)
        self.export.setEnabled(self.writer is None)

    def fail(self, message):
        self.notice.setText(message)
        if self.scanning:
            self.completed(None, message)

    def stopped(self):
        self.start.setText("Start camera")
        self.start.setEnabled(True)
        if "On-device processing" in self.notice.text():
            self.notice.setText("Camera off • Export before starting a new session")
        self.camera.setText("CAMERA   /   OFF")
        self.preview.image = None
        self.preview.update()
        self.clear_live()
        self.score.setText("— / 100")
        self.bar.setValue(0)
        self.guidance.setText("Camera stopped. Start again for a new session.")
        self.details.clear()
        self.rate.setText("— fps")
        self.codec.setText("Format pending")
        self.lossy.hide()
        if self.scanning:
            self.completed(None, "Recording stopped. Partial scan discarded.")
        self.record.setEnabled(False)
        self.export.setEnabled(bool(self.worker.rows) and self.writer is None)
        if self.closing:
            self.close()

    def confirm(self, path, digest):
        w = self.worker
        if self.closing or w.isInterruptionRequested():
            w.answer(False)
            return
        choice = QMessageBox.question(
            self,
            "Trust this local model?",
            f"Experimental • Non-commercial PURE derivative\n\n{path}\n\nVerified SHA-256\n"
            f"{digest}\n\nThe manifest checks integrity only. Compare this hash with a "
            "trusted source. Approve this file for local CPU inference?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        w.answer(choice == QMessageBox.StandardButton.Yes)

    def scan_controls(self, running):
        self.scanning = running
        self.export.setEnabled(not running and self.writer is None)
        for w in (self.engine, self.average, self.seconds, self.record):
            w.setEnabled(not running)

    def record_scan(self):
        self.scan_controls(True)
        self.scan_note.setText("Verifying local model…")
        self.pos.setText("—")
        self.neural.setText("—")
        self.warning.hide()
        self.worker.commands.put(("record", int(self.seconds.currentText().split()[0])))

    def completed(self, pair, error):
        self.scan_controls(False)
        self.scan_note.setText(error or f"Paired result • {self.seconds.currentText()} • BPM")
        self.pos.setText("—" if pair is None else f"{pair.pos:.1f}")
        self.neural.setText("—" if pair is None else f"{pair.efficientphys:.1f}")
        self.warning.setVisible(bool(pair and pair.warning))

    def refresh(self):
        if not self.worker or not self.worker.isRunning():
            return
        try:
            image, row, estimate, duration, left = self.worker.preview.pop()
        except IndexError:
            return
        self.preview.image = image
        self.preview.update()
        if (
            row["engine"] != self.engine.currentText()
            or (row["region_mode"] == "combined") != self.average.isChecked()
        ):
            return
        self.render_live(row, estimate, duration)
        if self.scanning and left is not None:
            self.scan_note.setText(f"Recording • {left:.1f} s remaining")

    def render_live(self, row, estimate, duration):
        self.rate.setText(f"{row['effective_fps']:.1f} fps")
        self.score.setText(f"{row['sqi']:.0f} / 100")
        self.bar.setValue(int(row["sqi"]))
        self.bpm.setText("—" if row["live_bpm"] is None else f"{row['live_bpm']:.0f}")
        primary = row["primary_reason"]
        scores = {
            k: row[k + "_snr_db"]
            for k in ("forehead", "left_cheek", "right_cheek", "combined")
            if row.get(k + "_snr_db") is not None
        }
        yaw = row.get("yaw_deg")
        self.yaw.setText(f"Yaw {yaw:+.1f}°" if yaw is not None else "Yaw  —")
        regional = max((v for k, v in scores.items() if k != "combined"), default=None)
        combined = scores.get("combined")
        averaged = row["region_mode"] == "combined"
        strongest = combined if averaged else regional
        other = regional if averaged else combined
        matched = row["matched_checks"]
        if matched:
            self.comparison.setText(
                f"Matched checks passed   •   Regional {row['regional_passes']}/{matched}"
                f"   •   Average {row['combined_passes']}/{matched}"
            )
        else:
            self.comparison.setText("Matching regions • keep both cheeks and forehead visible.")
        self.strength.setText(
            f"Pulse SNR {strongest:+.1f} dB" if strongest is not None else "Pulse SNR  —"
        )
        if primary == "low_snr":
            hint = "Use steady light from the front."
            if other is not None and other >= row["snr_floor_db"]:
                hint = "Try regional mode." if averaged else "Try Average three regions."
            text = ("Low SNR • need ≥0 dB. " if scores else "No measurable pulse. ") + hint
        elif primary == "head_pose_yaw":
            text = "Face the lens • aim for yaw near 0° (limit ±20°)"
        elif primary == "temporal_frame_support":
            text = next(
                (
                    GUIDE[k]
                    for k in ("clock_gap", "rejected_frame_gap")
                    if k in row["window_reasons"]
                ),
                "Keep both cheeks and forehead visible while the buffer refills.",
            )
        elif primary:
            text = GUIDE.get(primary, "Check camera and face position") + "  ·  " + primary
        elif estimate is None:
            text = f"Gathering pulse • {duration:.1f} s of 5 s minimum"
        else:
            text = "Tracking • keep a relaxed, steady posture"
        dim = row.get("mean_y") is not None and row["mean_y"] < 60
        if dim:
            text = f"Add front light • brightness {row['mean_y']:.0f}/255. Aim for 90 or more."
        if bool(primary or dim) != bool(self.guidance.property("blocked")):
            self.guidance.setProperty("blocked", bool(primary or dim))
            self.guidance.setStyleSheet("color:#ffcf90; font-weight:600" if primary or dim else "")
        self.guidance.setText(text)
        details = []
        if row.get("frame_reasons"):
            details.append("This frame • " + row["frame_reasons"].replace("|", ", "))
        if row.get("window_reasons"):
            details.append("Window history • " + row["window_reasons"].replace("|", ", "))
        if scores:
            details.append(
                "Last check (dB) • "
                + ", ".join(
                    f"{name.replace('_', ' ')} {score:+.2f}" for name, score in scores.items()
                )
            )
        self.details.setText("\n".join(details) or "No active warnings")
        self.range.setText(f"Buffer {duration:.1f} / 10 s")
        if estimate:
            # Reveal filtered samples progressively between half-second DSP updates.
            lag = max(0.0, 0.5 - (row["timestamp_sec"] - estimate.timestamp))
            end = len(estimate.waveform) - round(30 * lag)
            self.wave.samples = estimate.waveform[max(0, end - 135) : end]
        else:
            self.wave.samples = []
        self.wave.update()

    def save(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "Export session CSV", "pulse-session.csv", "CSV (*.csv)"
        )
        if path and self.writer is None:
            self.writer = Exporter(path, self.worker)
            self.writer.finished.connect(self.saved)
            self.export.setEnabled(False)
            self.writer.start()

    def saved(self):
        self.notice.setText(self.writer.message)
        self.writer.deleteLater()
        self.writer = None
        self.export.setEnabled(bool(self.worker.rows) and not self.scanning)
        if self.closing:
            self.close()

    def closeEvent(self, event):
        self.closing = True
        if self.worker and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.answer(False)
            event.ignore()
        elif self.writer is not None:
            event.ignore()
        else:
            event.accept()
