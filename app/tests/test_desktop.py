"""Headless desktop contracts using synthetic frames and a random test graph."""

import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox

from app.core import onnx_rppg as neural
from app.core.quality_gate import QualityReport
from app.ui import scan, session, worker
from app.ui.window import RECORD, Window

FIXTURE = Path(__file__).parent / "fixtures/random.onnx"
ROOT = FIXTURE.parents[3]


@pytest.fixture(scope="module")
def qt():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qt):
    screen = Window()
    screen.show()
    qt.processEvents()
    yield screen
    screen.close()
    qt.processEvents()


def test_no_torch():
    assert importlib.util.find_spec("torch") is None
    assert 'name = "torch"' not in (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "onnx"' not in (ROOT / "uv.lock").read_text(encoding="utf-8")


def test_lazy_runtime_fresh_live_process():
    code = """
import sys
import numpy as np
from PySide6.QtWidgets import QApplication
from types import SimpleNamespace
from app.ui.window import Window
from app.ui.worker import Stream,LIVE
from app.core.quality_gate import QualityReport
app=QApplication([])
win=Window()
win.show()
app.processEvents()
assert "onnxruntime" not in sys.modules
frame=np.zeros((32,32,3),np.uint8)
class Tracker:
    report=QualityReport(True,90,[],{})
    def observe(self,frame,t):
        rgb=np.array([140.,107.,88.])+np.sin(2*np.pi*t*1.2)*np.array([.5,2.,.25])
        return {"forehead":SimpleNamespace(rgb=rgb)},None
for name in LIVE:
    stream=Stream(name)
    for i in range(190):
        image,row,estimate,duration=stream.observe(Tracker(),frame,i/30,30,None)
    assert estimate is not None and abs(estimate.display_bpm-72)<1
    assert "onnxruntime" not in sys.modules
win.close()
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        check=True,
        cwd=ROOT,
        timeout=60,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )


class Tracker:
    report = QualityReport(True, 95, [], {})
    points = [SimpleNamespace(x=x, y=x) for x in (0.3, 0.625)]

    def observe(self, frame, t):
        self.received = frame.copy()
        return {"forehead": SimpleNamespace(rgb=np.array([150.0, 110.0, 91.0]))}, self.points

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.closed = True


def test_display_only_mirroring_and_no_frame_retention(window, qt):
    assert window.mirror.isChecked()
    frame = np.zeros((96, 128, 3), np.uint8)
    frame[:, :64, 0] = 255
    frame[:, 64:, 2] = 255
    original = frame.copy()
    tracker = Tracker()
    clip = scan.Clip(20)
    image, *_ = worker.Stream("POS").observe(tracker, frame, 0.0, 0.0, clip)
    np.testing.assert_array_equal(tracker.received, original)
    np.testing.assert_array_equal(clip.crops[0], neural.square(original, tracker.points))
    assert clip.crops[0].shape == (72, 72, 3)
    ref = weakref.ref(frame)
    del frame
    assert ref() is None
    window.preview.image = image

    def left():
        qt.processEvents()
        screen = window.preview.grab().toImage()
        return screen.pixelColor(screen.width() // 2 - 32, screen.height() // 2)

    assert left().red() == 255
    window.mirror.click()
    assert left().blue() == 255
    np.testing.assert_array_equal(tracker.received, original)


def test_live_neutral_labels_and_provenance(window, monkeypatch):
    assert window.engine.currentText() == "POS"
    assert [window.engine.itemText(i) for i in range(window.engine.count())] == [
        "POS",
        "CHROM",
        "OMIT",
    ]
    labels = " ".join(w.text() for w in window.findChildren(QLabel))
    assert "Advanced / Experimental" in labels and "weaker" not in labels
    assert "EfficientPhys (ONNX — Record-Then-Analyze Only)" in labels
    assert window.seconds.currentText() == "20 s"
    window.seconds.setCurrentIndex(1)
    assert window.short.isVisible() and "0.5 s" in window.short.text()
    with pytest.raises(ValueError):
        worker.Stream("EfficientPhys")
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: messages.append(a[-1]))
    window.info()
    assert RECORD in messages[0] and "27/34" in messages[0] and "68%" in messages[0]


def fixture_copy(tmp_path):
    p = tmp_path / FIXTURE.name
    p.write_bytes(FIXTURE.read_bytes())
    p.with_suffix(".onnx.json").write_bytes(FIXTURE.with_suffix(".onnx.json").read_bytes())
    return p


def change_model(path):
    # An unknown protobuf field changes the file digest without changing the graph.
    path.write_bytes(path.read_bytes() + bytes([0xA0, 0x06, 0x01]))
    manifest = path.with_suffix(".onnx.json")
    data = json.loads(manifest.read_bytes())
    data.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest.write_text(json.dumps(data))
    return data["sha256"]


def test_verified_first_use_decline_approval_persistence_and_change(tmp_path, monkeypatch):
    import onnxruntime as ort

    model = fixture_copy(tmp_path)
    store = tmp_path / "trust.json"
    events = []

    def confirm(p, h):
        assert p == model.resolve() and h == hashlib.sha256(model.read_bytes()).hexdigest()
        events.append(h)
        return len(events) > 1

    create = ort.InferenceSession

    def checked(*args, **kwargs):
        assert store.is_file() and events[-1] in json.loads(store.read_text())
        return create(*args, **kwargs)

    monkeypatch.setattr(ort, "InferenceSession", checked)
    with pytest.raises(scan.ScanError, match="declined"):
        scan.load_scanner(model, store, confirm)
    assert not store.exists()
    for _ in range(2):
        engine = scan.load_scanner(model, store, confirm)
        assert engine.session.get_providers() == [neural.CPU]
    assert len(events) == 2
    changed = change_model(model)
    assert scan.load_scanner(model, store, confirm).session
    assert len(events) == 3 and events[-1] == changed != events[0]


def test_file_swap_after_prompt_cannot_open_session(tmp_path, monkeypatch):
    import onnxruntime as ort

    path = fixture_copy(tmp_path)
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **kw: pytest.fail("Unapproved session"))
    with pytest.raises(scan.ScanError, match="changed after confirmation"):
        scan.load_scanner(path, tmp_path / "store.json", lambda p, h: bool(change_model(p)))


@pytest.mark.parametrize(("delta", "warning"), [(4.9, False), (5.0, False), (5.1, True)])
def test_paired_only_warning_boundary(window, delta, warning):
    window.completed(scan.Pair(72.0, 72 + delta), "")
    assert window.pos.text() == "72.0" and window.neural.text() == f"{72 + delta:.1f}"
    assert window.warning.isVisible() is warning
    window.completed(None, "low_snr")
    assert window.neural.text() == window.pos.text() == "—" and not window.warning.isVisible()


def clip_with_wave():
    clip = scan.Clip(10)
    for t in np.arange(300) / 30:
        s = np.sin(t * 2 * np.pi * 1.2)
        clip.times.append(t)
        clip.crops.append(np.full((72, 72, 3), int(128 + 30 * s), np.uint8))
        clip.samples.append(
            {"forehead": np.array([143.0, 110.0, 91.0]) + s * np.array([0.5, 2.0, 0.25])}
        )
    return clip


def test_real_random_graph_and_pos_same_clip(tmp_path, window):
    scanner = scan.load_scanner(FIXTURE, tmp_path / "store.json", lambda *_: True)
    clip = clip_with_wave()
    pair = clip.analyze(scanner)
    assert abs(pair.pos - 72) < 1 and abs(pair.efficientphys - 72) < 1
    clip.samples = [{}] * 300
    with pytest.raises(scan.ScanError, match="supported skin"):
        clip.analyze(scanner)


@pytest.mark.parametrize(
    "code",
    [
        "low_fps",
        "too_few_frames",
        "capture_frame_gap_exceeded",
        "face_dropout_gap_exceeded",
        "duplicate_timestamp",
        "nonmonotonic_timestamp",
        "nonfinite_timestamp",
    ],
)
def test_real_refusals_visible(window, code):
    clip = clip_with_wave()
    if code == "low_fps":
        clip.times = list(np.arange(300) / 23)
    elif code == "too_few_frames":
        clip.times = clip.times[:179]
    elif code == "capture_frame_gap_exceeded":
        clip.times[150:] = [t + 0.6 for t in clip.times[150:]]
    elif code == "face_dropout_gap_exceeded":
        clip.crops[150:170] = [None] * 20
    else:
        clip.times[1] = {
            "duplicate_timestamp": 0.0,
            "nonmonotonic_timestamp": -0.01,
            "nonfinite_timestamp": np.nan,
        }[code]
    engine = neural.RecordedScan()
    engine.session = object()
    with pytest.raises(neural.Refusal) as caught:
        clip.analyze(engine)
    assert caught.value.code == code
    window.completed(None, f"{caught.value.code} — {caught.value}")
    assert window.scan_note.isVisible() and code in window.scan_note.text()
    assert window.neural.text() == "—"


@pytest.mark.parametrize(
    "reason", ["missing_model", "missing_manifest", "manifest_integrity", "missing_runtime"]
)
def test_unavailable_local_model(window, tmp_path, monkeypatch, reason):
    p = fixture_copy(tmp_path)
    if reason == "missing_model":
        p = tmp_path / "absent.onnx"
    elif reason == "missing_manifest":
        p = p.rename(tmp_path / "other.onnx")
    elif reason == "manifest_integrity":
        p.write_bytes(b"0" + p.read_bytes()[1:])
    else:
        monkeypatch.setattr(scan.importlib.util, "find_spec", lambda _: None)
    with pytest.raises(scan.ScanError) as caught:
        scan.load_scanner(p, tmp_path / "trust.json", lambda *_: pytest.fail("Unexpected prompt"))
    assert caught.value.code == reason
    window.completed(None, str(caught.value))
    assert "Unavailable" in window.scan_note.text()


def test_multilabel_gate(window):
    tracker = Tracker()
    tracker.report = QualityReport(
        False, 18, ["EXCESSIVE_ROTATION", "LOW_LIGHT", "BLUR"], {}, ("head_pose_roll",)
    )
    _, row, estimate, duration = worker.Stream("POS").observe(
        tracker, np.zeros((64, 64, 3), np.uint8), 0.0, 0.0, None
    )
    window.render_live(row, estimate, duration)
    assert "roll > 20°" in window.guidance.text()
    window.more.click()
    assert window.details.isVisible()
    for code in ("head_pose_roll", "low_light", "blur", "temporal_frame_support"):
        assert code in window.details.text()


class Device:
    def __init__(self, codec):
        self.codec = codec
        self.released = False
        self.requests = []

    def isOpened(self):
        return True

    def set(self, k, v):
        if k == cv2.CAP_PROP_FOURCC:
            self.requests.append(session.fourcc(v))
        return True

    def get(self, k):
        return {cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*self.codec), cv2.CAP_PROP_FPS: 30}.get(
            k, 0
        )

    def read(self):
        return True, np.zeros((480, 640, 3), np.uint8)

    def getBackendName(self):
        return "DSHOW"

    def release(self):
        self.released = True


@pytest.mark.parametrize(
    ("formats", "requested"),
    [(["YUY2"], "YUY2"), (["MJPG", "NV12"], "NV12"), (["MJPG"] * 3, "default")],
)
def test_negotiated_codec_and_export(tmp_path, window, formats, requested):
    caps = [Device(c) for c in formats]
    remaining = iter(caps)
    cap, m = session.open_camera(0, lambda _: next(remaining))
    assert cap is caps[-1] and all(c.released for c in caps[:-1])
    assert [k for c in caps for k in c.requests] == ["YUY2", "NV12"][: len(caps)]
    assert m["requested_fourcc"] == requested
    window.opened(m)
    assert window.lossy.isVisible() == (formats[-1] == "MJPG")
    path = tmp_path / "export.csv"
    session.export_csv(
        path,
        m,
        [
            dict(
                timestamp_sec=12.3,
                engine="POS",
                live_bpm=72,
                sqi=81,
                primary_reason="blur",
                all_reasons="blur|motion",
                effective_fps=29.7,
                scan_seconds=20,
                pos_bpm=72,
                efficientphys_bpm=79,
                disagreement_warning=True,
            )
        ],
    )
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.reader(f))
    header = dict(records[:-2])
    assert header["# negotiated_fourcc"] == formats[-1] and header["# effective_fps"] == "29.7"
    assert header["# backend"] == "DSHOW" and header["# window_sec"] == "10"
    row = dict(zip(*records[-2:], strict=True))
    assert row["disagreement_warning"] == "True" and row["all_reasons"] == "blur|motion"
    assert row["pos_bpm"] == "72" and row["efficientphys_bpm"] == "79"


def test_worker_releases_camera_and_tracker_on_close(qt, tmp_path):
    cap = Device("NV12")
    tracker = Tracker()
    observed = []

    def camera(index):
        observed.append(QThread.currentThread())
        return cap, dict(
            camera_index=index,
            backend="DSHOW",
            camera_name="test",
            negotiated_fourcc="NV12",
            resolution="160x120",
        )

    def factory(index, engine, store):
        return worker.Worker(
            index, engine, tmp_path / "session.json", camera=camera, tracker=lambda: tracker
        )

    w = Window(worker_factory=factory)
    w.show()
    w.start.click()
    try:
        stop = time.monotonic() + 4
        while w.preview.image is None and time.monotonic() < stop:
            qt.processEvents()
            time.sleep(0.01)
        assert w.preview.image is not None and observed[0] != qt.thread()
        assert len(w.worker.preview) <= 1
    finally:
        w.close()
        assert w.worker.wait(3000)
        qt.processEvents()
    assert tracker.closed and cap.released


def test_button_to_worker_confirmation_pair_and_export(qt, tmp_path, monkeypatch):
    """Drive a complete timestamped scan through the real Qt event path."""
    device = Device("MJPG")
    prompts = []
    store = tmp_path / "trust.json"
    out = tmp_path / "pulse.csv"

    def question(parent, title, text, *args):
        prompts.append((text, QThread.currentThread()))
        return QMessageBox.StandardButton.Yes

    class Pulse(Tracker):
        def observe(self, frame, t):
            rgb = np.array([150.0, 110.0, 91.0]) + np.sin(t * 2 * np.pi * 1.2) * np.array(
                [0.5, 2.0, 0.25]
            )
            return {"forehead": SimpleNamespace(rgb=rgb)}, self.points

    frames = iter(range(100000))

    def read(cap):
        time.sleep(0.001)
        t = next(frames) / 30
        return np.full((96, 128, 3), int(128 + 30 * np.sin(2 * np.pi * t * 1.2)), np.uint8), t

    def camera(index):
        return device, dict(
            camera_index=index,
            backend="MSMF",
            camera_name="test",
            negotiated_fourcc="MJPG",
            resolution="128x96",
            window_sec=10,
        )

    def factory(index, engine, _):
        return worker.Worker(index, engine, store, camera=camera, tracker=Pulse)

    def wait_until(predicate):
        stop = time.monotonic() + 10
        while not predicate() and time.monotonic() < stop:
            qt.processEvents()
            time.sleep(0.005)
        assert predicate(), (w.notice.text(), w.scan_note.text())

    monkeypatch.setattr(session, "read_frame", read)
    monkeypatch.setattr(worker, "MODEL", FIXTURE)
    monkeypatch.setattr(QMessageBox, "question", question)
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(out), "CSV"))
    w = Window(worker_factory=factory)
    w.show()
    try:
        w.start.click()
        wait_until(w.record.isEnabled)
        assert w.lossy.isVisible()
        w.seconds.setCurrentIndex(1)
        w.record.click()
        wait_until(lambda: not w.scanning)
        assert len(prompts) == 1 and prompts[0][1] == qt.thread()
        assert str(FIXTURE.resolve()) in prompts[0][0]
        assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() in prompts[0][0]
        assert abs(float(w.pos.text()) - 72) < 1 and abs(float(w.neural.text()) - 72) < 1
        w.export.click()
        wait_until(lambda: "Saved session" in w.notice.text())
        with out.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
        (paired,) = [r for r in rows if r["scan_code"] == "ok"]
        assert paired["pos_bpm"] and paired["efficientphys_bpm"]
        assert paired["disagreement_warning"] == "False"
    finally:
        w.close()
        assert w.worker.wait(3000)
        qt.processEvents()
    assert device.released


@pytest.mark.skipif(
    not (ROOT / "experiments/phase5_heldout_LOCK.json").is_file(),
    reason="Requires the private study archive",
)
def test_phase5_seals_read_only():
    lock = ROOT / "experiments/phase5_heldout_LOCK.json"
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == (
        "f10cd0f84d5b98f6632dc6240fdcb26267509a0c77d4cf620b3e84ce26606610"
    )
    data = json.loads(lock.read_bytes())
    assert len(data["outputs"]) == 11
    for name, expected in data["outputs"].items():
        assert (
            hashlib.sha256((lock.parent / data["run"] / name).read_bytes()).hexdigest() == expected
        )


def test_weak_regions_show_failed_snr_and_combined_mode_needs_real_support(window, tmp_path):
    t = np.arange(301) / 30
    rng = np.random.default_rng(42)
    rgb = np.array([154.0, 110.0, 93.0]) + np.sin(2 * np.pi * 1.2 * t[:, None]) * [0.13, 0.63, 0.07]
    regions = {name: rgb + rng.normal(0, 1.5, rgb.shape) for name in worker.ROI_INDICES}
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    tracker = Tracker()
    tracker.report = QualityReport(True, 89, [], {"yaw_deg": 4.6, "mean_y": 115})
    dynamic = worker.Stream("POS")
    combined = worker.Stream("POS", average=True)
    assert not window.average.isChecked()
    assert dynamic.pipeline.min_roi_snr_db == combined.pipeline.min_roi_snr_db == 0
    for i, ts in enumerate(t):
        tracker.observe = lambda f, s, j=i: (
            {name: SimpleNamespace(rgb=x[j], pixel_count=100) for name, x in regions.items()},
            None,
        )
        rejected = dynamic.observe(tracker, frame, ts, 30, None)
        accepted = combined.observe(tracker, frame, ts, 30, None)
    _, failed, est, span = rejected
    assert est is None and failed["primary_reason"] == "low_snr"
    assert failed["live_bpm"] is None and failed["frame_reasons"] == ""
    assert failed["region_mode"] == "dynamic" and failed["combined_snr_db"] > 0
    assert failed["matched_snr_timestamp_sec"] == 10 and failed["matched_checks"] == 11
    assert failed["combined_passes"] > 0
    assert failed["combined_snr_db"] == accepted[1]["combined_snr_db"]
    assert all(failed[name + "_snr_db"] < 0 for name in regions)
    window.render_live(failed, est, span)
    window.more.click()
    assert "forehead" in window.details.text() and "dB" in window.strength.text()
    assert "+4.6°" in window.yaw.text() and window.bpm.text() == "—"
    assert "Average three" in window.guidance.text()
    assert "Regional" in window.comparison.text() and "Average" in window.comparison.text()
    assert "-" in window.strength.text()
    _, passed, est, span = accepted
    assert passed["combined_snr_db"] >= 0 and est.bpm == pytest.approx(72, abs=1)
    assert passed["region_mode"] == "combined" and passed["snr_timestamp_sec"] == 10
    session.export_csv(tmp_path / "local.csv", {}, [failed, passed])
    with (tmp_path / "local.csv").open(encoding="utf-8-sig", newline="") as handle:
        first, last = csv.DictReader(s for s in handle if not s.startswith("#"))
    assert float(first["forehead_snr_db"]) < 0 and not first["live_bpm"]
    assert last["region_mode"] == "combined" and last["live_bpm"]
    tracker.report = QualityReport(
        False, 32, ["EXCESSIVE_ROTATION"], {"yaw_deg": 29.0}, ("head_pose_yaw",)
    )
    _, row, est, _ = combined.observe(tracker, frame, 10.04, 30, None)
    assert row["frame_reasons"] == "head_pose_yaw" and est is None
    _, row, est, _ = combined.observe(Tracker(), frame, 10.08, 30, None)
    assert row["primary_reason"] == "missing_region" and est is None


def test_combined_mode_does_not_report_flat_signal_or_keep_old_scores():
    stream = worker.Stream("POS", average=True)
    tracker = Tracker()
    tracker.observe = lambda f, s: (
        {
            k: SimpleNamespace(rgb=np.array([150.0, 107.0, 80.0]), pixel_count=100)
            for k in worker.ROI_INDICES
        },
        None,
    )
    for i in range(301):
        _, row, estimate, _ = stream.observe(
            tracker, np.zeros((8, 8, 3), np.uint8), i / 30, 30, None
        )
    assert row["live_bpm"] is None and estimate is None
    assert row["primary_reason"] == "flat_signal"
    stream.pipeline.reset()
    assert stream.pipeline.snr_timestamp is None and not stream.pipeline.roi_snr_db


def test_consecutive_pose_rejections_do_not_masquerade_as_camera_gap():
    p = worker.Stream("POS").pipeline
    p.update_regions(0, {"forehead": [120, 115, 95]})
    bad = QualityReport(False, 20, ["EXCESSIVE_ROTATION"], {}, ("head_pose_yaw",))
    for i in range(1, 20):
        p.update_regions(i / 30, {}, bad)
    assert p.duration == 0 and "rejected_frame_gap" in p.window_reasons
    assert "clock_gap" not in p.window_reasons
    p.update_regions(1, {"forehead": [120, 115, 95]})
    p.update_regions(2, {"forehead": [120, 115, 95]})
    assert "clock_gap" in p.window_reasons


def test_matched_checks_resync_after_missing_region():
    """A missed update must not permanently offset the paired half-second clocks."""
    stream = worker.Stream("POS")
    tracker = Tracker()
    frame = np.zeros((16, 16, 3), np.uint8)
    for i in range(496):
        t = i / 30
        rgb = np.array([150.0, 110.0, 91.0]) + np.sin(2 * np.pi * t * 1.2) * np.array(
            [0.5, 2.0, 0.25]
        )
        regions = {name: SimpleNamespace(rgb=rgb, pixel_count=100) for name in worker.ROI_INDICES}
        if i == 165:
            del regions["left_cheek"]
        tracker.observe = lambda frame, t, actual=regions: (actual, None)
        _, row, _, _ = stream.observe(tracker, frame, t, 30, None)
        if i == 150:
            assert row["matched_checks"] == 1 and row["matched_snr_timestamp_sec"] == t
        if 165 <= i <= 465:
            assert row["matched_checks"] == 1 and row["matched_snr_timestamp_sec"] is None
    assert row["matched_checks"] == 3 and row["regional_passes"] == row["combined_passes"] == 3


def test_windows_alternate_readback_and_unknown_fallback(window):
    first = Device("MJPG")
    other = Device("YUY2")
    got, m = session.open_camera(0, lambda _: first, alternate=lambda _: other)
    assert first.released and got is other and m["negotiated_fourcc"] == "YUY2"
    assert len(m["app_source_sha256"]) == 64
    devices = [Device("MJPG") for _ in range(5)]
    devices[-1].get = lambda _: 0
    remaining = iter(devices)
    got, m = session.open_camera(0, lambda _: next(remaining), alternate=lambda _: next(remaining))
    assert all(c.released for c in devices[:-1]) and got is devices[-1]
    assert m["negotiated_fourcc"] == "Unknown"
    window.opened(m)
    assert window.lossy.isVisible() and "unknown" in window.lossy.text().lower()


@pytest.mark.parametrize("before", [True, False])
def test_live_option_confirmed_in_worker_and_export(qt, tmp_path, before):
    cap = Device("YUY2")

    def factory(index, engine, store):
        return worker.Worker(
            index,
            engine,
            store,
            tracker=Tracker,
            camera=lambda i: (
                cap,
                dict(
                    camera_index=i,
                    backend="DSHOW",
                    camera_name="mock",
                    negotiated_fourcc="YUY2",
                    resolution="160x120",
                ),
            ),
        )

    w = Window(worker_factory=factory)

    def wait_for(mode):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            qt.processEvents()
            if w.worker.rows and w.worker.rows[-1]["region_mode"] == mode:
                return
            time.sleep(0.005)
        pytest.fail("Worker mode did not change")

    w.show()
    try:
        if before:
            w.average.click()
        w.start.click()
        if not before:
            wait_for("dynamic")
            w.average.click()
        wait_for("combined")
        assert "AVERAGED" in w.live.text()
        w.average.click()
        wait_for("dynamic")
        assert "REGIONAL" in w.live.text()
    finally:
        w.close()
        assert w.worker.wait(3000)
        qt.processEvents()
    path = tmp_path / "switch.csv"
    session.export_csv(path, w.worker.metadata, w.worker.rows)
    with path.open(encoding="utf-8-sig", newline="") as f:
        modes = {
            r["region_mode"] for r in csv.DictReader(line for line in f if not line.startswith("#"))
        }
    assert modes == {"dynamic", "combined"}


class DirectShowDevice(Device):
    def __init__(self, wb=True, rate=0.0):
        super().__init__("YUY2")
        self.controls = {
            cv2.CAP_PROP_EXPOSURE: -5.0,
            cv2.CAP_PROP_AUTO_WB: 1.0 if wb else -1.0,
            cv2.CAP_PROP_FPS: rate,
        }
        self.wb = wb
        self.operations = []

    def set(self, k, value):
        self.operations.append((k, value))
        if k == cv2.CAP_PROP_AUTO_WB and not self.wb:
            return False
        if k in (cv2.CAP_PROP_AUTO_WB, cv2.CAP_PROP_EXPOSURE):
            self.controls[k] = value
        return True

    def get(self, k):
        if k == cv2.CAP_PROP_FOURCC:
            return cv2.VideoWriter_fourcc(*self.codec)
        return self.controls.get(k, -1.0)


def test_directshow_request_and_readback():
    device = DirectShowDevice()
    _, m = session.open_camera(0, lambda _: device)
    assert device.operations == [
        (cv2.CAP_PROP_FRAME_WIDTH, 640),
        (cv2.CAP_PROP_FRAME_HEIGHT, 480),
        (cv2.CAP_PROP_FPS, 30),
        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2")),
    ]
    assert m["reported_fps"] == "unknown" and m["resolution"] == "640x480"
    bad = DirectShowDevice()
    bad.read = lambda: (True, np.zeros((720, 1280, 3), np.uint8))
    caps = iter([bad, Device("NV12")])
    _, m = session.open_camera(0, lambda _: next(caps))
    assert bad.released and m["negotiated_fourcc"] == "NV12"


@pytest.mark.parametrize(("wb", "state"), [(True, "readback_confirmed"), (False, "partial")])
def test_hold_exposure_even_with_unknown_ae_and_restore_on_error(monkeypatch, tmp_path, wb, state):
    cap = DirectShowDevice(wb)
    tracker = Tracker()
    tracker.report = QualityReport(True, 90, [], {"mean_y": 93})
    times = iter([0.0, 0.4, 0.8, 1.2, 1.6, 2.0])

    def read(camera):
        t = next(times, None)
        if t is None:
            raise RuntimeError("simulated disconnect")
        return camera.read()[1], t

    monkeypatch.setattr(session, "read_frame", read)
    w = worker.Worker(
        0,
        "POS",
        tmp_path / "unused",
        camera=lambda i: (cap, {"backend": "DSHOW"}),
        tracker=lambda: tracker,
    )
    w.run()
    assert w.metadata["isp_locked"] == state
    assert w.metadata["exposure"] == -5 and w.metadata["auto_exposure_mode"] == -1
    assert w.metadata["auto_wb_restored"] is wb
    assert cap.released and cap.operations == [
        (cv2.CAP_PROP_AUTO_WB, 0.0),
        (cv2.CAP_PROP_EXPOSURE, -5.0),
        (cv2.CAP_PROP_AUTO_WB, 1.0),
    ]
    assert w.metadata["mean_y_after_lock"] == 93


def test_dim_warning_precedes_snr_without_changing_acceptance(window):
    tracker = Tracker()
    tracker.report = QualityReport(True, 68, [], {"mean_y": 59.9})
    _, row, estimate, duration = worker.Stream("POS").observe(
        tracker, np.zeros((32, 32, 3), np.uint8), 1, 30, None
    )
    assert not row["frame_reasons"]
    row["primary_reason"] = "low_snr"
    row["forehead_snr_db"] = -2
    window.render_live(row, estimate, duration)
    assert "Add front light" in window.guidance.text()
    row["mean_y"] = 60
    window.render_live(row, estimate, duration)
    assert "Low SNR" in window.guidance.text()


def test_weighted_live_pool_matches_pixel_totals():
    regions = {
        k: SimpleNamespace(rgb=np.array([j + 10, j + 5, j * 3.0]), pixel_count=(j + 1) * 100)
        for j, k in enumerate(worker.ROI_INDICES)
    }
    expanded = np.vstack([np.tile(r.rgb, (r.pixel_count, 1)) for r in regions.values()])
    np.testing.assert_allclose(
        worker.pool_skin_pixels(regions, worker.ROI_INDICES), expanded.mean(axis=0)
    )
    regions["left_cheek"].pixel_count = 0
    assert worker.pool_skin_pixels(regions, worker.ROI_INDICES) is None
    del regions["left_cheek"]
    assert worker.pool_skin_pixels(regions, worker.ROI_INDICES) is None


def test_live_pitch_parity_keeps_roll_yaw():
    from app.core.quality_gate import frame_checks

    def axes(pose):
        return frame_checks(worker.DEFAULT_QUALITY, 100, 100, 0, 1, 0, pose)[1]

    assert not axes((20, 28, -20))
    assert axes((21, 29, -21)) == ("head_pose_yaw", "head_pose_pitch", "head_pose_roll")


@pytest.mark.parametrize(
    "kind",
    [
        "flat_signal",
        "no_supported_regions",
        "short_window",
        "low_snr",
        "temporal_frame_support",
        "no_signal",
    ],
)
def test_scan_refusal_codes(kind, monkeypatch):
    scanner = SimpleNamespace(analyze_crops=lambda *a, **k: SimpleNamespace(status="ok", bpm=72))
    clip = clip_with_wave()
    if kind == "flat_signal":
        clip.samples = [clip.samples[0]] * 300
    elif kind == "no_supported_regions":
        clip.samples = [{}] * 300
    elif kind == "temporal_frame_support":
        clip.samples[:90] = [{}] * 90
    elif kind == "short_window":
        monkeypatch.setattr(
            scan, "fuse_rois", lambda x, *a: worker_fusion({"forehead": x["forehead"][:32]})
        )
    elif kind == "low_snr":
        monkeypatch.setattr(scan, "fuse_rois", lambda x, *a: worker_fusion(x, min_roi_snr_db=500))
    else:

        def unknown(*args):
            raise scan.dsp.NoSignalError("other diagnostic")

        monkeypatch.setattr(scan, "fuse_rois", unknown)
    from app.core.multi_roi import fuse_rois as worker_fusion

    with pytest.raises(scan.ScanError) as exc:
        clip.analyze(scanner)
    assert exc.value.code == kind
