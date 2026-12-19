"""Display-only painting. The native image is never mirrored or modified in memory."""

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

MINT = "#93efd2"
FAINT = "#345159"
TEXT = "#a3bac1"
PAPER = "#ecf7fa"
CENTER = Qt.AlignmentFlag.AlignCenter


def pen(color, width=1):
    return QPen(
        QColor(color),
        width,
        Qt.PenStyle.SolidLine,
        Qt.PenCapStyle.RoundCap,
        Qt.PenJoinStyle.RoundJoin,
    )


def path(points):
    line = QPainterPath()
    line.moveTo(*points[0])
    for xy in points[1:]:
        line.lineTo(*xy)
    return line


class Mark(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedSize(38, 38)

    def paintEvent(self, _):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(QColor(MINT))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawRoundedRect(QRectF(self.rect()), 12, 12)
            p.setPen(pen("#103238", 2.4))
            p.drawPath(path([(6, 20), (12, 20), (16, 10), (21, 28), (25, 17), (28, 20), (32, 20)]))


class Preview(QWidget):
    def __init__(self):
        super().__init__()
        self.image = None
        self.mirror = True
        self.setMinimumSize(360, 224)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_mirror(self, value):
        self.mirror = value
        self.update()

    def paintEvent(self, _):
        w, h = self.width(), self.height()
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            bounds = QPainterPath()
            bounds.addRoundedRect(QRectF(self.rect()), 13, 13)
            p.setClipPath(bounds)
            p.fillRect(self.rect(), QColor("#091419"))
            if self.image is not None:
                scale = min(w / self.image.width(), h / self.image.height())
                sx, sy = self.image.width() * scale, self.image.height() * scale
                if self.mirror:
                    p.translate(w, 0)
                    p.scale(-1, 1)
                p.drawImage(QRectF((w - sx) / 2, (h - sy) / 2, sx, sy), self.image)
                return
            p.setPen(pen("#102428"))
            for x in range(w // 2 % 24, w, 24):
                for y in range(h // 2 % 24, h, 24):
                    p.drawPoint(x, y)
            p.save()
            p.translate(w / 2, h / 2 - 32)
            p.setPen(pen("#3e706a", 2))
            for dx in (-1, 1):
                for dy in (-1, 1):
                    p.drawPath(path([(dx * 31, dy * 50), (dx * 49, dy * 50), (dx * 49, dy * 32)]))
            p.setPen(pen(MINT, 2))
            p.drawEllipse(QRectF(-28, -38, 56, 74))
            p.drawLine(-13, -7, -10, -7)
            p.drawLine(10, -7, 13, -7)
            p.drawArc(QRectF(-11, 2, 22, 18), 205 * 16, 130 * 16)
            p.restore()
            p.setPen(QColor(PAPER))
            p.setFont(QFont("Segoe UI", 13, QFont.Weight.DemiBold))
            p.drawText(QRectF(0, h / 2 + 32, w, 30), CENTER, "Ready for your camera")
            p.setPen(QColor(TEXT))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(
                QRectF(0, h / 2 + 61, w, 26), CENTER, "Face the light and keep your head level."
            )


class Waveform(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(76)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.samples = []

    def paintEvent(self, _):
        w, h = self.width(), self.height()
        with QPainter(self) as p:
            p.setPen(pen("#20343d"))
            for i in range(11):
                p.drawLine(int(i * (w - 1) / 10), 0, int(i * (w - 1) / 10), h)
            for i in range(5):
                p.drawLine(0, int(i * (h - 1) / 4), w, int(i * (h - 1) / 4))
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            if len(self.samples) < 2:
                p.setPen(QColor(TEXT))
                p.drawText(self.rect(), CENTER, "Waiting for a supported pulse")
                return
            scale = 0.43 * h / max(1e-12, max(abs(self.samples)))
            pts = [
                (i * w / (len(self.samples) - 1), h / 2 - float(y) * scale)
                for i, y in enumerate(self.samples)
            ]
            p.setPen(pen(MINT, 1.8))
            p.drawPath(path(pts))
            p.setBrush(QColor(MINT))
            p.drawEllipse(QPointF(w - 3, pts[-1][1]), 2.5, 2.5)
