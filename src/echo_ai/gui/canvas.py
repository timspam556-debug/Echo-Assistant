"""Qt canvas; all annotation coordinates stay in original pixels."""
import copy
import cv2
import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QImage, QPainter, QColor, QPen
from PySide6.QtWidgets import QWidget
from .media import display_rgb, distance

COLORS = [(0, 0, 0), (54, 201, 107), (255, 181, 46), (57, 138, 255), (239, 96, 186)]


class Canvas(QWidget):
    changed = Signal()
    def __init__(self):
        super().__init__()
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self.image = self.state = None
        self.reference = None
        self.preview_mask=None;self.preview_title=""
        self.probability = None
        self.overlay_mode = "Рабочая маска"
        self.tool, self.label, self.radius = "Просмотр", 1, 8
        self.alpha, self.spacing = .4, None
        self.zoom, self.pan = 1., QPointF()
        self.pending, self.last, self.drag = [], None, None
        self.undo_stack = []
        self.redo_stack = []
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_frame(self, image, state):
        self.image, self.state = image, state
        self.preview_mask=None;self.preview_title=""
        self.pending, self.last = [], None
        self.undo_stack = []
        self.redo_stack = []
        self.update()

    def fit(self):
        self.zoom, self.pan = 1., QPointF()
        self.update()

    def transform(self):
        h, w = self.image.shape[:2]
        scale = min(self.width()/w, self.height()/h)*self.zoom
        origin = QPointF((self.width()-w*scale)/2, (self.height()-h*scale)/2)+self.pan
        return scale, origin

    def point(self, event):
        if self.image is None:
            return None
        scale, origin = self.transform()
        p = (event.position()-origin)/scale
        h, w = self.image.shape[:2]
        if 0 <= p.x() < w and 0 <= p.y() < h:
            return [p.x(), p.y()]
        return None

    def snapshot(self):
        self.redo_stack.clear()
        self.undo_stack.append(copy.deepcopy(self.state))
        self.undo_stack = self.undo_stack[-12:]

    def undo(self):
        if self.isEnabled() and self.state is not None and self.undo_stack:
            self.redo_stack.append(copy.deepcopy(self.state))
            self.state.clear()
            self.state.update(self.undo_stack.pop())
            self.pending = []
            self.changed.emit()
            self.update()

    def redo(self):
        if self.isEnabled() and self.state is not None and self.redo_stack:
            self.undo_stack.append(copy.deepcopy(self.state))
            self.undo_stack = self.undo_stack[-12:]
            self.state.clear()
            self.state.update(self.redo_stack.pop())
            self.pending = []
            self.changed.emit()
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#101722"))
        if self.image is None:
            p.setPen(QColor("#bccbdd"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Откройте видео, последовательность или снимок")
            return
        rgb = display_rgb(self.image).copy()
        if self.overlay_mode in ("Вероятность класса 1", "Неуверенность модели") and self.probability is not None:
            # Fixed 0..1 colour scale, never normalised to this frame's extrema.
            values = np.clip(self.probability, 0., 1.)
            stops = [0., 1/3, 2/3, 1.]
            colors = np.array([[0, 0, 255], [0, 255, 255], [255, 255, 0], [255, 0, 0]])
            heat = np.stack([np.interp(values, stops, colors[:, k]) for k in range(3)], axis=-1)
            rgb = np.ascontiguousarray(((1-self.alpha)*rgb+self.alpha*heat).astype(np.uint8))
        mask = self.preview_mask if self.preview_mask is not None else self.state["mask"]
        for k in range(1, 5):
            select = (mask == k) & (self.overlay_mode in ("Рабочая маска", "Сравнение"))
            rgb[select] = ((1-self.alpha)*rgb[select]+self.alpha*np.array(COLORS[k])).astype(np.uint8)
        if self.reference is not None and self.overlay_mode in ("Эталон EchoNet", "Сравнение"):
            if self.overlay_mode == "Эталон EchoNet":
                select = self.reference.astype(bool)
            else:
                contours, _ = cv2.findContours(self.reference.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                edge = np.zeros(self.reference.shape, np.uint8)
                cv2.drawContours(edge, contours, -1, 1, 1)
                select = edge.astype(bool)
            alpha = self.alpha if self.overlay_mode == "Эталон EchoNet" else 1.0
            rgb[select] = ((1-alpha)*rgb[select]+alpha*np.array([0, 230, 255])).astype(np.uint8)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        scale, origin = self.transform()
        p.drawImage(QRectF(origin.x(), origin.y(), rgb.shape[1]*scale, rgb.shape[0]*scale), qimg)
        if self.preview_title:
            p.setPen(QColor("#ffffff"));p.drawText(12,24,self.preview_title)
        def screen(point):
            return origin+QPointF(*point)*scale
        p.setPen(QPen(QColor("#ffdf70"), 2))
        for line in self.state["lines"]:
            a, b = map(screen, line)
            p.drawLine(a, b)
            for point in (a, b):
                p.drawEllipse(point, 3, 3)
            unit = "мм" if self.spacing else "px"
            p.drawText((a+b)/2, f"{distance(line, self.spacing):.2f} {unit}")
        p.setPen(QPen(QColor("#ffffff"), 2))
        for marker in self.state["markers"]:
            a = screen(marker["point"])
            p.drawEllipse(a, 4, 4)
            p.drawText(a+QPointF(6, -6), marker["text"])
        for i, point in enumerate(self.pending):
            p.drawEllipse(screen(point), 3, 3)
            if i:
                p.drawLine(screen(self.pending[i-1]), screen(point))

    def stroke(self, point):
        a = tuple(int(round(v)) for v in (self.last or point))
        b = tuple(int(round(v)) for v in point)
        value = 0 if self.tool == "Ластик" else self.label
        cv2.line(self.state["mask"], a, b, value, 2*self.radius+1)
        cv2.circle(self.state["mask"], b, self.radius, value, -1)
        self.state["edited"] = True
        self.last = point
        self.changed.emit()
        self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.drag = event.position()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.finish_polygon()
            return
        point = self.point(event)
        if point is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if self.tool in ("Кисть", "Ластик"):
            self.snapshot()
            self.stroke(point)
        elif self.tool in ("Расстояние", "Полигон"):
            self.pending.append(point)
            if self.tool == "Расстояние" and len(self.pending) == 2:
                self.snapshot()
                self.state["lines"].append(self.pending.copy())
                self.pending = []
                self.changed.emit()
            self.update()
        elif self.tool == "Метка":
            from PySide6.QtWidgets import QInputDialog
            text, ok = QInputDialog.getText(self, "Метка", "Подпись:")
            if ok and text.strip():
                self.snapshot()
                self.state["markers"].append({"point": point, "text": text.strip()})
                self.changed.emit()
                self.update()

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            self.pan += event.position()-self.drag
            self.drag = event.position()
            self.update()
        elif self.last is not None and event.buttons() & Qt.MouseButton.LeftButton:
            point = self.point(event)
            if point is not None:
                self.stroke(point)

    def mouseReleaseEvent(self, event):
        self.drag = self.last = None

    def wheelEvent(self, event):
        self.zoom = max(.25, min(12., self.zoom * (1.15 if event.angleDelta().y() > 0 else 1/1.15)))
        self.update()

    def finish_polygon(self):
        if self.tool == "Полигон" and len(self.pending) >= 3:
            self.snapshot()
            cv2.fillPoly(self.state["mask"], [np.rint(self.pending).astype(np.int32)], self.label)
            self.state["edited"] = True
            self.changed.emit()
        self.pending = []
        self.update()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polygon()
        elif event.key() == Qt.Key.Key_Escape:
            self.pending = []
            self.update()
        else:
            super().keyPressEvent(event)
