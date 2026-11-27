from __future__ import annotations

import math

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPolygonItem, QGraphicsScene, QGraphicsView

from .domain import Annotation

ACCENT = QColor("#39c7ac")


class Vertex(QGraphicsEllipseItem):
    def __init__(self, canvas, index, point):
        super().__init__(-4, -4, 8, 8)
        self.canvas, self.index = canvas, index
        self.before = None
        self.setBrush(QColor("#f3fffc"))
        self.setPen(QPen(ACCENT, 1.5))
        self.setFlags(QGraphicsItem.GraphicsItemFlag.ItemIsMovable | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
                      | QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setZValue(20)
        self.setPos(QPointF(*point))
        self.setCursor(Qt.CursorShape.SizeAllCursor)

    def mousePressEvent(self, event):
        self.before = [p[:] for p in self.canvas.selected().points]
        super().mousePressEvent(event)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionChange:
            return QPointF(max(0, min(self.canvas.image_width, value.x())), max(0, min(self.canvas.image_height, value.y())))
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene() and self.canvas.selected():
            annotation = self.canvas.selected()
            annotation.points[self.index] = [self.pos().x(), self.pos().y()]
            self.canvas.items_by_id[annotation.id].setPolygon(QPolygonF([QPointF(*p) for p in annotation.points]))
        return super().itemChange(change, value)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        annotation = self.canvas.selected()
        try:
            annotation.validate(self.canvas.image_width, self.canvas.image_height, self.canvas.class_count)
        except ValueError as error:
            annotation.points = self.before
            self.canvas.rebuild(annotation.id)
            self.canvas.message.emit(str(error))
            return
        if self.before != annotation.points:
            annotation.source = "manual"
            self.canvas.edited.emit()


class Canvas(QGraphicsView):
    edited = Signal()
    selection_changed = Signal(str)
    shape_created = Signal(object)
    message = Signal(str)
    prompts_changed = Signal()
    box_completed = Signal()
    delete_box_completed = Signal(object)
    space_pressed = Signal()
    zoom_changed = Signal(float)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor("#14191e"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setFrameShape(QGraphicsView.Shape.NoFrame)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image_width = self.image_height = 0
        self.class_count = 1
        self.annotations = []
        self.items_by_id = {}
        self.handles = []
        self._selected_id = ""
        self._rebuilding = False
        self.tool = "select"
        self.drawing = []
        self.hover = None
        self.pending_box = None
        self.prompt_points, self.prompt_labels = [], []
        self.preview = []
        self.drag_start = None
        self.panning = False
        self.pan_position = None
        self.space_down = False
        self.layer_pick = None
        self.mask_opacity = 45
        self.show_masks = True
        self.scene().selectionChanged.connect(self._scene_selection)

    def set_image(self, image: np.ndarray, annotations: list[Annotation], class_count: int):
        self._rebuilding = True
        self.scene().clear()
        self.items_by_id, self.handles = {}, []
        self.image_height, self.image_width = image.shape[:2]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, self.image_width, self.image_height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        item = self.scene().addPixmap(QPixmap.fromImage(qimage))
        item.setZValue(-100)
        self.scene().setSceneRect(QRectF(0, 0, self.image_width, self.image_height))
        self.annotations, self.class_count = annotations, class_count
        self._selected_id = ""
        self.clear_prompts()
        self._rebuilding = False
        self.rebuild()
        self.fit_image()

    def selected(self):
        return next((a for a in self.annotations if a.id == self._selected_id), None)

    def select(self, identifier):
        self.layer_pick = None
        self._selected_id = identifier
        self._rebuilding = True
        for key, item in self.items_by_id.items():
            item.setSelected(key == identifier)
        self._rebuilding = False
        self._handles()
        self.selection_changed.emit(identifier)
        self.viewport().update()

    def _scene_selection(self):
        if self._rebuilding:
            return
        identifiers = [item.data(0) for item in self.scene().selectedItems() if item.data(0)]
        self.layer_pick = None
        self._selected_id = identifiers[0] if identifiers else ""
        self._handles()
        self.selection_changed.emit(self._selected_id)
        self.viewport().update()

    def _handles(self):
        for handle in self.handles:
            self.scene().removeItem(handle)
        self.handles = []
        annotation = self.selected()
        if annotation and self.tool == "select":
            # Extremely dense contours can be simplified explicitly via the inspector.
            for index, point in enumerate(annotation.points):
                handle = Vertex(self, index, point)
                self.scene().addItem(handle)
                self.handles.append(handle)

    def rebuild(self, selected_id=None):
        self._rebuilding = True
        for item in self.items_by_id.values():
            self.scene().removeItem(item)
        self.items_by_id = {}
        for annotation in self.annotations:
            item = QGraphicsPolygonItem(QPolygonF([QPointF(*p) for p in annotation.points]))
            color = QColor("#efbd67") if annotation.warning else QColor(ACCENT)
            pen = QPen(color, 1.5)
            pen.setCosmetic(True)
            item.setPen(pen)
            fill = QColor(color)
            fill.setAlpha(self.mask_opacity if self.show_masks else 0)
            item.setBrush(fill)
            item.setData(0, annotation.id)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, True)
            item.setZValue(1)
            self.scene().addItem(item)
            self.items_by_id[annotation.id] = item
        self._rebuilding = False
        self.select(self._selected_id if selected_id is None else selected_id)

    def set_tool(self, tool):
        self.layer_pick = None
        self.tool = tool
        self.drawing = []
        self.hover = None
        self.drag_start = None
        self.setCursor(Qt.CursorShape.ArrowCursor if tool == "select" else Qt.CursorShape.CrossCursor)
        self._handles()
        self.viewport().update()

    def clear_prompts(self):
        self.pending_box = None
        self.drag_start = None
        self.prompt_points, self.prompt_labels = [], []
        self.drawing = []
        self.hover = None
        self._prompts_edited()

    def _prompts_edited(self):
        self.preview = []
        self.viewport().update()
        self.prompts_changed.emit()

    def _remove_prompt_at(self, viewport_position):
        # Compare in viewport pixels so the hit area follows the marker at every zoom.
        scene_to_view = self.viewportTransform()
        index_to_remove = None
        nearest_squared = 8 ** 2
        for index in reversed(range(len(self.prompt_points))):
            center = scene_to_view.map(QPointF(*self.prompt_points[index]))
            delta = viewport_position - center
            distance_squared = delta.x() ** 2 + delta.y() ** 2
            if distance_squared < nearest_squared:
                nearest_squared = distance_squared
                index_to_remove = index
        if index_to_remove is None:
            return
        del self.prompt_points[index_to_remove]
        del self.prompt_labels[index_to_remove]
        self._prompts_edited()

    def fit_image(self):
        if self.image_width:
            self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoom_changed.emit(self.transform().m11())

    def _position(self, event):
        point = self.mapToScene(event.position().toPoint())
        return [max(0, min(self.image_width, point.x())), max(0, min(self.image_height, point.y()))]

    def _drag_box(self, end):
        x, y = self.drag_start
        ex, ey = end
        return [min(x, ex), min(y, ey), max(x, ex), max(y, ey)]

    def _pick_overlapping(self, position):
        items = self.items(position.toPoint())
        if items and isinstance(items[0], Vertex):
            self.layer_pick = None
            return False
        ids = [item.data(0) for item in items if isinstance(item, QGraphicsPolygonItem)]
        if len(ids) < 2:
            self.layer_pick = None
            return False
        index = 0
        if self.layer_pick:
            previous_ids, previous_index, previous_position = self.layer_pick
            if ids == previous_ids and (position - previous_position).manhattanLength() <= 8:
                index = (previous_index + 1) % len(ids)
                position = previous_position
        self.select(ids[index])
        self.layer_pick = (ids, index, position)
        return True

    def wheelEvent(self, event):
        if not self.image_width:
            return
        factor = 1.18 if event.angleDelta().y() > 0 else 1 / 1.18
        self.layer_pick = None
        scale = self.transform().m11() * factor
        if 0.015 <= scale <= 30:
            self.scale(factor, factor)
            self.zoom_changed.emit(self.transform().m11())
        event.accept()

    def mousePressEvent(self, event):
        self.setFocus()
        if not self.image_width:
            return super().mousePressEvent(event)
        if event.button() == Qt.MouseButton.MiddleButton or (
            self.space_down and event.button() == Qt.MouseButton.LeftButton
        ):
            self.layer_pick = None
            self.panning = True
            self.pan_position = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        point = self._position(event)
        if self.tool == "points" and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                if event.button() == Qt.MouseButton.LeftButton:
                    self._remove_prompt_at(event.position())
            else:
                self.prompt_points.append(point)
                self.prompt_labels.append(int(event.button() == Qt.MouseButton.LeftButton))
                self._prompts_edited()
        elif self.tool == "polygon" and event.button() == Qt.MouseButton.LeftButton:
            if not self.drawing or math.dist(self.drawing[-1], point) > 0.1:
                self.drawing.append(point)
        elif self.tool in ("box", "delete-box", "freehand") and event.button() == Qt.MouseButton.LeftButton:
            if self.tool == "delete-box" and not self.sceneRect().contains(self.mapToScene(event.position().toPoint())):
                return
            self.drag_start = point
            self.drawing = [point] if self.tool == "freehand" else []
            if self.tool in ("box", "delete-box"):
                self.pending_box = None
        elif self.tool == "select" and event.button() == Qt.MouseButton.LeftButton and (
            (event.modifiers() & Qt.KeyboardModifier.AltModifier and self.selected() is not None)
            or self._pick_overlapping(event.position())
        ):
            event.accept()
            return
        elif self.tool == "select" and event.button() == Qt.MouseButton.RightButton:
            item = self.itemAt(event.position().toPoint())
            if isinstance(item, Vertex):
                annotation = self.selected()
                if len(annotation.points) > 3:
                    before = [p[:] for p in annotation.points]
                    del annotation.points[item.index]
                    try:
                        annotation.validate(self.image_width, self.image_height, self.class_count)
                    except ValueError as error:
                        annotation.points = before
                        self.message.emit(str(error))
                    else:
                        annotation.source = "manual"
                        self.edited.emit()
                    self.rebuild()
                else:
                    self.message.emit("轮廓至少保留 3 个顶点")
            return
        else:
            return super().mousePressEvent(event)
        self.viewport().update()
        event.accept()

    def mouseMoveEvent(self, event):
        if self.panning:
            delta = event.position() - self.pan_position
            self.pan_position = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - round(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - round(delta.y()))
            return
        self.hover = self._position(event)
        if self.tool in ("box", "delete-box") and self.drag_start:
            self.pending_box = self._drag_box(self.hover)
        elif self.tool == "freehand" and self.drag_start:
            if math.dist(self.drawing[-1], self.hover) > max(1, 2 / self.transform().m11()):
                self.drawing.append(self.hover)
        self.viewport().update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.panning:
            self.panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor if self.tool == "select" else Qt.CursorShape.CrossCursor)
            return
        if self.tool in ("box", "delete-box") and self.drag_start and event.button() == Qt.MouseButton.LeftButton:
            box = self._drag_box(self._position(event))
            self.drag_start = None
            if box[2] - box[0] < 2 or box[3] - box[1] < 2:
                self.pending_box = None
                self._prompts_edited()
                self.message.emit("框选区域过小")
            elif self.tool == "box":
                self.pending_box = box
                self._prompts_edited()
                self.box_completed.emit()
            else:
                self.pending_box = None
                self.viewport().update()
                self.delete_box_completed.emit(box)
        elif self.tool == "freehand" and self.drag_start:
            self.drag_start = None
            if len(self.drawing) >= 3:
                self.drawing = cv2.approxPolyDP(np.asarray(self.drawing, dtype=np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2).tolist()
            self.finish_polygon()
        else:
            super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.tool == "polygon":
            self.finish_polygon()
            return
        if self.tool == "select" and self.selected():
            if self.layer_pick and not event.modifiers() & Qt.KeyboardModifier.AltModifier:
                self._pick_overlapping(event.position())
                event.accept()
                return
            point = self._position(event)
            annotation = self.selected()
            points = annotation.points
            best = None
            for index, a in enumerate(points):
                b = points[(index + 1) % len(points)]
                ab = np.asarray(b) - a
                t = np.clip(np.dot(np.asarray(point)-a, ab) / max(1e-9, np.dot(ab, ab)), 0, 1)
                projection = np.asarray(a) + t * ab
                distance = math.dist(point, projection)
                if best is None or distance < best[0]:
                    best = (distance, index, projection.tolist())
            if best and best[0] * self.transform().m11() < 14 and all(math.dist(best[2], p) > 0.1 for p in points):
                points.insert(best[1] + 1, best[2])
                annotation.source = "manual"
                self.rebuild()
                self.edited.emit()
                return
        super().mouseDoubleClickEvent(event)

    def finish_polygon(self):
        if len(self.drawing) < 3:
            self.message.emit("请至少绘制 3 个顶点")
            return
        points = [p[:] for p in self.drawing]
        if len(points) > 3 and math.dist(points[0], points[-1]) < 0.1:
            points.pop()
        annotation = Annotation(points)
        try:
            annotation.validate(self.image_width, self.image_height, self.class_count)
        except ValueError as error:
            self.message.emit(str(error))
            return
        self.drawing = []
        self.hover = None
        self.shape_created.emit(annotation)
        self.viewport().update()

    def keyPressEvent(self, event):
        shift = event.modifiers() == Qt.KeyboardModifier.ShiftModifier
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.space_down = True
                self.space_pressed.emit()
        elif self.drawing and (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) or
                               (shift and event.key() == Qt.Key.Key_D)):
            self.finish_polygon()
        elif event.key() == Qt.Key.Key_Escape:
            self.clear_prompts()
        elif self.drawing and (event.key() == Qt.Key.Key_Backspace or (shift and event.key() == Qt.Key.Key_X)):
            self.drawing.pop()
            self.viewport().update()
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self.space_down = False
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self.space_down = False
        super().focusOutEvent(event)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        scale = max(0.001, self.transform().m11())
        painter.save()
        selected = self.selected()
        if selected:
            pen = QPen(QColor("#ffffff"), 2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolygon(QPolygonF([QPointF(*p) for p in selected.points]))
        pen = QPen(ACCENT, 1.6, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.drawing:
            points = self.drawing + ([self.hover] if self.hover and self.tool == "polygon" else [])
            painter.drawPolyline(QPolygonF([QPointF(*p) for p in points]))
            painter.setBrush(ACCENT)
            for point in self.drawing:
                painter.drawEllipse(QPointF(*point), 2.5 / scale, 2.5 / scale)
        if self.pending_box:
            x1, y1, x2, y2 = self.pending_box
            painter.drawRect(QRectF(x1, y1, x2-x1, y2-y1))
        for point, label in zip(self.prompt_points, self.prompt_labels):
            color = QColor("#4de0ad" if label else "#ff7d85")
            pen = QPen(QColor("#111111"), 1.2)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(color)
            painter.drawEllipse(QPointF(*point), 5 / scale, 5 / scale)
        pen = QPen(QColor("#f5c96d"), 2, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QColor(245, 201, 109, 45))
        for annotation in self.preview:
            painter.drawPolygon(QPolygonF([QPointF(*p) for p in annotation.points]))
        painter.restore()
