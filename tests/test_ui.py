import os
import time
import json
from zipfile import ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, QPointF, QSettings, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QMessageBox

from makelabel.app import MainWindow, STYLE
from makelabel.domain import Annotation
from makelabel.project import Project
from makelabel.project_backup import import_project_annotations


@pytest.fixture(scope="module")
def app():
    application = QApplication.instance() or QApplication([])
    application.setStyleSheet(STYLE)
    yield application


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setattr("makelabel.app.QSettings", lambda *args: QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))
    source = tmp_path / "images"
    source.mkdir()
    for i in range(3):
        _, data = cv2.imencode(".png", np.full((400, 600, 3), 30 + i * 30, dtype=np.uint8))
        data.tofile(str(source / f"{i}.png"))
    project = Project.create(source, tmp_path / "project", ["stone"])
    win = MainWindow()
    win.show()
    app.processEvents()
    win.load_project(project)
    app.processEvents()
    yield win
    if win.worker:
        win.cancel_worker()
        wait_worker(win, app)
    win.canvas.clear_prompts()
    win.save_current()
    win.close()
    app.processEvents()


def wait_worker(window, app):
    deadline = time.monotonic() + 10
    while window.worker and time.monotonic() < deadline:
        app.processEvents()
        QTest.qWait(10)
    assert window.worker is None


def test_mouse_polygon_save_navigation_and_undo(window, app):
    window.set_tool("polygon")
    for x, y in ((100, 80), (300, 90), (280, 240), (110, 250)):
        position = window.canvas.mapFromScene(QPointF(x, y))
        QTest.mouseClick(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=position)
    QTest.keyClick(window.canvas, Qt.Key.Key_Return)
    app.processEvents()
    assert len(window.document["annotations"]) == 1
    assert window.dirty
    window.files.setCurrentRow(1)
    app.processEvents()
    assert window.project.load("0.png")["processed"]
    window.files.setCurrentRow(0)
    app.processEvents()
    assert len(window.document["annotations"]) == 1
    annotation = window.document["annotations"][0]
    window.canvas.select(annotation.id)
    window.delete_selected()
    assert not window.document["annotations"]
    window.restore(-1)
    assert len(window.document["annotations"]) == 1
    assert not window.document["reviewed"]


def test_vertex_drag_keeps_image_coordinates(window, app):
    window.add_shape(Annotation([[100, 100], [300, 100], [300, 260], [100, 260]]))
    window.set_tool("select")
    app.processEvents()
    start = window.canvas.mapFromScene(QPointF(100, 100))
    end = window.canvas.mapFromScene(QPointF(130, 120))
    QTest.mousePress(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(window.canvas.viewport(), end, delay=20)
    QTest.mouseRelease(window.canvas.viewport(), Qt.MouseButton.LeftButton, pos=end)
    app.processEvents()
    assert np.allclose(window.document["annotations"][0].points[0], [130, 120], atol=2)
    window.save_current()
    restored = window.project.load("0.png")["annotations"][0]
    assert np.allclose(restored.points[0], [130, 120], atol=2)


def test_sam_preview_replaces_only_target_and_can_undo(window, app, monkeypatch):
    window.add_shape(Annotation([[20, 20], [120, 20], [120, 120], [20, 120]]))
    window.add_shape(Annotation([[200, 20], [300, 20], [300, 120], [200, 120]]))
    first, second = window.document["annotations"]
    window.canvas.select(first.id)
    monkeypatch.setattr(window, "_check_model_paths", lambda needed: True)
    replacement = Annotation([[22, 22], [118, 22], [118, 118], [22, 118]], source="sam-prompt")
    monkeypatch.setattr(window.engine, "prompt", lambda *args: [replacement])
    window.sam_prompt(True)
    assert not window.undo_action.isEnabled()
    assert not window.delete_action.isEnabled()
    wait_worker(window, app)
    assert window.undo_action.isEnabled()
    assert window.canvas.preview
    assert [a.id for a in window.document["annotations"]] == [first.id, second.id]
    window.accept_preview()
    assert {a.id for a in window.document["annotations"]} == {second.id, replacement.id}
    window.restore(-1)
    assert {a.id for a in window.document["annotations"]} == {first.id, second.id}


def test_sam_alt_click_removes_one_nearby_prompt_and_invalidates_preview(window):
    canvas = window.canvas
    annotation = Annotation([[20, 20], [120, 20], [120, 120], [20, 120]])
    window.add_shape(annotation)
    window.save_current()
    window.set_tool("points")
    canvas.pending_box = [50, 50, 250, 250]
    canvas.scale(1.6, 1.6)
    foreground = canvas.mapFromScene(QPointF(280, 170))
    nearby_foreground = foreground + QPoint(6, 0)
    background = foreground + QPoint(24, 0)
    viewport = canvas.viewport()
    left, right = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
    alt = Qt.KeyboardModifier.AltModifier
    QTest.mouseClick(viewport, left, pos=foreground)
    QTest.mouseClick(viewport, left, pos=nearby_foreground)
    QTest.mouseClick(viewport, right, pos=background)
    first, _, third = canvas.prompt_points
    window.worker_result({"kind": "prompt", "annotations": [annotation.clone()], "target": annotation.id})
    assert window.accept_preview_button.isEnabled()

    QTest.mouseClick(viewport, left, alt, pos=foreground + QPoint(5, 0))

    assert canvas.prompt_points == [first, third]
    assert canvas.prompt_labels == [1, 0]
    assert canvas.pending_box == [50, 50, 250, 250]
    assert window.document["annotations"] == [annotation]
    assert not window.dirty
    assert not canvas.preview
    assert window.preview_target is None
    assert not window.accept_preview_button.isEnabled()

    QTest.mouseClick(viewport, left, alt, pos=background + QPoint(24, 0))
    assert canvas.prompt_points == [first, third]
    QTest.mouseClick(viewport, left, alt, pos=background)
    assert canvas.prompt_points == [first]
    assert canvas.prompt_labels == [1]


def test_batch_skips_existing_annotations_and_saves_unreviewed(window, app, monkeypatch):
    window.add_shape(Annotation([[20, 20], [120, 20], [120, 120], [20, 120]]))
    window.save_current()
    original_id = window.document["annotations"][0].id
    visited = []
    def automatic(image, key, *args):
        visited.append(key[0])
        return [Annotation([[30, 30], [130, 30], [130, 130], [30, 130]], source="sam-auto")], ""
    monkeypatch.setattr(window, "_check_model_paths", lambda needed: True)
    monkeypatch.setattr(window.engine, "automatic", automatic)
    window.auto_batch()
    wait_worker(window, app)
    assert len(visited) == 2
    assert window.project.load("0.png")["annotations"][0].id == original_id
    for relative in ("1.png", "2.png"):
        document = window.project.load(relative)
        assert document["processed"] and not document["reviewed"]


def test_review_becomes_unreviewed_after_edit_and_undo_restores_it(window):
    window.add_shape(Annotation([[20, 20], [120, 20], [120, 120], [20, 120]]))
    window.review_next()
    assert window.project.load("0.png")["reviewed"]
    window.files.setCurrentRow(0)
    annotation = window.document["annotations"][0]
    window.canvas.select(annotation.id)
    window.delete_selected()
    assert not window.document["reviewed"]
    window.restore(-1)
    assert window.document["reviewed"]


def test_web_shortcuts_cycle_layers_and_delete_complete_contours(window, app):
    first = Annotation([[50, 50], [140, 50], [140, 150], [50, 150]])
    second = Annotation([[80, 60], [160, 60], [160, 140], [80, 140]])
    partial = Annotation([[150, 50], [240, 50], [240, 120], [150, 120]])
    for annotation in (first, second, partial):
        window.add_shape(annotation)
    window.activateWindow()
    window.canvas.setFocus()
    app.processEvents()
    viewport = window.canvas.viewport()
    overlap = window.canvas.mapFromScene(QPointF(100, 95))
    for expected in (second, first, second):
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=overlap)
        assert window.canvas.selected() == expected

    QTest.keyClick(window.canvas, Qt.Key.Key_B, Qt.KeyboardModifier.ShiftModifier)
    assert window.canvas.tool == "delete-box"
    start = window.canvas.mapFromScene(QPointF(30, 30))
    end = window.canvas.mapFromScene(QPointF(180, 180))
    QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(viewport, end)
    QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)
    assert window.document["annotations"] == [partial]
    QTest.keyClick(window.canvas, Qt.Key.Key_Z)
    assert window.document["annotations"] == [first, second, partial]

    window.search.setFocus()
    QTest.keyClicks(window.search, "qezwk")
    assert window.search.text() == "qezwk"
    assert window.current == "0.png"


def test_continuous_sam_adds_on_release_and_stays_undoable(window, app, monkeypatch):
    monkeypatch.setattr(window, "_check_model_paths", lambda _: True)
    boxes = []

    def prompt(image, key, settings, class_id, points, labels, box, progress, cancel):
        boxes.append(box)
        left, top, right, bottom = box
        return [Annotation([[left, top], [right, top], [right, bottom], [left, bottom]], source="sam-prompt")]

    monkeypatch.setattr(window.engine, "prompt", prompt)
    window.activateWindow()
    window.canvas.setFocus()
    app.processEvents()
    QTest.keyClick(window.canvas, Qt.Key.Key_K)
    assert window.continuous_action.isChecked()
    viewport = window.canvas.viewport()
    for offset in (0, 120):
        start = window.canvas.mapFromScene(QPointF(30 + offset, 30))
        end = window.canvas.mapFromScene(QPointF(120 + offset, 110))
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=end)
        wait_worker(window, app)
    assert len(boxes) == len(window.document["annotations"]) == 2
    assert not window.canvas.preview and window.continuous_action.isChecked()
    QTest.keyClick(window.canvas, Qt.Key.Key_Escape)
    assert not window.continuous_action.isChecked()
    QTest.keyClick(window.canvas, Qt.Key.Key_Z)
    assert len(window.document["annotations"]) == 1


def test_desktop_export_and_backup_use_web_formats(window, app, tmp_path, monkeypatch):
    annotation = Annotation([[50, 50], [140, 50], [140, 150], [50, 150]])
    expected_reviewed = {"0.png", "1.png"}
    for name in window.project.images:
        window.project.save(name, [annotation], 600, 400, reviewed=name in expected_reviewed, processed=True)
    assert window.document["processed"] is False
    window.refresh_files()
    assert "已审核 2" in window.file_stats.text()
    assert window.document["processed"] is False

    monkeypatch.setattr(QMessageBox, "information", lambda *args: None)
    failures = []
    monkeypatch.setattr(window, "error", lambda *args: failures.append(args))
    output = tmp_path / "dataset"

    def set_export_options():
        dialog = app.activeModalWidget()
        export_button = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        assert dialog.augmentation_count.text() == ""
        assert not dialog.augmentation_count.isEnabled()
        assert export_button.isEnabled()
        dialog.directory.setText(str(output))
        dialog.grouped.setChecked(False)
        dialog.augment.setChecked(True)
        assert not export_button.isEnabled()
        dialog.augmentation_count.setText("21")
        assert not export_button.isEnabled()
        dialog.augmentation_count.clear()
        QTest.keyClicks(dialog.augmentation_count, "3")
        assert export_button.isEnabled()
        dialog.augmentation_mode.setCurrentIndex(dialog.augmentation_mode.findData("grid"))
        export_button.click()

    QTimer.singleShot(0, set_export_options)
    window.export_dialog()
    wait_worker(window, app)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"] == {"train": 4, "val": 1, "objects": 5, "augmented": 3}
    assert {entry["augmentation"]["effect"] for entry in manifest["files"] if "augmentation" in entry} == {"grid"}

    destination = tmp_path / "backup.zip"

    def set_backup_options():
        dialog = app.activeModalWidget()
        dialog.destination.setText(str(destination))
        dialog.include_images.setChecked(True)
        dialog.accept()

    QTimer.singleShot(0, set_backup_options)
    window.backup_dialog()
    wait_worker(window, app)
    assert not failures
    extracted = tmp_path / "extracted"
    with ZipFile(destination) as archive:
        assert archive.testzip() is None
        archive.extractall(extracted)
    restored = import_project_annotations(extracted / "images", tmp_path / "restored", extracted / "project.json")
    assert {name for name in restored.images if restored.load(name)["reviewed"]} == expected_reviewed
    assert restored.load("2.png")["annotations"] == [annotation]
