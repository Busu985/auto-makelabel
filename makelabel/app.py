from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSettings, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QFontDatabase, QKeySequence, QPalette
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QToolBar, QVBoxLayout, QWidget, QLineEdit,
)

from .canvas import Canvas
from .dialogs import BackupDialog, ExportDialog, ModelDialog, NewProjectDialog
from .domain import Annotation, History
from .inference import Engine, ModelSettings
from .project import AnnotationConflict, Project, read_image
from .project_backup import backup_name, import_project_annotations, write_project_backup
from .workers import Worker

WORKSPACE = Path(__file__).resolve().parents[1]

STYLE = """
QMainWindow, QDialog { background: #20272e; color: #e2e9ed; }
QWidget { color: #e2e9ed; font-family: 'Microsoft YaHei', 'Segoe UI'; font-size: 12px; }
QLabel#title { font-size: 23px; font-weight: 700; letter-spacing: 1px; }
QLabel#muted { color: #9aaab5; }
QLabel#section { color: #a5b4be; font-size: 11px; font-weight: 600; }
QLabel#warning { color: #efbd67; padding: 7px 0; }
QLabel#empty { color: #96a6b2; font-size: 16px; }
QPushButton, QToolButton { background: #303b44; border: 0; border-radius: 5px; padding: 8px 12px; }
QPushButton:hover, QToolButton:hover { background: #3a4a55; }
QPushButton#primary { background: #36bea4; color: #10251f; font-weight: 700; }
QPushButton#primary:hover { background: #55d0b8; }
QPushButton:disabled, QToolButton:disabled { color: #65727b; background: #273139; }
QPushButton#primary:disabled { color: #65727b; background: #273139; }
QToolButton:checked { background: #205449; color: #7fe3ce; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #151d23; padding: 7px; border: 1px solid #3c4b55; border-radius: 4px; selection-background-color: #276a5b; }
QListWidget { background: #20272e; border: 0; outline: 0; }
QListWidget::item { padding: 9px 6px; border-bottom: 1px solid #2b353d; }
QListWidget::item:selected { background: #24473f; color: #b6f6e7; }
QListWidget::item:hover { background: #2a353e; }
QToolBar { background: #20272e; border: 0; border-bottom: 1px solid #35414a; spacing: 5px; padding: 8px 12px; }
QSplitter::handle { background: #35414a; width: 1px; }
QProgressBar { background: #111a20; border: 0; border-radius: 3px; height: 6px; max-height: 6px; }
QProgressBar::chunk { background: #39c7ac; border-radius: 3px; }
QStatusBar { background: #192127; color: #a9b8c2; }
QMenuBar, QMenu { background: #20272e; }
QMenu::item:selected { background: #285348; }
QTabWidget::pane { border: 1px solid #35414a; }
QTabBar::tab { background: #29343d; padding: 10px 18px; }
QTabBar::tab:selected { background: #245347; }
QCheckBox { spacing: 7px; padding: 5px 0; }
QScrollBar:vertical { background: #1b242b; width: 9px; }
QScrollBar::handle:vertical { background: #495b67; min-height: 24px; border-radius: 4px; }
"""

STAGES = {"load_yolo": "加载 YOLO", "load_sam": "加载 SAM", "overview": "整图识别",
          "tiles": "切块识别", "review": "边界复查", "merge": "轮廓去重", "encode": "提取 SAM 图片特征",
          "sam": "SAM 精细分割", "export": "导出数据集", "backup": "备份标注", "import": "导入标注", "retry": "调整批次重试",
          "save": "保存", "done": "完成"}


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        palette = QApplication.instance().palette()
        for role, color in ((QPalette.ColorRole.Window, "#20272e"), (QPalette.ColorRole.WindowText, "#e2e9ed"),
                            (QPalette.ColorRole.Base, "#151d23"), (QPalette.ColorRole.AlternateBase, "#253039"),
                            (QPalette.ColorRole.Text, "#e2e9ed"), (QPalette.ColorRole.Button, "#303b44"),
                            (QPalette.ColorRole.ButtonText, "#e2e9ed"), (QPalette.ColorRole.Highlight, "#24473f"),
                            (QPalette.ColorRole.HighlightedText, "#b6f6e7")):
            palette.setColor(role, QColor(color))
        QApplication.instance().setPalette(palette)
        # Register the installed CJK font explicitly, including offscreen Qt renders.
        # Some Windows Qt platform configurations expose an empty font database.
        if sys.platform == "win32" and "Microsoft YaHei" not in QFontDatabase.families():
            font_path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "msyh.ttc"
            if font_path.is_file():
                QFontDatabase.addApplicationFont(str(font_path))
        self.setWindowTitle("AutoMakeLabel · 石头标注工作台")
        self.resize(1480, 900)
        self.setMinimumSize(1120, 720)
        self.preferences = QSettings("AutoMakeLabel", "Workbench")
        try:
            self.model_settings = ModelSettings(**json.loads(self.preferences.value("models", "{}")))
        except (ValueError, TypeError):
            self.model_settings = ModelSettings()
        if not self.model_settings.yolo_path:
            self.model_settings.yolo_path = str(WORKSPACE / "models" / "stone.pt")
        if not self.model_settings.sam_path:
            self.model_settings.sam_path = str(WORKSPACE / "models" / "sam_vit_b_01ec64.pth")
        self.engine = Engine()
        self.project = None
        self.current = None
        self.image = None
        self.document = None
        self.history = History([])
        self.dirty = False
        self.worker = None
        self._file_rows = {}
        self.preview_target = None
        self.loaded_key = None
        self.annotation_actions = []
        self._build_ui()
        self.autosave = QTimer(self)
        self.autosave.setSingleShot(True)
        self.autosave.setInterval(1500)
        self.autosave.timeout.connect(lambda: self.save_current(quiet=True))
        self._enable_project(False)

    def _button(self, text, callback, primary=False):
        button = QPushButton(text)
        button.clicked.connect(callback)
        if primary:
            button.setObjectName("primary")
        return button

    def _action(self, text, callback, *shortcuts):
        action = QAction(text, self)
        action.triggered.connect(callback)
        action.setShortcuts([QKeySequence(key) for key in shortcuts])
        action.setAutoRepeat(False)
        self.addAction(action)
        self.annotation_actions.append(action)
        return action

    def _build_ui(self):
        central = QWidget()
        main = QVBoxLayout(central)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(22, 16, 22, 16)
        brand = QVBoxLayout()
        title = QLabel("AutoMakeLabel")
        title.setObjectName("title")
        self.project_title = QLabel("石头标注工作台  /  导入图片开始")
        self.project_title.setObjectName("muted")
        brand.addWidget(title)
        brand.addWidget(self.project_title)
        header_layout.addLayout(brand, 1)
        self.new_button = self._button("导入图片文件夹", self.new_project, True)
        self.open_button = self._button("打开项目", self.open_project_dialog)
        self.model_button = self._button("模型设置", self.configure_models)
        self.backup_button = self._button("保存到本机", self.backup_dialog)
        self.export_button = self._button("导出数据集", self.export_dialog)
        shortcuts_button = self._button("快捷键", self.show_shortcuts)
        for button in (self.new_button, self.open_button, self.model_button, self.backup_button,
                       self.export_button, shortcuts_button):
            header_layout.addWidget(button)
        main.addWidget(header)
        self.toolbar = QToolBar()
        self.toolbar.setMovable(False)
        group = QActionGroup(self)
        self.tool_actions = {}
        tools = [("select", "选择 / 顶点", ("V",)), ("polygon", "多边形", ("D",)),
                 ("freehand", "自由描边", ("F",)), ("box", "SAM 框选", ("B",)),
                 ("points", "SAM 点选", ("T", "P")), ("delete-box", "框选删除", ("Shift+B",))]
        for tool, label, keys in tools:
            action = self._action(label, lambda checked=False, t=tool: self.set_tool(t), *keys)
            action.setIconText(f"{label}  {keys[0]}")
            action.setCheckable(True)
            group.addAction(action)
            self.tool_actions[tool] = action
        self.tool_actions["select"].setChecked(True)
        self.continuous_action = self._action("连续标注", self.toggle_continuous, "K")
        self.continuous_action.setCheckable(True)
        self.continuous_action.setIconText("连续标注  K")
        self.undo_action = self._action("撤销", lambda: self.restore(-1), "Z", "Ctrl+Z")
        self.redo_action = self._action("重做", lambda: self.restore(1), "Shift+Z", "Ctrl+Shift+Z")
        self.delete_action = self._action("删除对象", self.delete_selected, "X", "Delete")
        self.fit_action = self._action("适应画布", lambda: self.canvas.fit_image(), "W", "Ctrl+0")
        self.save_action = self._action("保存", self.save_current, "Ctrl+S")
        self.review_action = self._action("审核并下一张", self.review_next, "Shift+E", "Ctrl+Return", "Ctrl+Enter")
        self.next_action = self._action("下一张", lambda: self.move_image(1), "E", "Alt+Right")
        self.previous_action = self._action("上一张", lambda: self.move_image(-1), "Q", "Alt+Left")
        self.clear_action = self._action("清除提示 / 预览", self.dismiss_hints, "C", "Escape")
        self._action("简化顶点", self.simplify_selected, "S")
        self._action("根据提示生成预览", lambda: self.sam_prompt(False), "G")
        self._action("重新分割选中对象", lambda: self.sam_prompt(True), "R")
        self._action("采用预览结果", self.accept_preview, "A")
        self._action("导入当前图片的 YOLO 标签", self.import_current, "Shift+F")
        for name in ("select", "polygon", "freehand", "box", "points"):
            self.toolbar.addAction(self.tool_actions[name])
        self.toolbar.addActions([self.continuous_action, self.tool_actions["delete-box"]])
        self.toolbar.addSeparator()
        for action in (self.undo_action, self.redo_action, self.fit_action):
            self.toolbar.addAction(action)
        main.addWidget(self.toolbar)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(16, 18, 12, 12)
        image_header = QHBoxLayout()
        image_header.addWidget(self._section("图片"), 1)
        self.refresh_button = self._button("刷新进度", self.refresh_files)
        image_header.addWidget(self.refresh_button)
        left_layout.addLayout(image_header)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索文件名…")
        self.search.textChanged.connect(self.filter_files)
        left_layout.addWidget(self.search)
        self.filter = QComboBox()
        self.filter.addItems(["全部图片", "未处理", "待审核", "已审核"])
        self.filter.currentIndexChanged.connect(self.filter_files)
        left_layout.addWidget(self.filter)
        self.files = QListWidget()
        self.files.setWordWrap(True)
        self.files.currentRowChanged.connect(self.file_changed)
        left_layout.addWidget(self.files, 1)
        self.file_stats = QLabel("尚未导入图片")
        self.file_stats.setObjectName("muted")
        left_layout.addWidget(self.file_stats)
        splitter.addWidget(left)
        canvas_host = QWidget()
        canvas_layout = QVBoxLayout(canvas_host)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)
        image_bar = QHBoxLayout()
        image_bar.setContentsMargins(14, 7, 14, 7)
        self.image_name = QLabel("尚未打开图片")
        self.image_name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.image_state = QLabel("")
        self.image_state.setObjectName("muted")
        self.previous_button = self._button("←  Q", self.previous_action.trigger)
        self.previous_button.setToolTip("上一张")
        self.previous_button.setAccessibleName("上一张")
        self.next_button = self._button("E  →", self.next_action.trigger)
        self.next_button.setToolTip("下一张")
        self.next_button.setAccessibleName("下一张")
        image_bar.addWidget(self.image_name, 1)
        image_bar.addWidget(self.image_state)
        image_bar.addWidget(self.previous_button)
        image_bar.addWidget(self.next_button)
        canvas_layout.addLayout(image_bar)
        self.canvas = Canvas()
        self.canvas.edited.connect(self.edited)
        self.canvas.shape_created.connect(self.add_shape)
        self.canvas.selection_changed.connect(self.canvas_selected)
        self.canvas.message.connect(lambda text: self.statusBar().showMessage(text, 7000))
        self.canvas.prompts_changed.connect(self.update_prompts)
        self.canvas.box_completed.connect(self.continuous_box)
        self.canvas.delete_box_completed.connect(self.delete_in_box)
        self.canvas.space_pressed.connect(self.stop_continuous)
        canvas_layout.addWidget(self.canvas, 1)
        self.canvas_hint = QLabel("导入图片文件夹，或打开已有标注项目")
        self.canvas_hint.setObjectName("muted")
        self.canvas_hint.setWordWrap(True)
        canvas_footer = QHBoxLayout()
        canvas_footer.setContentsMargins(14, 7, 14, 7)
        canvas_footer.addWidget(self.canvas_hint, 1)
        self.zoom_label = QLabel("")
        self.zoom_label.setObjectName("muted")
        canvas_footer.addWidget(self.zoom_label)
        self.canvas.zoom_changed.connect(lambda scale: self.zoom_label.setText(f"{scale:.0%}"))
        canvas_layout.addLayout(canvas_footer)
        splitter.addWidget(canvas_host)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(16, 18, 16, 12)
        self.inspector = QWidget()
        inspector_layout = QVBoxLayout(self.inspector)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.addWidget(self._section("自动标注"))
        inspector_layout.addWidget(self._button("标注当前图片", self.auto_current, True))
        inspector_layout.addWidget(self._button("批量标注未处理图片", self.auto_batch))
        self.warning = QLabel("")
        self.warning.setWordWrap(True)
        self.warning.setObjectName("warning")
        inspector_layout.addWidget(self.warning)
        inspector_layout.addWidget(self._section("对象与人工校正"))
        self.objects = QListWidget()
        self.objects.setMinimumHeight(140)
        self.objects.currentRowChanged.connect(self.object_selected)
        inspector_layout.addWidget(self.objects, 1)
        self.class_combo = QComboBox()
        self.class_combo.currentIndexChanged.connect(self.change_class)
        inspector_layout.addWidget(self.class_combo)
        object_actions = QHBoxLayout()
        object_actions.addWidget(self._button("删除  X", self.delete_selected))
        object_actions.addWidget(self._button("简化顶点  S", self.simplify_selected))
        inspector_layout.addLayout(object_actions)
        inspector_layout.addWidget(self._section("SAM 辅助分割"))
        self.prompt_summary = QLabel("框选石头，或左键添加前景点、右键添加背景点")
        self.prompt_summary.setWordWrap(True)
        self.prompt_summary.setObjectName("muted")
        inspector_layout.addWidget(self.prompt_summary)
        inspector_layout.addWidget(self._button("根据提示生成预览  G", lambda: self.sam_prompt(False)))
        inspector_layout.addWidget(self._button("重新分割选中对象  R", lambda: self.sam_prompt(True)))
        self.accept_preview_button = self._button("采用预览结果  A", self.accept_preview, True)
        self.reject_preview_button = self._button("清除提示与预览  C", self.dismiss_hints)
        inspector_layout.addWidget(self.accept_preview_button)
        inspector_layout.addWidget(self.reject_preview_button)
        self.accept_preview_button.setEnabled(False)
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("填充"))
        opacity = QSlider(Qt.Orientation.Horizontal)
        opacity.setRange(0, 130)
        opacity.setValue(45)
        opacity.valueChanged.connect(self.set_opacity)
        opacity_row.addWidget(opacity)
        inspector_layout.addLayout(opacity_row)
        inspector_layout.addWidget(self._button("导入当前图片的 YOLO 标签  Shift+F", self.import_current))
        self.review_controls = QWidget()
        review_layout = QVBoxLayout(self.review_controls)
        review_layout.setContentsMargins(0, 7, 0, 0)
        review_layout.addWidget(self._button("保存标注  Ctrl+S", self.save_current))
        review_layout.addWidget(self._button("重新载入当前标注", self.reload_current))
        review_layout.addWidget(self._button("审核并下一张  Shift+E", self.review_next, True))
        self.save_state = QLabel("修改后自动保存；人工审核后可导出训练集")
        self.save_state.setWordWrap(True)
        self.save_state.setObjectName("muted")
        review_layout.addWidget(self.save_state)
        inspector_scroll = QScrollArea()
        inspector_scroll.setWidgetResizable(True)
        inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inspector_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        inspector_scroll.setWidget(self.inspector)
        right_layout.addWidget(inspector_scroll, 1)
        right_layout.addWidget(self.review_controls)
        self.cancel_button = self._button("取消当前任务", self.cancel_worker)
        self.cancel_button.hide()
        right_layout.addWidget(self.cancel_button)
        splitter.addWidget(right)
        splitter.setSizes([265, 900, 300])
        splitter.setStretchFactor(1, 1)
        left.setMinimumWidth(220)
        right.setMinimumWidth(270)
        main.addWidget(splitter, 1)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        main.addWidget(self.progress)
        self.setCentralWidget(central)
        self.statusBar().showMessage("就绪 · 原始图片只读，标注独立保存")

    @staticmethod
    def _section(text):
        label = QLabel(text)
        label.setObjectName("section")
        label.setContentsMargins(0, 7, 0, 5)
        return label

    def error(self, text, details=""):
        box = QMessageBox(self)
        box.setWindowTitle("操作未完成")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(text)
        if details:
            box.setDetailedText(details)
        box.exec()

    def confirm(self, text):
        return QMessageBox.question(self, "确认操作", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def _enable_project(self, enabled):
        for widget in (self.inspector, self.review_controls, self.toolbar, self.export_button, self.backup_button,
                       self.refresh_button, self.filter, self.search, self.previous_button, self.next_button):
            widget.setEnabled(enabled)
        for action in self.annotation_actions:
            action.setEnabled(enabled)

    def show_shortcuts(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("标注快捷键")
        layout = QVBoxLayout(dialog)
        form = QFormLayout()
        for action in self.annotation_actions:
            keys = " / ".join(key.toString(QKeySequence.SequenceFormat.NativeText) for key in action.shortcuts())
            form.addRow(action.text(), QLabel(keys))
        form.addRow("完成多边形", QLabel("Enter / Shift+D"))
        form.addRow("回退一个顶点", QLabel("Backspace / Shift+X"))
        form.addRow("平移画布", QLabel("中键拖动 / Space + 左键拖动"))
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def new_project(self):
        if not self.flush_pending():
            return
        dialog = NewProjectDialog(self, WORKSPACE)
        if dialog.exec():
            if not dialog.source.text().strip() or not dialog.directory.text().strip():
                self.error("请选择原图文件夹和项目保存位置")
                return
            source, directory = Path(dialog.source.text().strip()), Path(dialog.directory.text().strip())
            existing = dialog.native_project.text().strip()
            if existing:
                def execute(worker):
                    project = import_project_annotations(source, directory, Path(existing),
                                                         progress=worker.progress.emit, cancelled=worker.cancel.is_set)
                    return {"kind": "project", "project": project}
                self._start_worker(execute)
                return
            try:
                names = [v.strip() for v in dialog.classes.text().replace("，", ",").split(",")]
                project = Project.create(source, directory, names)
                self.load_project(project)
            except Exception as error:
                self.error(str(error))

    def open_project_dialog(self):
        if not self.flush_pending():
            return
        filename = QFileDialog.getOpenFileName(self, "打开标注项目", str(WORKSPACE / "projects"), "标注项目 (project.json)")[0]
        if filename:
            try:
                self.load_project(Project(Path(filename).parent))
            except Exception as error:
                self.error(str(error))

    def load_project(self, project):
        self.autosave.stop()
        self.project = project
        self.current = None
        self.document = None
        self._file_rows = {}
        with QSignalBlocker(self.files):
            self.files.clear()
            for relative in project.images:
                item = QListWidgetItem()
                item.setData(Qt.ItemDataRole.UserRole, relative)
                item.setToolTip(relative)
                self.files.addItem(item)
                self._file_rows[relative] = item
                self.update_file(relative)
        with QSignalBlocker(self.class_combo):
            self.class_combo.clear()
            self.class_combo.addItems([f"{i} · {name}" for i, name in enumerate(project.classes)])
        self.project_title.setText(f"{project.directory.name}  /  {len(project.images)} 张图片")
        self.project_title.setToolTip(str(project.source))
        self.preferences.setValue("recent_project", str(project.directory))
        self._enable_project(True)
        self.files.setCurrentRow(0)
        self.filter_files()

    def update_file(self, relative):
        item = self._file_rows[relative]
        try:
            value = self.project.load(relative)
            state = 2 if value.get("reviewed") else 1 if value.get("processed") else 0
            item.setText(f"{['○', '●', '✓'][state]}  {relative}")
            item.setData(Qt.ItemDataRole.UserRole + 1, state)
            item.setForeground(QColor(["#adbcc6", "#efbd67", "#7edac5"][state]))
            item.setToolTip(relative)
        except Exception as error:
            item.setText(f"!  {relative}")
            item.setData(Qt.ItemDataRole.UserRole + 1, -1)
            item.setToolTip(str(error))

    def refresh_files(self):
        if not self.project or self.worker:
            return
        for relative in self.project.images:
            self.update_file(relative)
        self.filter_files()
        self.statusBar().showMessage("已刷新项目审核进度", 5000)

    def filter_files(self):
        if not self.project:
            return
        term = self.search.text().lower()
        filter_index = self.filter.currentIndex()
        reviewed = processed = visible = 0
        for item in self._file_rows.values():
            state = item.data(Qt.ItemDataRole.UserRole + 1)
            reviewed += state == 2
            processed += state in (1, 2)
            match = term in item.data(Qt.ItemDataRole.UserRole).lower() and (filter_index == 0 or state == filter_index - 1)
            item.setHidden(not match)
            visible += match
        self.file_stats.setText(f"{visible} 张显示 · 已处理 {processed}/{len(self.project.images)} · 已审核 {reviewed}")

    def reload_current(self):
        if not self.current or self.worker:
            return
        if (self.dirty or self.canvas.drawing or self.canvas.preview) and not self.confirm(
            "重新载入会放弃本窗口未保存的修改或预览。继续吗？"
        ):
            return
        self.file_changed(self.files.currentRow(), reload=True)

    def file_changed(self, row, *, reload=False):
        if row < 0 or not self.project:
            return
        relative = self.files.item(row).data(Qt.ItemDataRole.UserRole)
        if relative == self.current and not reload:
            return
        if not reload and not self.flush_pending():
            self._restore_file_selection()
            return
        try:
            image = read_image(self.project.image_path(relative))
            document = self.project.load(relative)
            height, width = image.shape[:2]
            for annotation in document["annotations"]:
                annotation.validate(width, height, len(self.project.classes))
        except Exception as error:
            self.error(str(error))
            self._restore_file_selection()
            return
        self.current, self.image, self.document = relative, image, document
        self.image_name.setText(Path(relative).name)
        self.image_name.setToolTip(relative)
        self.autosave.stop()
        self.clear_preview()
        image_path = self.project.image_path(relative)
        image_stat = image_path.stat()
        self.loaded_key = (str(image_path), image_stat.st_mtime_ns, image_stat.st_size)
        self.history = History(document["annotations"], document["reviewed"])
        self.dirty = False
        self.canvas.set_image(image, document["annotations"], len(self.project.classes))
        self.warning.setText(document.get("warning", ""))
        self.update_objects()
        self.update_save_state()
        self.set_tool("select")
        self.statusBar().showMessage(f"{relative} · {width} × {height} 像素")

    def _restore_file_selection(self):
        with QSignalBlocker(self.files):
            self.files.setCurrentItem(self._file_rows.get(self.current))

    def flush_pending(self):
        if self.canvas.drawing:
            if not self.confirm("当前有未完成的描边，放弃这段描边并继续？"):
                return False
            self.canvas.drawing = []
        if self.canvas.preview:
            if not self.confirm("SAM 预览尚未采用，放弃预览并继续？"):
                return False
            self.clear_preview()
        return self.save_current() if self.dirty else True

    def set_tool(self, tool):
        previous = self.canvas.tool
        if previous != tool and self.canvas.drawing and not self.confirm("放弃正在绘制的轮廓？"):
            self.tool_actions[previous].setChecked(True)
            return False
        self.stop_continuous()
        if previous != tool and (self.canvas.preview or tool == "delete-box"):
            self.clear_preview()
        self.tool_actions[tool].setChecked(True)
        if previous != tool:
            self.canvas.set_tool(tool)
        hints = {
            "select": "中键或 Space + 左键平移 · 重复点击切换重叠对象 · 双击边线加点 · 右键顶点删点",
            "polygon": "单击添加顶点 · 双击或 Enter 完成 · Backspace 撤回一点 · Esc 放弃",
            "freehand": "按住左键沿石头边缘描绘，松开后自动闭合轮廓",
            "box": "拖动框住一块石头，然后生成 SAM 预览；可切换点选继续补充提示",
            "points": "左键添加前景点 · 右键添加背景点 · Alt + 左键点击提示点可单独删除",
            "delete-box": "拖框删除完全落在框内的轮廓 · 按 Z 可整批撤销",
        }
        self.canvas_hint.setText(hints[tool])
        return True

    def toggle_continuous(self, checked):
        if not checked:
            self.dismiss_hints()
            self.canvas_hint.setText("拖动框住石头，然后生成 SAM 预览；可切换点选继续补充提示")
            self.statusBar().showMessage("已退出连续标注", 5000)
            return
        self.continuous_action.setChecked(False)
        if not self.current or self.worker or not self._check_model_paths(False):
            return
        if self.canvas.preview and not self.confirm("放弃当前预览并进入连续标注？"):
            return
        if not self.set_tool("box"):
            return
        self.clear_preview()
        self.continuous_action.setChecked(True)
        self.canvas_hint.setText("连续标注 · 拖框松手即添加 SAM 轮廓 · 按 K 或 Esc 退出")

    def stop_continuous(self):
        if self.continuous_action.isChecked():
            self.continuous_action.setChecked(False)
            self.clear_preview()
            self.canvas_hint.setText("拖动框住石头，然后生成 SAM 预览；可切换点选继续补充提示")

    def continuous_box(self):
        if self.continuous_action.isChecked():
            self.sam_prompt(False, continuous=True)

    def update_objects(self):
        selected = self.canvas._selected_id
        with QSignalBlocker(self.objects):
            self.objects.clear()
            if self.document is None:
                return
            for index, annotation in enumerate(self.document["annotations"], 1):
                name = self.project.classes[annotation.class_id]
                source = {"manual": "手工", "sam-auto": "自动", "sam-prompt": "SAM", "imported": "导入"}.get(annotation.source, annotation.source)
                item = QListWidgetItem(f"{index:02d}  {name}   ·   {source}   ·   {len(annotation.points)} 点")
                item.setData(Qt.ItemDataRole.UserRole, annotation.id)
                if annotation.warning:
                    item.setToolTip(annotation.warning)
                    item.setForeground(QColor("#efbd67"))
                self.objects.addItem(item)
                if annotation.id == selected:
                    self.objects.setCurrentItem(item)

    def object_selected(self, row):
        if row >= 0:
            self.canvas.select(self.objects.item(row).data(Qt.ItemDataRole.UserRole))

    def canvas_selected(self, identifier):
        with QSignalBlocker(self.objects):
            self.objects.setCurrentRow(-1)
            for row in range(self.objects.count()):
                if self.objects.item(row).data(Qt.ItemDataRole.UserRole) == identifier:
                    self.objects.setCurrentRow(row)
                    break
        annotation = self.canvas.selected()
        if annotation:
            with QSignalBlocker(self.class_combo):
                self.class_combo.setCurrentIndex(annotation.class_id)
            if annotation.warning:
                self.statusBar().showMessage(annotation.warning, 8000)

    def edited(self):
        if self.document is None:
            return
        self.document["reviewed"] = False
        self.document["processed"] = True
        self.history.push(self.document["annotations"], False)
        self.dirty = True
        self.update_objects()
        self.update_save_state()
        self.autosave.start()

    def add_shape(self, annotation):
        if self.document is None:
            return
        annotation.class_id = self.class_combo.currentIndex()
        self.document["annotations"].append(annotation)
        self.canvas.rebuild(annotation.id)
        self.edited()

    def change_class(self, index):
        annotation = self.canvas.selected()
        if annotation and index >= 0 and annotation.class_id != index:
            annotation.class_id, annotation.source = index, "manual"
            self.edited()

    def delete_selected(self):
        annotation = self.canvas.selected()
        if annotation:
            self.document["annotations"].remove(annotation)
            self.canvas.rebuild("")
            self.edited()

    def delete_in_box(self, box):
        if self.document is None or self.worker:
            return
        left, top, right, bottom = box
        annotations = self.document["annotations"]
        kept = [ann for ann in annotations if not all(left <= x <= right and top <= y <= bottom for x, y in ann.points)]
        removed = len(annotations) - len(kept)
        if not removed:
            self.statusBar().showMessage("框内没有完整包含的轮廓", 5000)
            return
        selected = self.canvas.selected()
        annotations[:] = kept
        self.canvas.rebuild(selected.id if selected is not None and selected in kept else "")
        self.edited()
        self.statusBar().showMessage(f"已批量删除 {removed} 个轮廓，按 Z 可撤销", 5000)

    def simplify_selected(self):
        annotation = self.canvas.selected()
        if not annotation:
            return
        points = cv2.approxPolyDP(np.asarray(annotation.points, dtype=np.float32).reshape(-1, 1, 2), 1.0, True).reshape(-1, 2).tolist()
        candidate = annotation.clone()
        candidate.points = points
        try:
            candidate.validate(self.canvas.image_width, self.canvas.image_height, len(self.project.classes))
        except ValueError as error:
            self.error(str(error))
            return
        annotation.points, annotation.source = points, "manual"
        self.canvas.rebuild(annotation.id)
        self.edited()

    def restore(self, direction):
        if self.document is None:
            return
        annotations, reviewed = self.history.restore(direction)
        self.document["annotations"], self.document["reviewed"] = annotations, reviewed
        self.canvas.annotations = annotations
        self.canvas.rebuild("")
        self.dirty = True
        self.update_objects()
        self.update_save_state()
        self.autosave.start()

    def update_save_state(self):
        if self.document is not None:
            state = "已审核" if self.document["reviewed"] else "待审核" if self.document["processed"] else "未处理"
            self.image_state.setText(state)
            self.save_state.setText(f"{state} · {len(self.document['annotations'])} 个对象 · {'待保存' if self.dirty else '已保存' if self.document['processed'] else '尚无标注'}")

    def save_current(self, checked=False, quiet=False):
        if self.document is None:
            return True
        try:
            path = self.project.image_path(self.current)
            stat = path.stat()
            if self.loaded_key != (str(path), stat.st_mtime_ns, stat.st_size):
                raise ValueError("原图片在编辑期间已改变，请重新打开项目；本次标注不能套用到变化后的图片")
            if not self.dirty:
                return True
            self.autosave.stop()
            height, width = self.image.shape[:2]
            self.document["revision"] = self.project.save(self.current, self.document["annotations"], width, height,
                reviewed=self.document["reviewed"], processed=self.document["processed"], warning=self.document.get("warning", ""),
                expected_stamp=self.loaded_key[1:], expected_revision=self.document["revision"])
        except Exception as error:
            if quiet:
                self.statusBar().showMessage(f"自动保存失败：{error}；请修正后保存")
            else:
                self.error(str(error))
            return False
        self.dirty = False
        self.update_file(self.current)
        self.filter_files()
        self.update_save_state()
        return True

    def review_next(self):
        if self.document is None or not self.flush_pending():
            return
        if not self.document["annotations"] and not self.confirm("这张图片没有标注。确认作为已审核的空图保存？"):
            return
        self.document["reviewed"] = True
        self.document["processed"] = True
        self.history.push(self.document["annotations"], True)
        self.dirty = True
        if self.save_current():
            self.move_image(1)

    def move_image(self, direction):
        row = self.files.currentRow() + direction
        while 0 <= row < self.files.count():
            if not self.files.item(row).isHidden():
                self.files.setCurrentRow(row)
                return
            row += direction
        self.statusBar().showMessage("已到当前列表边界", 3000)

    def import_current(self):
        if not self.current:
            return
        filename = QFileDialog.getOpenFileName(self, "导入当前图片的分割标签", "", "YOLO 标签 (*.txt)")[0]
        if not filename:
            return
        if self.document["annotations"] and not self.confirm("用导入标签替换当前标注？可以通过撤销恢复。"):
            return
        try:
            height, width = self.image.shape[:2]
            annotations = self.project.import_labels(self.current, Path(filename), width, height)
            self.document["annotations"] = annotations
            self.canvas.annotations = annotations
            self.canvas.rebuild("")
            self.edited()
        except Exception as error:
            self.error(str(error))

    def configure_models(self):
        dialog = ModelDialog(self, self.model_settings)
        if dialog.exec():
            try:
                self.model_settings = dialog.settings()
                self.preferences.setValue("models", json.dumps(asdict(self.model_settings), ensure_ascii=False))
            except ValueError as error:
                self.error(str(error))

    def set_opacity(self, value):
        self.canvas.mask_opacity = value
        self.canvas.rebuild()

    def clear_preview(self):
        self.canvas.clear_prompts()
        self.preview_target = None
        self.accept_preview_button.setEnabled(False)

    def dismiss_hints(self):
        if self.continuous_action.isChecked():
            self.stop_continuous()
        else:
            self.clear_preview()

    def update_prompts(self):
        points = len(self.canvas.prompt_points)
        boxes = int(self.canvas.pending_box is not None)
        has_preview = bool(self.canvas.preview)
        if not has_preview:
            self.preview_target = None
        if points or boxes or has_preview:
            hint = "黄色虚线为待采用预览" if has_preview else "Alt + 左键点击可删除单个提示点"
            summary = f"{boxes} 个提示框 · {points} 个提示点 · {hint}"
        else:
            summary = "框选石头，或左键添加前景点、右键添加背景点"
        self.prompt_summary.setText(summary)
        self.accept_preview_button.setEnabled(has_preview)

    def _image_key(self):
        return self.loaded_key

    def _start_worker(self, function):
        if self.worker:
            return
        self.autosave.stop()
        self.worker = Worker(function, self)
        self.worker.progress.connect(self.show_progress)
        self.worker.image_ready.connect(self.auto_image_ready)
        self.worker.result.connect(self.worker_result)
        self.worker.error.connect(self.error)
        self.worker.finished.connect(self.worker_finished)
        self._set_busy(True)
        self.worker.start()

    def _set_busy(self, busy):
        for widget in (self.new_button, self.open_button, self.model_button):
            widget.setEnabled(not busy)
        for widget in (self.files, self.canvas):
            widget.setEnabled(not busy)
        self._enable_project(bool(self.project) and not busy)
        self.cancel_button.setVisible(busy)
        self.cancel_button.setEnabled(True)
        self.progress.setVisible(busy)
        self.progress.setRange(0, 0)

    def show_progress(self, value):
        stage = STAGES.get(value.get("stage"), value.get("stage", "处理中"))
        completed, total = value.get("completed", 0), value.get("total", 0)
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(completed)
        prefix = f"第 {value['image_index']}/{value['image_total']} 张 · " if "image_index" in value else ""
        self.statusBar().showMessage(f"{prefix}{stage} · {completed}/{total}")

    def cancel_worker(self):
        if self.worker:
            self.worker.cancel.set()
            self.stop_continuous()
            self.cancel_button.setEnabled(False)
            self.statusBar().showMessage("正在取消，等待当前步骤结束")

    def worker_finished(self):
        worker = self.worker
        self.worker = None
        self._set_busy(False)
        self.accept_preview_button.setEnabled(bool(self.canvas.preview))
        worker.deleteLater()

    def worker_result(self, value):
        kind = value.get("kind")
        if kind == "cancelled":
            self.statusBar().showMessage("任务已取消")
        elif kind == "batch":
            skipped = f" · 跳过 {value['skipped']} 张已被更新的图片" if value.get("skipped") else ""
            self.statusBar().showMessage(f"自动标注完成 · {value['count']} 张图片{skipped}；请逐张审核")
        elif kind == "prompt":
            self.canvas.preview = value["annotations"]
            self.preview_target = value["target"]
            self.canvas.viewport().update()
            self.update_prompts()
            if value.get("continuous"):
                added = len(self.canvas.preview)
                if added and self.continuous_action.isChecked():
                    self.accept_preview()
                    self.statusBar().showMessage(f"已添加 {added} 个轮廓，可继续框选")
                else:
                    self.clear_preview()
                    self.statusBar().showMessage("该框未生成有效轮廓，请重新框选")
            elif self.canvas.preview:
                self.statusBar().showMessage("SAM 预览已生成：检查黄色轮廓，再点击“采用预览结果”")
            else:
                self.statusBar().showMessage("没有检测到有效轮廓")
        elif kind == "export":
            counts = value["counts"]
            augmented = f"（含 {counts['augmented']} 张增强图）" if counts.get("augmented") else ""
            QMessageBox.information(
                self, "导出完成",
                f"训练集 {counts['train']} 张{augmented}，验证集 {counts['val']} 张，{counts['objects']} 个对象。"
                f"\n\n{value['directory']}",
            )
        elif kind == "backup":
            QMessageBox.information(self, "备份完成", f"已备份 {value['count']} 张图片的标注。\n\n{value['path']}")
        elif kind == "project":
            self.load_project(value["project"])

    def _check_model_paths(self, need_yolo):
        if not Path(self.model_settings.sam_path).is_file() or (need_yolo and not Path(self.model_settings.yolo_path).is_file()):
            self.configure_models()
        if not Path(self.model_settings.sam_path).is_file():
            self.error("SAM 权重尚未配置。可以先手工标注；下载或选择 SAM 权重后即可使用自动分割。")
            return False
        if need_yolo and not Path(self.model_settings.yolo_path).is_file():
            self.error("请选择有效的 YOLO 分割权重文件。")
            return False
        return True

    def auto_current(self):
        if not self.current or not self.flush_pending() or not self._check_model_paths(True):
            return
        if self.document["annotations"] and not self.confirm("重新自动标注会替换当前图片标注。原结果可通过撤销恢复，是否继续？"):
            return
        self._auto_images({self.current: self.document["revision"]})

    def auto_batch(self):
        if not self.project or not self.flush_pending() or not self._check_model_paths(True):
            return
        try:
            pending = {}
            for relative in self.project.images:
                document = self.project.load(relative)
                if not document["processed"]:
                    pending[relative] = document["revision"]
        except Exception as error:
            self.error(str(error))
            return
        if not pending:
            self.statusBar().showMessage("全部图片已有处理记录；需要重标时请使用“标注当前图片”")
            return
        self._auto_images(pending, skip_conflicts=True)

    def _auto_images(self, revisions, *, skip_conflicts=False):
        project = self.project
        settings = copy.deepcopy(self.model_settings)
        engine = self.engine
        def execute(worker):
            skipped = 0
            for index, (relative, revision) in enumerate(revisions.items(), 1):
                if worker.cancel.is_set():
                    raise InterruptedError()
                image_path = project.image_path(relative)
                stat = image_path.stat()
                key = (str(image_path), stat.st_mtime_ns, stat.st_size)
                image = read_image(image_path)
                def report(value):
                    worker.progress.emit(dict(value, image_index=index, image_total=len(revisions)))
                annotations, warning = engine.automatic(image, key, settings, len(project.classes), report, worker.cancel)
                if worker.cancel.is_set():
                    raise InterruptedError()
                height, width = image.shape[:2]
                # Persistence precedes publication; interruption never loses a completed image.
                try:
                    saved_revision = project.save(
                        relative, annotations, width, height, reviewed=False, processed=True,
                        warning=warning, expected_stamp=key[1:], expected_revision=revision,
                    )
                except AnnotationConflict:
                    if not skip_conflicts:
                        raise
                    skipped += 1
                    continue
                worker.image_ready.emit({"relative": relative, "annotations": annotations,
                                         "warning": warning, "revision": saved_revision})
            return {"kind": "batch", "count": len(revisions) - skipped, "skipped": skipped}
        self._start_worker(execute)

    def auto_image_ready(self, value):
        relative = value["relative"]
        if relative == self.current:
            self.document["annotations"] = value["annotations"]
            self.document["reviewed"] = False
            self.document["processed"] = True
            self.document["warning"] = value["warning"]
            self.document["revision"] = value["revision"]
            self.history.push(value["annotations"], False)
            self.canvas.annotations = value["annotations"]
            self.canvas.rebuild("")
            self.dirty = False
            self.warning.setText(value["warning"])
            self.update_objects()
            self.update_save_state()
        self.update_file(relative)
        self.filter_files()

    def sam_prompt(self, replace, *, continuous=False):
        if self.worker or not self.current or not self.save_current() or not self._check_model_paths(False):
            return
        selected = self.canvas.selected()
        if replace and not selected:
            self.statusBar().showMessage("请先选择需要重新分割的对象", 5000)
            return
        points, labels = copy.deepcopy(self.canvas.prompt_points), self.canvas.prompt_labels[:]
        box = copy.deepcopy(self.canvas.pending_box)
        if replace and box is None:
            array = np.asarray(selected.points)
            minimum, maximum = array.min(axis=0), array.max(axis=0)
            box = [float(minimum[0]), float(minimum[1]), float(maximum[0]), float(maximum[1])]
        if not points and box is None:
            self.statusBar().showMessage("请先使用 SAM 框选或点选工具添加提示", 5000)
            return
        settings = copy.deepcopy(self.model_settings)
        image, key = self.image, self._image_key()
        target = selected.id if replace else None
        class_id = selected.class_id if replace else self.class_combo.currentIndex()
        def execute(worker):
            annotations = self.engine.prompt(image, key, settings, class_id, points, labels, box, worker.progress.emit, worker.cancel)
            return {"kind": "prompt", "annotations": annotations, "target": target, "continuous": continuous}
        self._start_worker(execute)

    def accept_preview(self):
        if not self.canvas.preview or self.document is None:
            return
        annotations = self.document["annotations"]
        if self.preview_target:
            annotations[:] = [a for a in annotations if a.id != self.preview_target]
        added = self.canvas.preview[:]
        annotations.extend(added)
        self.clear_preview()
        self.canvas.rebuild(added[0].id)
        self.edited()

    def export_dialog(self):
        if not self.project or not self.flush_pending():
            return
        dialog = ExportDialog(self, WORKSPACE)
        if dialog.exec():
            if not dialog.directory.text().strip():
                self.error("请选择新的数据集目录")
                return
            directory = Path(dialog.directory.text().strip())
            ratio, reviewed_only, grouped = dialog.ratio.value()/100, not dialog.unreviewed.isChecked(), dialog.grouped.isChecked()
            augmentation_count = int(dialog.augmentation_count.text()) if dialog.augment.isChecked() else 0
            augmentation_mode = dialog.augmentation_mode.currentData()
            project = self.project
            def execute(worker):
                counts = project.export_dataset(directory, val_fraction=ratio, reviewed_only=reviewed_only,
                    group_by_capture=grouped, augmentation_count=augmentation_count, augmentation_mode=augmentation_mode,
                    progress=worker.progress.emit, cancelled=worker.cancel.is_set)
                return {"kind": "export", "counts": counts, "directory": str(directory)}
            self._start_worker(execute)

    def backup_dialog(self):
        if not self.project or not self.flush_pending():
            return
        project = self.project
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = Path(backup_name(project))
        suggested = project.directory.parent / f"{filename.stem}-{stamp}.zip"
        dialog = BackupDialog(self, suggested)
        if not dialog.exec():
            return
        path = dialog.destination.text().strip()
        if not path:
            self.error("请选择 ZIP 备份保存位置")
            return
        destination = Path(path)
        if destination.suffix.lower() != ".zip":
            destination = destination.with_suffix(".zip")
        include_images = dialog.include_images.isChecked()
        def execute(worker):
            count = write_project_backup(project, destination, include_images=include_images,
                                         progress=worker.progress.emit, cancelled=worker.cancel.is_set)
            return {"kind": "backup", "count": count, "path": str(destination.resolve())}
        self._start_worker(execute)

    def closeEvent(self, event):
        if self.worker:
            self.cancel_worker()
            self.statusBar().showMessage("请等待当前模型调用结束、任务停止后再关闭窗口")
            event.ignore()
        elif not self.flush_pending():
            event.ignore()
        else:
            event.accept()


def main():
    parser = argparse.ArgumentParser(description="石头标注工作台")
    parser.add_argument("--project", type=Path, help="已有项目目录或 project.json")
    parser.add_argument("--images", type=Path, help="与 --project 一起使用，创建新标注项目")
    args = parser.parse_args()
    log_dir = WORKSPACE / "artifacts"
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(filename=log_dir / "app.log", level=logging.INFO, encoding="utf-8",
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    try:
        if args.images:
            if not args.project:
                raise ValueError("创建项目时请同时提供 --project 项目保存位置")
            project = Project(args.project) if (args.project / "project.json").exists() else Project.create(args.images, args.project, ["stone"])
            window.load_project(project)
        elif args.project:
            window.load_project(Project(args.project.parent if args.project.name == "project.json" else args.project))
        else:
            recent = window.preferences.value("recent_project", "")
            if recent and (Path(recent) / "project.json").exists():
                window.load_project(Project(Path(recent)))
    except Exception as error:
        window.error(str(error))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
