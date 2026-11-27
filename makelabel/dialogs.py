from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLocale
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .augmentation import AUGMENTATION_MODES, MAX_AUGMENTATIONS
from .inference import ModelSettings


def path_row(field, parent, *, directory=False, save=False, filter="所有文件 (*)"):
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(field, 1)
    button = QPushButton("选择…")
    def browse():
        if directory:
            value = QFileDialog.getExistingDirectory(parent, "选择文件夹", field.text())
        elif save:
            value = QFileDialog.getSaveFileName(parent, "选择保存位置", field.text(), filter)[0]
        else:
            value = QFileDialog.getOpenFileName(parent, "选择文件", field.text(), filter)[0]
        if value:
            field.setText(value)
    button.clicked.connect(browse)
    layout.addWidget(button)
    return widget


class NewProjectDialog(QDialog):
    def __init__(self, parent, workspace):
        super().__init__(parent)
        self.setWindowTitle("导入图片文件夹")
        self.resize(650, 270)
        layout = QVBoxLayout(self)
        intro = QLabel("创建标注项目。原始图片只读，标注和审核状态保存在独立项目目录。")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.source = QLineEdit()
        self.directory = QLineEdit(str(workspace / "projects" / datetime.now().strftime("project-%Y%m%d-%H%M%S")))
        self.classes = QLineEdit("stone")
        self.native_project = QLineEdit()
        form.addRow("图片文件夹", path_row(self.source, self, directory=True))
        form.addRow("项目保存位置", path_row(self.directory, self, directory=True))
        form.addRow("类别（逗号分隔）", self.classes)
        form.addRow("已有标注项目（可选）",
                    path_row(self.native_project, self, filter="标注项目 (project.json)"))
        layout.addLayout(form)
        note = QLabel("导入已有标注时，选择原图文件夹和原项目或解压备份中的 project.json，沿用原类别顺序。")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("创建项目")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class ModelDialog(QDialog):
    def __init__(self, parent, settings):
        super().__init__(parent)
        self.setWindowTitle("模型设置")
        self.resize(700, 540)
        self.fields = {}
        layout = QVBoxLayout(self)
        tabs = QTabWidget()
        basic, advanced = QWidget(), QWidget()
        basic_form, advanced_form = QFormLayout(basic), QFormLayout(advanced)
        for name, label in (("yolo_path", "YOLO 分割权重"), ("sam_path", "SAM 权重")):
            field = QLineEdit(getattr(settings, name))
            self.fields[name] = field
            basic_form.addRow(label, path_row(field, self, filter="模型权重 (*.pt *.pth);;所有文件 (*)"))
        architecture = QComboBox()
        architecture.addItems(["vit_b", "vit_l", "vit_h"])
        architecture.setCurrentText(settings.sam_type)
        self.fields["sam_type"] = architecture
        basic_form.addRow("SAM 架构", architecture)
        device = QComboBox()
        device.addItems(["auto", "cuda", "cpu"])
        device.setCurrentText(settings.device)
        self.fields["device"] = device
        basic_form.addRow("计算设备", device)
        specs = [
            ("confidence", "检测置信度", 0.01, 1.0, 0.05, basic_form),
            ("tile_size", "切块尺寸（像素）", 128, 8192, 128, basic_form),
            ("inference_size", "推理尺寸（32 的倍数）", 128, 4096, 32, advanced_form),
            ("overlap_ratio", "切块重叠比例", 0.0, 0.75, 0.05, advanced_form),
            ("mask_iou_threshold", "轮廓去重 IoU", 0.1, 1.0, 0.05, advanced_form),
            ("max_detections_per_tile", "单区域最大目标数", 20, 5000, 50, advanced_form),
            ("max_regions", "每张图最大识别区域数", 1, 4096, 16, advanced_form),
            ("max_review_rounds", "边界复查轮数", 0, 8, 1, advanced_form),
            ("sam_batch", "SAM 每批框数", 1, 32, 1, advanced_form),
            ("box_expand_ratio", "SAM 检测框扩展比例", 0.0, 0.5, 0.01, advanced_form),
        ]
        for name, label, minimum, maximum, step, form in specs:
            field = QDoubleSpinBox() if isinstance(getattr(settings, name), float) else QSpinBox()
            field.setRange(minimum, maximum)
            field.setSingleStep(step)
            field.setValue(getattr(settings, name))
            self.fields[name] = field
            form.addRow(label, field)
        factory = QLineEdit(settings.backend_factory)
        factory.setPlaceholderText("留空使用内置识别；完整优化模块可填 module:factory")
        self.fields["backend_factory"] = factory
        advanced_form.addRow("优化识别模块（可选）", factory)
        hint = QLabel("自动标注需要两个模型。SAM 架构须与权重匹配；修改设置后，下次推理会重新加载模型。")
        hint.setWordWrap(True)
        basic_form.addRow(hint)
        tabs.addTab(basic, "模型与检测")
        tabs.addTab(advanced, "大图与高级配置")
        layout.addWidget(tabs)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存设置")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def settings(self):
        values = {}
        for name, field in self.fields.items():
            if isinstance(field, QLineEdit):
                values[name] = field.text().strip()
            elif isinstance(field, QComboBox):
                values[name] = field.currentText()
            else:
                values[name] = field.value()
        result = ModelSettings(**values)
        result.validate()
        return result


class ExportDialog(QDialog):
    def __init__(self, parent, workspace):
        super().__init__(parent)
        self.setWindowTitle("导出 YOLO 分割数据集")
        self.resize(660, 390)
        layout = QVBoxLayout(self)
        self.directory = QLineEdit(str(workspace / "exports" / datetime.now().strftime("dataset-%Y%m%d-%H%M%S")))
        form = QFormLayout()
        form.addRow("新数据集目录", path_row(self.directory, self, directory=True))
        self.ratio = QSpinBox()
        self.ratio.setRange(1, 90)
        self.ratio.setValue(20)
        self.ratio.setSuffix(" %")
        form.addRow("验证集目标比例", self.ratio)
        layout.addLayout(form)
        self.grouped = QCheckBox("按采集日期与子目录分组划分，减少相邻帧混入训练集和验证集")
        self.grouped.setChecked(True)
        self.unreviewed = QCheckBox("同时导出已处理但尚未人工审核的图片")
        layout.addWidget(self.grouped)
        layout.addWidget(self.unreviewed)
        self.augment = QCheckBox("增强训练集图片")
        layout.addWidget(self.augment)
        self.augmentation_count = QLineEdit()
        self.augmentation_count.setPlaceholderText(f"输入 1 到 {MAX_AUGMENTATIONS} 的整数")
        validator = QIntValidator(1, MAX_AUGMENTATIONS, self.augmentation_count)
        locale = QLocale.c()
        locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        validator.setLocale(locale)
        self.augmentation_count.setValidator(validator)
        self.augmentation_mode = QComboBox()
        for key, label in AUGMENTATION_MODES.items():
            self.augmentation_mode.addItem(label, key)
        settings = QFormLayout()
        settings.addRow("每张训练图生成几份", self.augmentation_count)
        settings.addRow("增强效果", self.augmentation_mode)
        layout.addLayout(settings)
        for field in (self.augmentation_count, self.augmentation_mode):
            field.setEnabled(False)
            self.augment.toggled.connect(field.setEnabled)
        hint = QLabel("默认只导出已审核图片，含已审核的空图。增强副本沿用原图标签，验证集使用原图。请选择尚不存在的新目录。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        export_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        export_button.setText("导出数据集")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        def update_export_button():
            export_button.setEnabled(not self.augment.isChecked() or self.augmentation_count.hasAcceptableInput())
        self.augment.toggled.connect(update_export_button)
        self.augmentation_count.textChanged.connect(update_export_button)
        layout.addWidget(buttons)


class BackupDialog(QDialog):
    def __init__(self, parent, suggested_path):
        super().__init__(parent)
        self.setWindowTitle("保存到本机")
        self.resize(620, 180)
        layout = QVBoxLayout(self)
        hint = QLabel("生成包含当前项目已保存的 YOLO 标签、可编辑标注和来源清单的 ZIP。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.destination = QLineEdit(str(suggested_path))
        form = QFormLayout()
        form.addRow("保存位置", path_row(self.destination, self, save=True, filter="ZIP 文件 (*.zip)"))
        layout.addLayout(form)
        self.include_images = QCheckBox("同时包含原图")
        layout.addWidget(self.include_images)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("生成标注 ZIP")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
