"""Render the real project UI for visual verification."""
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from makelabel.app import MainWindow, STYLE, WORKSPACE
from makelabel.project import Project

app = QApplication([])
app.setStyle("Fusion")
app.setStyleSheet(STYLE)
window = MainWindow()
window.show()
app.processEvents()
window.load_project(Project(WORKSPACE / "projects/conveyor-stones"))
app.processEvents()
# Keep the overview readable; individual vertices appear when an object is selected.
window.canvas.select("")
app.processEvents()
QTest.qWait(100)
window.grab().save(str(WORKSPACE / "artifacts/workbench-preview.png"))
print("Rendered", window.width(), window.height(), flush=True)
window.close()
