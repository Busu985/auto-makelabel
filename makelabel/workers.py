import logging
import threading
import traceback

from PySide6.QtCore import QThread, Signal

logger = logging.getLogger(__name__)


class Worker(QThread):
    progress = Signal(object)
    image_ready = Signal(object)
    result = Signal(object)
    error = Signal(str, str)

    def __init__(self, function, parent=None):
        super().__init__(parent)
        self.function = function
        self.cancel = threading.Event()

    def run(self):
        try:
            value = self.function(self)
            if self.cancel.is_set():
                self.result.emit({"kind": "cancelled"})
            else:
                self.result.emit(value)
        except InterruptedError:
            self.result.emit({"kind": "cancelled"})
        except Exception as error:
            logger.exception("后台任务失败")
            self.error.emit(str(error), traceback.format_exc())
