from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "windows")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication, QInputDialog  # noqa: E402

from core.config import Settings  # noqa: E402
from core.pipeline import ModelHub, Reporter, analyze  # noqa: E402
from main import STYLESHEET, _dark_palette  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402

FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "Tools" / "sample_photos"


def main() -> int:
    hub = ModelHub()
    report = Reporter(
        status_cb=lambda text: None,
        progress_cb=lambda value: None,
        should_cancel=lambda: False,
    )
    settings = Settings()
    settings.min_set_size = 3
    analysis = analyze(FOLDER, settings, hub, report)

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.resize(1120, 840)
    window.folder = FOLDER
    window.path_edit.setText(str(FOLDER))
    window.analysis = analysis
    window._fill_table()
    window._update_summary()
    window.status_label.setText("Готово")
    window.show()
    app.processEvents()

    print("before: sets", [(s.name, s.size) for s in analysis.sets],
          "left", len(analysis.leftovers))

    if analysis.leftovers and analysis.sets:
        window.set_combo.setCurrentIndex(0)
        item = window.leftovers_list.item(0)
        item.setSelected(True)
        window._assign_leftovers()
        app.processEvents()
        print("after assign: sets", [(s.name, s.size) for s in analysis.sets],
              "left", len(analysis.leftovers))

    QInputDialog.getText = staticmethod(lambda *args, **kwargs: ("manual_set", True))
    if analysis.leftovers:
        item = window.leftovers_list.item(0)
        item.setSelected(True)
        window._create_set_from_leftovers()
        app.processEvents()
        print("after new: sets", [(s.name, s.size) for s in analysis.sets],
              "left", len(analysis.leftovers))

    out = BASE / "Tools" / "ui_manual.png"
    window.grab().save(str(out))
    print("saved", out)
    window.close()
    hub.unload()
    hub.close()
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
