from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "windows")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.config import Settings  # noqa: E402
from core.pipeline import ModelHub, Reporter, analyze  # noqa: E402
from main import STYLESHEET, _dark_palette  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402

SAMPLES = BASE / "Tools" / "sample_photos"
FOLDER = Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLES


def main() -> int:
    hub = ModelHub()
    report = Reporter(
        status_cb=lambda text: print(f"[status] {text}"),
        progress_cb=lambda value: None,
        should_cancel=lambda: False,
    )
    settings = Settings()
    settings.min_set_size = 3
    analysis = analyze(FOLDER, settings, hub, report)
    print(f"Сетов: {len(analysis.sets)}, фото: {analysis.total}")

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.resize(1120, 780)
    window.folder = FOLDER
    window.path_edit.setText(str(FOLDER))
    window.btn_open.setEnabled(True)
    window.analysis = analysis
    window._fill_table()
    window._update_summary()
    window.status_label.setText("Готово")
    window.progress.setValue(100)
    window.show()
    app.processEvents()
    out = BASE / "Tools" / "ui_dark.png"
    window.grab().save(str(out))
    print("saved", out)
    window.close()
    hub.unload()
    hub.close()
    print("done")
    import ctypes

    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 0)


if __name__ == "__main__":
    raise SystemExit(main())
