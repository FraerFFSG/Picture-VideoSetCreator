from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "windows")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QTableWidgetSelectionRange,
)

from core.config import Settings  # noqa: E402
from core.pipeline import ModelHub, Reporter, analyze  # noqa: E402
from main import STYLESHEET, _dark_palette  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402

FOLDER = BASE / "Tools" / "sample_photos"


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
    window.show()
    app.processEvents()

    print("start sets:", [(s.name, s.size) for s in analysis.sets])
    window.table.setRangeSelected(
        QTableWidgetSelectionRange(0, 0, 1, 4), True
    )
    app.processEvents()
    print("selected rows:", window._selected_rows(),
          "merge enabled:", window.btn_merge.isEnabled())
    window._merge_selected_sets()
    app.processEvents()
    print("after merge:", [(s.name, s.size) for s in analysis.sets])

    window.table.selectRow(0)
    app.processEvents()
    source = analysis.sets[0]
    target = analysis.sets[1]
    photo = source.members[0]
    window.table.photos_dropped.emit(0, 1, [photo])
    app.processEvents()
    print("after drag:", [(s.name, s.size) for s in analysis.sets])

    window._zoom_table(120)
    window._zoom_set_preview(120)
    window._zoom_leftovers(-120)
    app.processEvents()
    print("sizes:", window._table_icon, window._preview_tile,
          window._leftover_tile, "panels:", window.splitter.sizes())

    print(
        "vis preview", window.preview_scroll.isVisible(),
        window.preview_scroll.isHidden(),
        "left", window.leftovers_group.isVisible(),
        window.leftovers_group.isHidden(),
    )
    print(
        "split", window.splitter.sizes(),
        "tiles", len(window._preview_tiles),
        "row", window.table.currentRow(),
    )
    for tile in window._preview_tiles[:3]:
        print("tile", tile.isVisible(), tile.geometry())

    out = BASE / "Tools" / "ui_interactions.png"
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
