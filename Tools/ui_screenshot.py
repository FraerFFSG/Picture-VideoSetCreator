from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.models import Analysis, Photo, PhotoSet  # noqa: E402
from main import STYLESHEET, _dark_palette  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402

SAMPLES = BASE / "Tools" / "sample_photos"


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLESHEET)
    window = MainWindow()
    window.resize(1120, 780)

    photos = []
    for path in sorted(SAMPLES.glob("*.jpg")):
        photos.append(
            Photo(path=path, rel=path.name, mtime=0.0, size=path.stat().st_size)
        )

    sets = []
    index = 0
    for name in ("park", "studio", "beach"):
        members = list(range(index, index + 4))
        sets.append(PhotoSet(members=members, name=name, medoid=index))
        index += 4

    window.folder = SAMPLES
    window.path_edit.setText(str(SAMPLES))
    window.analysis = Analysis(folder=SAMPLES, photos=photos, sets=sets)
    window._fill_table()
    window._update_summary()
    window.status_label.setText("Готово")
    window.progress.setValue(100)
    window.show()
    app.processEvents()
    out = BASE / "Tools" / "ui_preview.png"
    window.grab().save(str(out))
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
