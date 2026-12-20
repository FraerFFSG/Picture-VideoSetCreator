from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.config import Settings  # noqa: E402
from core.mover import move_sets  # noqa: E402
from core.pipeline import ModelHub, Reporter, analyze  # noqa: E402

SAMPLES = BASE / "Tools" / "sample_photos"


def main() -> int:
    if not SAMPLES.is_dir():
        print("Нет тестовых изображений, запустите Tools/make_samples.py")
        return 2

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "photos"
        folder.mkdir()
        for path in SAMPLES.glob("*.jpg"):
            shutil.copy2(path, folder / path.name)

        hub = ModelHub()
        report = Reporter(
            status_cb=lambda text: print(f"[status] {text}"),
            progress_cb=lambda value: None,
            should_cancel=lambda: False,
        )
        settings = Settings()
        settings.min_set_size = 3
        analysis = analyze(folder, settings, hub, report)
        print(f"\nФото: {analysis.total}, сетов: {len(analysis.sets)}, "
              f"вне сетов: {analysis.leftover_count}, ошибок: {len(analysis.errors)}")
        for photo_set in analysis.sets:
            print(f"  {photo_set.name:<16} {photo_set.size:>2} фото  "
                  f"caption={photo_set.caption[:70]!r}")

        if not analysis.sets:
            print("Сеты не найдены — нечего перемещать")
            return 1

        report_data = move_sets(analysis, analysis.sets)
        print("\nПеремещение:", report_data)
        print("Осталось в корне:", sorted(p.name for p in folder.iterdir()))
        for name in report_data["folders"]:
            target = folder / name
            print(f"  {name}/: {len(list(target.iterdir()))} файлов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
