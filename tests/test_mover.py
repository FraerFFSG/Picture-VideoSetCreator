from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.models import Analysis, Photo, PhotoSet  # noqa: E402
from core.mover import move_sets  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def _make_analysis(folder: Path, count: int) -> Analysis:
    photos = []
    for i in range(count):
        path = folder / f"img_{i}.jpg"
        path.write_bytes(b"fake")
        stat = path.stat()
        photos.append(
            Photo(path=path, rel=path.name, mtime=stat.st_mtime,
                  mtime_ns=stat.st_mtime_ns, size=stat.st_size)
        )
    photo_set = PhotoSet(members=list(range(count)), name="park", medoid=0)
    return Analysis(folder=folder, photos=photos, sets=[photo_set])


def test_move() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        analysis = _make_analysis(folder, 3)
        report = move_sets(analysis, analysis.sets)
        check(report["moved"] == 3, f"moved 3, got {report['moved']}")
        target = folder / "park"
        check(target.is_dir(), "target folder created")
        check(
            sorted(p.name for p in target.iterdir())
            == ["img_0.jpg", "img_1.jpg", "img_2.jpg"],
            "files moved",
        )
        check(not (folder / "img_0.jpg").exists(), "source removed")

        analysis2 = _make_analysis(folder, 2)
        report2 = move_sets(analysis2, analysis2.sets)
        check(report2["moved"] == 2, "second move done")
        check((folder / "park_2").is_dir(), "collision suffix used")
        check(report2["sets"] == ["park"], "handled set name reported")


def test_move_duplicates_to_folder() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        analysis = _make_analysis(folder, 5)
        # Файлы 0..2 — обычный сет, 3 и 4 — скрытые дубликаты.
        analysis.sets[0].members = [0, 1, 2]
        analysis.duplicates = [3, 4]
        report = move_sets(
            analysis, analysis.sets, duplicates=analysis.duplicates
        )
        check(report["moved"] == 5, f"moved set+duplicates: {report}")
        check(report["duplicates_moved"] == 2, "duplicates_moved counter")
        check((folder / "park").is_dir(), "set folder created")
        check((folder / "_Дубликаты").is_dir(), "_Дубликаты folder created")
        check(
            sorted(p.name for p in (folder / "_Дубликаты").iterdir())
            == ["img_3.jpg", "img_4.jpg"],
            "duplicates moved to _Дубликаты",
        )
        check("_Дубликаты" in report["folders"], "duplicates folder reported")


def main() -> int:
    test_move()
    test_move_duplicates_to_folder()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: mover tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
