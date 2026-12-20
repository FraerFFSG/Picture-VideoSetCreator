from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.config import Settings  # noqa: E402
from core.models import Photo  # noqa: E402
from core.name_groups import (  # noqa: E402
    filename_tokens,
    find_name_groups,
    name_sets_for_photos,
)
from core.pipeline import _cluster_with_names  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def make_photos(names, styles=None):
    styles = styles or ["live"] * len(names)
    return [
        Photo(
            path=Path(f"E:/folder/{name}"),
            rel=name,
            mtime=0.0,
            size=0,
            style=styles[i],
        )
        for i, name in enumerate(names)
    ]


def test_tokens() -> None:
    check(filename_tokens("dance1.mp4") == {"dance"}, "dance1")
    check(filename_tokens("DANCE_02.mov") == {"dance"}, "DANCE_02")
    check(filename_tokens("dance 3 final.mp4") == {"dance"}, "dance 3 final")
    check(filename_tokens("clip (author).mp4") == {"author"}, "clip (author)")
    check(filename_tokens("photo [Ivanov] 01.jpg") == {"ivanov"}, "brackets")
    check(filename_tokens("IMG_0952.jpg") == set(), "IMG_0952")
    check(filename_tokens("DSC0001.JPG") == set(), "DSC0001")
    check(filename_tokens("PXL_20240101_123456.jpg") == set(), "PXL")
    check(
        filename_tokens("0gnh67ueo46qxs4eddpq4.mp4") == set(),
        "random alnum hash",
    )
    check(
        filename_tokens("a3f9c2b8e1d4.mp4") == set(),
        "random hex hash",
    )
    check(filename_tokens("танец1.mp4") == {"танец"}, "cyrillic dance1")
    check(filename_tokens("видео (Иван).mp4") == {"иван"}, "cyrillic author")
    check(filename_tokens("Screenshot 2024-01-01 at 12.00.00.png") == set(),
          "screenshot name")
    check(filename_tokens("video_2024-01-01.mp4") == set(), "video date")
    check(filename_tokens("DanceSet1.JPG") == {"dance"}, "camelCase + stopword")
    check("set" not in filename_tokens("dance_set1.mp4"), "stopword set")


def test_find_groups() -> None:
    photos = make_photos(
        [
            "dance1.mp4",
            "dance2.mp4",
            "dance3.mp4",
            "IMG_0952.jpg",
            "IMG_0953.jpg",
            "0gnh67ueo46qxs4eddpq4.mp4",
        ]
    )
    groups = find_name_groups(photos, 3)
    check(groups == [("dance", [0, 1, 2])], f"dance group expected: {groups}")

    check(find_name_groups(photos, 4) == [], "below min_size no groups")

    # Автор есть у всех, dance — у трёх: сначала выделяется более специфичный
    # dance, затем оставшиеся файлы автора.
    photos2 = make_photos(
        [
            "author_dance1.mp4",
            "author_dance2.mp4",
            "author_dance3.mp4",
            "author_1.mp4",
            "author_2.mp4",
            "author_3.mp4",
        ]
    )
    groups2 = find_name_groups(photos2, 3)
    check(
        groups2 == [("dance", [0, 1, 2]), ("author", [3, 4, 5])],
        f"overlap resolution: {groups2}",
    )


def test_name_sets_style_split() -> None:
    names = [f"dance{i}.mp4" for i in range(1, 9)]
    styles = ["live"] * 4 + ["anime"] * 4
    photos = make_photos(names, styles=styles)
    embeddings = np.eye(len(photos), dtype=np.float32)
    sets, assigned = name_sets_for_photos(photos, embeddings, 3)
    check(len(sets) == 2, f"expected 2 style name sets, got {len(sets)}")
    check({s.style for s in sets} == {"live", "anime"}, "style split")
    check({s.name_hint for s in sets} == {"dance", "dance_anime"}, "hints")
    check(assigned == set(range(8)), "all files assigned")

    # Маленькая стилевая подгруппа не принудительно сливается с другой.
    photos2 = make_photos(names[:6], styles=["live"] * 4 + ["anime"] * 2)
    emb2 = np.eye(len(photos2), dtype=np.float32)
    sets2, assigned2 = name_sets_for_photos(photos2, emb2, 3)
    check(len(sets2) == 1 and sets2[0].style == "live", "live only set")
    check(assigned2 == {0, 1, 2, 3}, f"small style group unassigned: {assigned2}")


def test_use_name_sets_toggle() -> None:
    names = [f"dance{i}.jpg" for i in range(1, 8)]
    photos = make_photos(names, styles=["live"] * 7)
    embeddings = np.ones((len(photos), 8), dtype=np.float32)
    settings = Settings(use_name_sets=True, min_set_size=7)
    name_sets, assigned, members, _medoids, _leftovers = _cluster_with_names(
        photos, embeddings, settings
    )
    check(len(name_sets) == 1 and len(assigned) == 7, "name sets enabled")
    check(not members, "all photos consumed by name set")

    settings_off = Settings(use_name_sets=False, min_set_size=7)
    name_sets, assigned, members, _medoids, _leftovers = _cluster_with_names(
        photos, embeddings, settings_off
    )
    check(not name_sets and not assigned, "name sets disabled")
    check(
        len(members) == 1 and len(members[0]) == 7,
        f"background clustering still works: {members}",
    )


def main() -> int:
    test_tokens()
    test_find_groups()
    test_name_sets_style_split()
    test_use_name_sets_toggle()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: name group tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
