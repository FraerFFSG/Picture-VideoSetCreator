from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "App"))

from core.models import Photo  # noqa: E402
from core.naming import (  # noqa: E402
    build_name,
    caption_keywords,
    slugify,
    unique_name,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_slugify() -> None:
    check(slugify("Студия Белая", 15) == "studiya_belaya", "translit")
    check(slugify("Park Bench View", 12) == "park_bench", "shorten by words")
    check(len(slugify("Очень длинное название сета", 12)) <= 12, "length")
    check(slugify("CON", 15) != "con", "reserved names")
    check(slugify("!!!", 12) == "set", "empty fallback")
    check(slugify("a_b__c", 15) == "a_b_c", "underscore cleanup")


def test_keywords() -> None:
    caption = (
        "A woman in a red dress stands in a park near a wooden bench, "
        "green trees in the background."
    )
    words = caption_keywords(caption)
    check("park" in words, "park keyword")
    check("woman" not in words, "stopword removed")
    name = build_name(words, 15)
    check(name is not None and len(name) <= 15, "name length")
    check(build_name([], 15) is None, "no keywords")

    used: set[str] = set()
    check(unique_name("park", used, 15) == "park", "unique first")
    check(unique_name("park", used, 15) == "park_2", "unique second")
    check(unique_name("park", used, 15) == "park_3", "unique third")


def test_photo_helpers() -> None:
    photo = Photo(path=Path("a.jpg"), rel="a.jpg", mtime=100.0, size=10)
    key1 = photo.cache_key
    photo.mtime = 200.0
    check(key1 != photo.cache_key, "cache key depends on mtime")


def main() -> int:
    test_slugify()
    test_keywords()
    test_photo_helpers()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: naming tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
