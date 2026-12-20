from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.name_groups import filename_tokens  # noqa: E402
from core.name_words import (  # noqa: E402
    DEFAULT_STOPWORDS,
    NameWordsCatalog,
    default_name_words,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_defaults_include_articles_and_pronouns() -> None:
    for word in ("the", "and", "your", "this", "кто", "что", "его", "она", "мой"):
        check(word in DEFAULT_STOPWORDS, f"default stopword missing: {word}")
    check("dance" not in DEFAULT_STOPWORDS, "dance must stay meaningful")
    check("author" not in DEFAULT_STOPWORDS, "author must stay meaningful")
    check("ivan" not in DEFAULT_STOPWORDS, "custom name must stay meaningful")


def test_default_token_filter() -> None:
    check(
        filename_tokens("the_dance1.mp4") == {"dance"},
        "default article filter: the_dance1",
    )
    check(
        filename_tokens("my_author_02.mp4") == {"author"},
        "default pronoun filter",
    )
    check(
        filename_tokens("кто_автор1.mp4") == {"автор"},
        "default russian pronoun filter",
    )
    check(
        filename_tokens("the_dance1.mp4", {"the", "dance"}) == set(),
        "custom stopwords argument",
    )


def test_catalog_roundtrip_and_validation() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "name_words.json"
        catalog = NameWordsCatalog(path)
        check(path.exists(), "catalog file created")
        check("the" in catalog.words and "dance" not in catalog.words, "defaults")
        items = default_name_words() + [{"word": "Реклама", "category": "своё"}]
        catalog.save(items)
        check("реклама" in catalog.words, "custom word saved lowercased")
        again = NameWordsCatalog(path)
        check(
            again.words == catalog.words,
            "words survive reload",
        )
        check(
            any(
                item["word"] == "реклама" and item["category"] == "своё"
                for item in again.items
            ),
            "category survives reload",
        )
        for bad in (
            [{"word": "", "category": "x"}],
            [{"word": "two words", "category": "x"}],
            [
                {"word": "word", "category": "x"},
                {"word": "WORD", "category": "y"},
            ],
        ):
            failed = False
            try:
                catalog.save(bad)
            except ValueError:
                failed = True
            check(failed, f"invalid words must be rejected: {bad}")


def main() -> int:
    test_defaults_include_articles_and_pronouns()
    test_default_token_filter()
    test_catalog_roundtrip_and_validation()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: name words tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
