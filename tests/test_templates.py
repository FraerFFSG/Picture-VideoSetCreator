from __future__ import annotations

import sys
import tempfile
from datetime import date
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.models import Analysis, Photo, PhotoSet  # noqa: E402
from core.mover import move_sets  # noqa: E402
from core.templates import (  # noqa: E402
    build_set_tokens,
    render_name_template,
    render_path_segments,
    render_preview,
    render_set_path,
    validate_name_template,
    validate_path_template,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def expect_error(func, message: str) -> None:
    failed = False
    try:
        func()
    except ValueError:
        failed = True
    check(failed, message)


def make_sample():
    photo = Photo(
        path=Path("a.jpg"),
        rel="a.jpg",
        mtime=1.0,
        size=10,
        action_detail="casual",
        action_detail_label="обычная",
        view="side",
        view_label="сбоку",
    )
    photo_set = PhotoSet(
        members=[0],
        name="park_solo",
        medoid=0,
        theme="solo",
        theme_label="один человек",
        style="anime",
        style_label="аниме",
        action="walk",
        action_label="ходьба",
        detail="casual",
        detail_label="обычная",
        view="side",
        view_label="сбоку",
        nsfw=True,
    )
    return photo, photo_set


def test_validation() -> None:
    check(validate_name_template("") == "", "empty name template")
    check(
        validate_name_template("{base}_{action}") == "{base}_{action}",
        "valid name template",
    )
    expect_error(
        lambda: validate_name_template("park/{name}"),
        "slash rejected in name template",
    )
    expect_error(
        lambda: validate_name_template("{base}_{unknown}"),
        "unknown name field rejected",
    )
    expect_error(
        lambda: validate_name_template("{base"),
        "unmatched brace rejected",
    )
    check(validate_path_template("") == "{name}", "empty path fallback")
    check(
        validate_path_template("{style}/{action}/{name}")
        == "{style}/{action}/{name}",
        "valid path template",
    )
    expect_error(
        lambda: validate_path_template("{style}/{bad}/{name}"),
        "unknown path field rejected",
    )


def test_tokens_and_render() -> None:
    photo, photo_set = make_sample()
    tokens = build_set_tokens(
        photo_set, [photo], base="park", today=date(2026, 1, 2)
    )
    check(tokens["base"] == "park", "base token")
    check(tokens["theme"] == "solo", "theme token")
    check(tokens["theme_label"] == "odin_chelovek", "theme label token")
    check(tokens["style"] == "anime", "style token")
    check(tokens["style_label"] == "anime", "style label token")
    check(tokens["action"] == "walk", "action token")
    check(tokens["detail"] == "casual", "detail token")
    check(tokens["view"] == "side", "view token")
    check(tokens["nsfw"] == "nsfw", "nsfw token")
    check(tokens["count"] == "1", "count token")
    check(tokens["date"] == "2026-01-02", "date token")

    name = render_name_template(
        "{base}_{theme}_{style}_{action}_{nsfw}", tokens, 48
    )
    check(name == "park_solo_anime_walk_nsfw", f"name template: {name}")
    check(
        render_name_template("{base}_{date}", tokens, 12)
        == "park_2026",
        "name template truncation",
    )

    parts = render_set_path(
        "{style}/{nsfw}/{action}/{name}",
        photo_set,
        [photo],
        today=date(2026, 1, 2),
    )
    check(
        parts == ["anime", "nsfw", "walk", "park_solo"],
        f"path segments: {parts}",
    )
    photo_set.nsfw = False
    tokens = build_set_tokens(photo_set, [photo], base="park")
    parts = render_path_segments("{style}/{nsfw}/{action}/{name}", tokens)
    check(parts == ["anime", "walk", "park_solo"], f"empty segment: {parts}")
    parts = render_path_segments("../../{name}", tokens)
    check(parts == ["park_solo"], f"traversal sanitized: {parts}")
    check(
        render_preview("{base}_{style}", tokens, is_path=False) == "park_anime",
        "preview name",
    )
    check(
        render_preview("{style}/{name}", tokens, is_path=True)
        == "anime/park_solo",
        "preview path",
    )


def test_move_with_template() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        photos = []
        for index in range(2):
            path = folder / f"img_{index}.jpg"
            path.write_bytes(b"data")
            stat = path.stat()
            photos.append(
                Photo(path=path, rel=path.name, mtime=stat.st_mtime,
                      mtime_ns=stat.st_mtime_ns, size=stat.st_size)
            )
        photo_set = PhotoSet(
            members=[0, 1],
            name="park_set",
            medoid=0,
            style="live",
            action="walk",
        )
        analysis = Analysis(
            folder=folder, photos=photos, sets=[photo_set]
        )
        report = move_sets(
            analysis,
            analysis.sets,
            path_template="{style}/{action}/{name}",
        )
        check(report["moved"] == 2, f"nested move count: {report}")
        target = folder / "live" / "walk" / "park_set"
        check(target.is_dir(), "nested target created")
        check(
            sorted(p.name for p in target.iterdir())
            == ["img_0.jpg", "img_1.jpg"],
            "files in nested target",
        )
        check(report["folders"] == ["live/walk/park_set"], "nested rel path")

        # Повторная раскладка в тот же путь получает суффикс _2.
        for index in range(2):
            (folder / f"img_{index}.jpg").write_bytes(b"data")
        photos2 = [
            Photo(
                path=folder / f"img_{index}.jpg",
                rel=f"img_{index}.jpg",
                mtime=(folder / f"img_{index}.jpg").stat().st_mtime,
                mtime_ns=(folder / f"img_{index}.jpg").stat().st_mtime_ns,
                size=4,
            )
            for index in range(2)
        ]
        set2 = PhotoSet(
            members=[0, 1],
            name="park_set",
            medoid=0,
            style="live",
            action="walk",
        )
        analysis2 = Analysis(folder=folder, photos=photos2, sets=[set2])
        report2 = move_sets(
            analysis2,
            analysis2.sets,
            path_template="{style}/{action}/{name}",
        )
        check(report2["moved"] == 2, "nested second move")
        check(
            (folder / "live" / "walk" / "park_set_2").is_dir(),
            "nested collision suffix",
        )


def test_pipeline_helpers() -> None:
    from core.config import Settings
    from core.pipeline import Reporter, _filter_quality_sets, _set_names

    photo = Photo(
        path=Path("a.jpg"),
        rel="a.jpg",
        mtime=1.0,
        size=10,
        action_detail="nude",
        action_detail_label="обнажённая",
        view="side",
        view_label="сбоку",
    )
    photo_set = PhotoSet(
        members=[0],
        medoid=0,
        name_hint="park",
        theme="solo",
        theme_label="один человек",
        style="anime",
        style_label="аниме",
        action="walk",
        action_label="ходьба",
        nsfw=True,
    )

    class _Cache:
        def get(self, _photo):
            return ""

        def put(self, _photo, _caption):
            pass

        def save(self):
            pass

    class _Hub:
        caption_cache = _Cache()

    settings = Settings(
        name_template="{base}_{style}_{action}_{nsfw}", name_max_len=48
    )
    report = Reporter(lambda _s: None, lambda _p: None, lambda: False)
    sets = _set_names(
        [photo_set], [photo], settings, _Hub(), report, set(), forced=None
    )
    check(
        sets[0].name == "park_anime_walk_nsfw",
        f"pipeline template name: {sets[0].name}",
    )
    check(sets[0].detail == "nude", "pipeline detail populated")
    check(sets[0].view == "side", "pipeline view populated")

    # Фильтр качества: плохой файл исключается из сета и попадает в filtered.
    from core.models import PhotoSet as PS

    photos = [
        Photo(path=Path("1.jpg"), rel="1.jpg", mtime=0, size=1),
        Photo(path=Path("2.jpg"), rel="2.jpg", mtime=0, size=1),
        Photo(path=Path("3.jpg"), rel="3.jpg", mtime=0, size=1),
    ]
    photos[1].quality_issues = ["blurry"]
    quality_set = PS(members=[0, 1, 2], medoid=1, name="test")
    left: list[int] = []
    sets_out, leftovers, filtered = _filter_quality_sets(
        [quality_set], left, photos, Settings(min_set_size=2)
    )
    check(filtered == [1], f"filtered indices: {filtered}")
    check(len(sets_out) == 1 and sets_out[0].members == [0, 2], "bad removed")
    check(sets_out[0].medoid == 0, "medoid repaired")
    check(leftovers == [], f"bad not in leftovers: {leftovers}")


def main() -> int:
    test_validation()
    test_tokens_and_render()
    test_move_with_template()
    test_pipeline_helpers()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: template tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
