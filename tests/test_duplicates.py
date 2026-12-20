from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.duplicates as duplicates  # noqa: E402
from core.duplicates import (  # noqa: E402
    DuplicateMatch,
    choose_best_match,
    dhash_image,
    find_duplicates,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def noise_image(seed: int, width: int = 640, height: int = 480) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def test_dhash() -> None:
    image = noise_image(1)
    h1 = dhash_image(image)
    h2 = dhash_image(
        Image.fromarray(
            np.clip(np.asarray(image, dtype=np.int16) + 12, 0, 255).astype(
                np.uint8
            ),
            "RGB",
        )
    )
    check((h1 ^ h2).bit_count() <= 2, "dhash tolerates small brightness shift")
    check(dhash_image(noise_image(2)) != h1, "different images differ")


def test_find_duplicates() -> None:
    orig_path = duplicates.DUPLICATES_CACHE_PATH
    orig_store = duplicates._dup_store
    orig_store_path = duplicates._dup_store_path
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "photos"
            folder.mkdir()
            duplicates.DUPLICATES_CACHE_PATH = Path(tmp) / "dup_cache.db"
            duplicates._dup_store = None
            duplicates._dup_store_path = None

            image_a = noise_image(11)
            image_c = noise_image(22)
            near_c = Image.fromarray(
                np.clip(
                    np.asarray(image_c, dtype=np.int16) + 8, 0, 255
                ).astype(np.uint8),
                "RGB",
            )
            image_a.save(folder / "alpha.png")
            (folder / "alpha_copy.png").write_bytes(
                (folder / "alpha.png").read_bytes()
            )
            image_c.save(folder / "near_source.png")
            near_c.save(folder / "near_edit.png")
            noise_image(33).save(folder / "unique.png")

            groups, errors = find_duplicates(folder, max_distance=6)
            check(not errors, f"no scan errors: {errors}")
            check(len(groups) == 2, f"two groups: {len(groups)}")
            by_kind = {group.kind: group for group in groups}
            check("exact" in by_kind, "exact group found")
            check("similar" in by_kind, "similar group found")
            if "exact" in by_kind:
                names = {item.rel for item in by_kind["exact"].items}
                check(
                    names == {"alpha.png", "alpha_copy.png"},
                    f"exact group files: {names}",
                )
                check(by_kind["exact"].distance == 0, "exact distance 0")
            if "similar" in by_kind:
                names = {item.rel for item in by_kind["similar"].items}
                check(
                    names == {"near_source.png", "near_edit.png"},
                    f"similar group files: {names}",
                )
                check(
                    by_kind["similar"].distance <= 6,
                    f"similar distance: {by_kind['similar'].distance}",
                )

            check(
                duplicates.DUPLICATES_CACHE_PATH.exists(),
                "duplicate cache saved",
            )
            # Второй запуск использует кэш и даёт те же группы.
            if duplicates._dup_store is not None:
                duplicates._dup_store.close()
            duplicates._dup_store = None
            duplicates._dup_store_path = None
            groups2, _ = find_duplicates(folder, max_distance=6)
            check(len(groups2) == 2, "second scan groups")
            if duplicates._dup_store is not None:
                duplicates._dup_store.close()
            duplicates._dup_store = None
            duplicates._dup_store_path = None
    finally:
        if duplicates._dup_store is not None:
            duplicates._dup_store.close()
        duplicates.DUPLICATES_CACHE_PATH = orig_path
        duplicates._dup_store = orig_store
        duplicates._dup_store_path = orig_store_path


def test_smart_best_choice() -> None:
    def match(name, w, h, size, video=False):
        return DuplicateMatch(
            path=Path(name),
            rel=name,
            is_video=video,
            size=size,
            width=w,
            height=h,
        )

    items = [
        match("photo_copy.jpg", 1000, 800, 5000),
        match("photo.jpg", 1000, 800, 5000),
        match("small.jpg", 500, 400, 9000),
    ]
    check(choose_best_match(items) == 1, "non-copy original wins on tie")
    items2 = [
        match("big.jpg", 1920, 1080, 1000),
        match("video.mp4", 3840, 2160, 2000, video=True),
    ]
    check(choose_best_match(items2) == 1, "higher resolution wins")
    items3 = [
        match("same.jpg", 800, 600, 2000),
        match("same.mp4", 800, 600, 2000, video=True),
    ]
    check(choose_best_match(items3) == 0, "photo preferred on full tie")


def test_plan_duplicates_for_photos() -> None:
    from core.duplicates import find_duplicates_for_photos, plan_duplicate_photos
    from core.scan import scan_folder

    orig_path = duplicates.DUPLICATES_CACHE_PATH
    orig_store = duplicates._dup_store
    orig_store_path = duplicates._dup_store_path
    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "photos"
            folder.mkdir()
            duplicates.DUPLICATES_CACHE_PATH = Path(tmp) / "dup_plan.db"
            duplicates._dup_store = None
            duplicates._dup_store_path = None
            noise_image(55).save(folder / "best.png")
            (folder / "best_copy.png").write_bytes(
                (folder / "best.png").read_bytes()
            )
            noise_image(77).save(folder / "unique.png")
            photos, errors = scan_folder(folder, include_videos=False)
            check(not errors, f"scan errors: {errors}")
            groups = find_duplicates_for_photos(photos, max_distance=6)
            check(len(groups) == 1, f"one duplicate group: {len(groups)}")
            indices, info = plan_duplicate_photos(groups, photos)
            check(len(indices) == 1, f"one duplicate hidden: {indices}")
            hidden = indices[0]
            check(info[hidden]["keeper"] == "best.png", f"keeper: {info}")
            check(photos[hidden].duplicate_of == "best.png", "duplicate_of marked")
            if duplicates._dup_store is not None:
                duplicates._dup_store.close()
            duplicates._dup_store = None
            duplicates._dup_store_path = None
    finally:
        if duplicates._dup_store is not None:
            duplicates._dup_store.close()
        duplicates.DUPLICATES_CACHE_PATH = orig_path
        duplicates._dup_store = orig_store
        duplicates._dup_store_path = orig_store_path


def main() -> int:
    test_dhash()
    test_find_duplicates()
    test_smart_best_choice()
    test_plan_duplicates_for_photos()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: duplicate tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
