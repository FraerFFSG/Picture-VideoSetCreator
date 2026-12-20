from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.models import Photo  # noqa: E402
from core.text_detect import detect_text_image  # noqa: E402
from core.theme import split_sets_by_text  # noqa: E402
from core.models import PhotoSet  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def text_image() -> Image.Image:
    image = Image.new("RGB", (640, 480), (35, 75, 115))
    draw = ImageDraw.Draw(image)
    font = None
    for candidate in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ):
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 28)
            break
    if font is None:
        font = ImageFont.load_default()
    draw.text((30, 30), "MEME CAPTION HERE", fill=(255, 255, 255), font=font)
    draw.text((30, 100), "second line 12345", fill=(255, 220, 40), font=font)
    return image


def plain_image() -> Image.Image:
    image = Image.new("RGB", (640, 480), (80, 140, 90))
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 100, 540, 300), fill=(200, 180, 120))
    draw.ellipse((200, 150, 420, 350), fill=(30, 60, 140))
    return image


def test_detect_text() -> None:
    result = detect_text_image(text_image())
    check(result.has_text, f"text detected: {result}")
    check(result.lines >= 1, f"text lines: {result}")
    plain = detect_text_image(plain_image())
    check(not plain.has_text, f"plain image not text: {plain}")
    solid = detect_text_image(Image.new("RGB", (640, 480), (10, 20, 30)))
    check(not solid.has_text, "solid image not text")
    noise = Image.fromarray(
        np.random.default_rng(1).integers(
            0, 255, (480, 640, 3), dtype=np.uint8
        )
    )
    check(not detect_text_image(noise).has_text, "noise not text")


def test_split_sets_by_text() -> None:
    photos: list[Photo] = []
    for index in range(6):
        photo = Photo(
            path=Path(f"t{index}.jpg"),
            rel=f"t{index}.jpg",
            mtime=float(index),
            size=1,
            has_text=index < 3,
        )
        photos.append(photo)
    embeddings = np.eye(6, dtype=np.float32)
    sets, leftovers = split_sets_by_text(
        [PhotoSet(members=list(range(6)), medoid=0, name="s", name_hint="s")],
        photos,
        embeddings,
        min_size=2,
        min_video_size=2,
        enabled=True,
    )
    check(leftovers == [], f"text split leftovers: {leftovers}")
    check(len(sets) == 2, f"text split sets: {len(sets)}")
    check(
        sorted(s.has_text for s in sets) == [False, True],
        f"text flags: {[s.has_text for s in sets]}",
    )
    small_photos = [
        Photo(
            path=Path(f"u{index}.jpg"),
            rel=f"u{index}.jpg",
            mtime=float(index),
            size=1,
            has_text=(index == 0),
        )
        for index in range(4)
    ]
    small_sets, small_left = split_sets_by_text(
        [PhotoSet(members=[0, 1, 2, 3], medoid=1, name="s", name_hint="s")],
        small_photos,
        np.eye(4, dtype=np.float32),
        min_size=3,
        min_video_size=3,
        enabled=True,
    )
    check(len(small_sets) == 1 and not small_sets[0].has_text, "small text group out")
    check(small_left == [0], f"text small leftover: {small_left}")


def main() -> int:
    test_detect_text()
    test_split_sets_by_text()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: text detect tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
