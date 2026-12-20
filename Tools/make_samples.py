from __future__ import annotations

import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "Tools" / "sample_photos"


def gradient(size, top, bottom):
    width, height = size
    image = Image.new("RGB", size, top)
    draw = ImageDraw.Draw(image)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3))
        draw.line([(0, y), (width, y)], fill=color)
    return image


def park(seed: int) -> Image.Image:
    rng = random.Random(seed)
    image = gradient((640, 480), (120, 180, 220), (40, 120, 60))
    draw = ImageDraw.Draw(image)
    for _ in range(8):
        x = rng.randint(0, 600)
        y = rng.randint(120, 380)
        draw.rectangle([x, y, x + 26, y + 120], fill=(90, 60, 35))
        draw.ellipse([x - 45, y - 70, x + 70, y + 20], fill=(35, 120, 45))
    draw.rectangle([0, 400, 640, 480], fill=(70, 110, 50))
    return image


def studio(seed: int) -> Image.Image:
    rng = random.Random(seed)
    image = gradient((640, 480), (245, 245, 245), (215, 215, 220))
    draw = ImageDraw.Draw(image)
    x = 320 + rng.randint(-30, 30)
    draw.ellipse([x - 70, 120, x + 70, 300], fill=(200, 150, 120))
    draw.rectangle([x - 90, 280, x + 90, 440], fill=(60, 60, 80))
    return image


def beach(seed: int) -> Image.Image:
    rng = random.Random(seed)
    image = gradient((640, 480), (90, 170, 230), (200, 220, 235))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 300, 640, 480], fill=(222, 200, 150))
    draw.ellipse([40, 40, 120, 120], fill=(255, 240, 180))
    for _ in range(5):
        x = rng.randint(0, 600)
        draw.ellipse([x, 330, x + 40, 360], fill=(210, 190, 160))
    return image


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, maker in (("park", park), ("studio", studio), ("beach", beach)):
        for i in range(4):
            image = maker(i + 1)
            image.save(OUT / f"{name}_{i + 1}.jpg", quality=90)
    print(f"Создано {len(list(OUT.glob('*.jpg')))} изображений в {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
