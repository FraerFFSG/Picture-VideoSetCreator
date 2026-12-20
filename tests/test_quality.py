from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.quality as quality  # noqa: E402
from core.models import Photo  # noqa: E402
from core.quality import (  # noqa: E402
    QualityThresholds,
    assess_photo,
    issues_for_metrics,
    metrics_from_image,
    save_quality_cache,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def sharp_image(width: int = 800, height: int = 600) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(50, 205, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, "RGB")


def test_metrics() -> None:
    sharp = sharp_image()
    m_sharp = metrics_from_image(sharp, name="photo.jpg", suffix=".jpg")
    check(m_sharp.width == 800 and m_sharp.height == 600, "image dimensions")
    check(m_sharp.blur > 100, f"sharp blur score: {m_sharp.blur}")
    check(30 < m_sharp.brightness < 230, "sharp brightness")

    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=12))
    m_blur = metrics_from_image(blurred, name="blur.jpg", suffix=".jpg")
    check(m_blur.blur < m_sharp.blur / 5, f"blurred score: {m_blur.blur}")
    thresholds = QualityThresholds(blur=(m_blur.blur + m_sharp.blur) / 4)
    issues = issues_for_metrics(m_blur, thresholds)
    check("blurry" in issues, f"blur flagged: {issues}")
    check(
        "blurry" not in issues_for_metrics(m_sharp, thresholds),
        "sharp not flagged",
    )

    dark = Image.new("RGB", (800, 600), (5, 5, 8))
    m_dark = metrics_from_image(dark, name="dark.jpg", suffix=".jpg")
    check("dark" in issues_for_metrics(m_dark, thresholds), "dark flagged")

    bright = Image.new("RGB", (800, 600), (252, 250, 250))
    m_bright = metrics_from_image(bright, name="bright.jpg", suffix=".jpg")
    check(
        "overexposed" in issues_for_metrics(m_bright, thresholds),
        "overexposed flagged",
    )

    small = sharp_image(320, 240)
    m_small = metrics_from_image(small, name="small.jpg", suffix=".jpg")
    check(
        "small"
        in issues_for_metrics(
            m_small, QualityThresholds(blur=0, min_side=480)
        ),
        "small flagged",
    )

    m_shot = metrics_from_image(
        sharp_image(1920, 1080),
        name="Screenshot_2026-01-01.png",
        suffix=".png",
    )
    check(m_shot.screenshot, "screenshot by name")
    check(
        "screenshot" in issues_for_metrics(m_shot, thresholds),
        "screenshot flagged",
    )
    m_png = metrics_from_image(
        sharp_image(1920, 1080), name="image_001.png", suffix=".png"
    )
    check(m_png.screenshot, "screenshot by common screen size")
    m_jpg = metrics_from_image(
        sharp_image(1920, 1080), name="image_001.jpg", suffix=".jpg"
    )
    check(not m_jpg.screenshot, "jpeg common size not screenshot")
    issues = issues_for_metrics(
        m_shot, QualityThresholds(detect_screenshots=False, blur=0, min_side=0)
    )
    check("screenshot" not in issues, "screenshot toggle off")


def test_assess_and_cache() -> None:
    orig_path = quality.QUALITY_CACHE_PATH
    orig_cache = quality._quality_cache
    orig_dirty = quality._quality_dirty
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            quality.QUALITY_CACHE_PATH = tmp_path / "quality.json"
            quality._quality_cache = None
            quality._quality_dirty = False
            img_path = tmp_path / "dark_photo.png"
            Image.new("RGB", (800, 600), (4, 4, 4)).save(img_path)
            photo = Photo(
                path=img_path, rel=img_path.name, mtime=1.0,
                size=img_path.stat().st_size,
            )
            thresholds = QualityThresholds(
                blur=0, dark=35, bright=230, min_side=100
            )
            assessment = assess_photo(photo, thresholds)
            check("dark" in assessment.issues, f"assess dark: {assessment.issues}")
            check("тёмное" in assessment.reasons, "russian reason text")
            check(photo.quality_issues == assessment.issues, "issues attached")
            save_quality_cache()
            check(quality.QUALITY_CACHE_PATH.exists(), "quality cache saved")
            quality._quality_cache = None
            again = assess_photo(photo, thresholds)
            check(again.metrics.width == 800, "metrics loaded from cache")
            check("dark" in again.issues, "cached issues recomputed")
    finally:
        quality.QUALITY_CACHE_PATH = orig_path
        quality._quality_cache = orig_cache
        quality._quality_dirty = orig_dirty


def main() -> int:
    test_metrics()
    test_assess_and_cache()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: quality tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
