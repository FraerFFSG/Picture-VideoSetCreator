from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import CACHE_DIR
from . import video as video_lib

log = logging.getLogger(__name__)

QUALITY_CACHE_PATH = CACHE_DIR / "quality_v1.json"
_QUALITY_LOCK = threading.RLock()
_quality_cache: dict[str, dict] | None = None
_quality_dirty = False

ISSUE_LABELS = {
    "screenshot": "скриншот",
    "blurry": "размыто",
    "dark": "тёмное",
    "overexposed": "пересвечено",
    "small": "маленькое разрешение",
}

_SCREENSHOT_WORDS = (
    "screenshot",
    "screen shot",
    "screen_shot",
    "screen capture",
    "screencapture",
    "snipping",
    "скриншот",
    "скрин ",
    "снимок экрана",
)

_COMMON_SCREEN_SIZES = {
    (1280, 720), (1366, 768), (1440, 900), (1536, 864),
    (1600, 900), (1680, 1050), (1920, 1080), (1920, 1200),
    (2048, 1152), (2560, 1080), (2560, 1440), (2560, 1600),
    (2880, 1800), (3440, 1440), (3840, 2160), (5120, 2880),
    (720, 1280), (768, 1366), (900, 1440), (1080, 1920),
    (1080, 2340), (1080, 2400), (1170, 2532), (1179, 2556),
    (1242, 2688), (1284, 2778), (750, 1334), (828, 1792),
    (1125, 2436), (1440, 2560), (1440, 3200),
}


@dataclass
class QualityThresholds:
    min_side: int = 480
    blur: float = 35.0
    dark: float = 35.0
    bright: float = 230.0
    detect_screenshots: bool = True

    @classmethod
    def from_settings(cls, settings) -> "QualityThresholds":
        return cls(
            min_side=int(getattr(settings, "quality_min_side", 480) or 480),
            blur=float(getattr(settings, "quality_blur", 35.0) or 0.0),
            dark=float(getattr(settings, "quality_dark", 35.0) or 0.0),
            bright=float(getattr(settings, "quality_bright", 230.0) or 255.0),
            detect_screenshots=bool(
                getattr(settings, "quality_detect_screenshots", True)
            ),
        )


@dataclass
class QualityMetrics:
    width: int = 0
    height: int = 0
    blur: float = 0.0
    brightness: float = 0.0
    clipped_high: float = 0.0
    screenshot: bool = False

    def to_dict(self) -> dict:
        return {
            "width": int(self.width),
            "height": int(self.height),
            "blur": round(float(self.blur), 3),
            "brightness": round(float(self.brightness), 3),
            "clipped_high": round(float(self.clipped_high), 4),
            "screenshot": bool(self.screenshot),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "QualityMetrics":
        return cls(
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            blur=float(data.get("blur", 0.0) or 0.0),
            brightness=float(data.get("brightness", 0.0) or 0.0),
            clipped_high=float(data.get("clipped_high", 0.0) or 0.0),
            screenshot=bool(data.get("screenshot", False)),
        )


@dataclass
class QualityAssessment:
    photo: object
    metrics: QualityMetrics
    issues: list[str]

    @property
    def is_bad(self) -> bool:
        return bool(self.issues)

    @property
    def reasons(self) -> str:
        return ", ".join(ISSUE_LABELS.get(code, code) for code in self.issues)


def _load_cache() -> dict[str, dict]:
    global _quality_cache
    with _QUALITY_LOCK:
        if _quality_cache is None:
            try:
                raw = json.loads(
                    QUALITY_CACHE_PATH.read_text(encoding="utf-8")
                )
                _quality_cache = {
                    str(key): dict(value)
                    for key, value in raw.items()
                    if isinstance(value, dict)
                }
            except (OSError, ValueError, TypeError):
                _quality_cache = {}
        return _quality_cache


def save_quality_cache() -> None:
    global _quality_dirty
    with _QUALITY_LOCK:
        if not _quality_dirty or _quality_cache is None:
            return
        try:
            QUALITY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = QUALITY_CACHE_PATH.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(_quality_cache, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(QUALITY_CACHE_PATH)
            _quality_dirty = False
        except OSError:
            log.exception("Не удалось сохранить кэш качества")


def _screenshot_guess(
    name: str, suffix: str, width: int, height: int
) -> bool:
    lowered = str(name or "").lower().replace("ё", "е")
    if any(word in lowered for word in _SCREENSHOT_WORDS):
        return True
    if suffix.lower() in (".png", ".webp", ".jpg", ".jpeg"):
        if (int(width), int(height)) in _COMMON_SCREEN_SIZES:
            return suffix.lower() in (".png", ".webp")
    return False


def metrics_from_image(
    image: Image.Image,
    *,
    name: str = "",
    suffix: str = "",
    width: int = 0,
    height: int = 0,
    detect_screenshots: bool = True,
) -> QualityMetrics:
    rgb = image.convert("RGB") if image.mode != "RGB" else image
    img_w, img_h = rgb.size
    width = int(width or img_w)
    height = int(height or img_h)
    gray = rgb.convert("L")
    if max(gray.size) > 512:
        ratio = 512.0 / max(gray.size)
        size = (
            max(8, int(round(gray.size[0] * ratio))),
            max(8, int(round(gray.size[1] * ratio))),
        )
        gray = gray.resize(size, Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    brightness = float(arr.mean()) if arr.size else 0.0
    clipped_high = float(np.mean(arr >= 247.0)) if arr.size else 0.0
    if arr.shape[0] >= 3 and arr.shape[1] >= 3:
        lap = (
            -4.0 * arr[1:-1, 1:-1]
            + arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
        )
        blur = float(lap.var())
    else:
        blur = 0.0
    screenshot = bool(
        detect_screenshots and _screenshot_guess(name, suffix, width, height)
    )
    return QualityMetrics(
        width=width,
        height=height,
        blur=blur,
        brightness=brightness,
        clipped_high=clipped_high,
        screenshot=screenshot,
    )


def raw_metrics_for_photo(photo, *, detect_screenshots: bool = True, should_cancel=None) -> QualityMetrics:
    """Сырые метрики качества (кэшируются по cache_key фото)."""
    global _quality_dirty
    cache = _load_cache()
    key = photo.cache_key
    with _QUALITY_LOCK:
        cached = cache.get(key)
    if cached is not None:
        metrics = QualityMetrics.from_dict(cached)
        if detect_screenshots and not metrics.screenshot:
            metrics.screenshot = _screenshot_guess(
                photo.path.name,
                photo.path.suffix,
                metrics.width,
                metrics.height,
            )
        return metrics

    metrics = QualityMetrics()
    if getattr(photo, "is_video", False):
        info = video_lib.probe(photo.path, should_cancel)
        frames = video_lib.load_frames(photo.path, key, 3, should_cancel=should_cancel)
        if frames:
            frame = frames[len(frames) // 2]
            metrics = metrics_from_image(
                frame,
                name=photo.path.name,
                suffix=photo.path.suffix,
                width=info.width or frame.size[0],
                height=info.height or frame.size[1],
                detect_screenshots=False,
            )
        else:
            metrics = QualityMetrics(
                width=info.width,
                height=info.height,
                screenshot=False,
            )
    else:
        try:
            with Image.open(photo.path) as im:
                im = ImageOps.exif_transpose(im)
                if max(im.size) > 1024:
                    ratio = 1024.0 / max(im.size)
                    work = im.resize(
                        (
                            max(1, int(round(im.size[0] * ratio))),
                            max(1, int(round(im.size[1] * ratio))),
                        ),
                        Image.Resampling.BILINEAR,
                    )
                else:
                    work = im.convert("RGB").copy()
                metrics = metrics_from_image(
                    work,
                    name=photo.path.name,
                    suffix=photo.path.suffix,
                    width=im.size[0],
                    height=im.size[1],
                    detect_screenshots=detect_screenshots,
                )
        except (OSError, ValueError):
            metrics = QualityMetrics(
                width=int(getattr(photo, "width", 0) or 0),
                height=int(getattr(photo, "height", 0) or 0),
            )
    with _QUALITY_LOCK:
        cache[key] = metrics.to_dict()
        _quality_dirty = True
    return metrics


def issues_for_metrics(
    metrics: QualityMetrics, thresholds: QualityThresholds
) -> list[str]:
    issues: list[str] = []
    if thresholds.detect_screenshots and metrics.screenshot:
        issues.append("screenshot")
    if metrics.blur > 0.0 and thresholds.blur > 0.0 and metrics.blur < thresholds.blur:
        issues.append("blurry")
    if (
        (metrics.width > 0 or metrics.height > 0)
        and metrics.brightness < thresholds.dark
    ):
        issues.append("dark")
    if metrics.brightness > thresholds.bright and metrics.width > 0:
        issues.append("overexposed")
    elif metrics.clipped_high >= 0.35 and metrics.brightness > 150.0:
        issues.append("overexposed")
    if (
        thresholds.min_side > 0
        and min(metrics.width, metrics.height) > 0
        and min(metrics.width, metrics.height) < thresholds.min_side
    ):
        issues.append("small")
    return issues


def assess_photo(
    photo, thresholds: QualityThresholds, should_cancel=None
) -> QualityAssessment:
    metrics = raw_metrics_for_photo(
        photo, detect_screenshots=thresholds.detect_screenshots, should_cancel=should_cancel
    )
    issues = issues_for_metrics(metrics, thresholds)
    photo.quality_issues = list(issues)
    return QualityAssessment(photo=photo, metrics=metrics, issues=issues)


def assess_photos(
    photos: list,
    thresholds: QualityThresholds,
    progress=None,
    should_cancel=None,
) -> list[QualityAssessment]:
    results: list[QualityAssessment] = []
    total = len(photos)
    for index, photo in enumerate(photos):
        if should_cancel and should_cancel():
            raise InterruptedError("cancelled")
        results.append(assess_photo(photo, thresholds, should_cancel))
        if progress:
            progress(index + 1, total)
    save_quality_cache()
    return results


def scan_quality(
    folder: Path,
    thresholds: QualityThresholds,
    progress=None,
    should_cancel=None,
) -> tuple[list[QualityAssessment], list[str]]:
    from .scan import scan_folder

    photos, errors = scan_folder(folder, include_videos=True, max_video_duration=0,
                                should_cancel=should_cancel)

    def _progress(done: int, total: int) -> None:
        if progress:
            progress(done, total)

    assessments = assess_photos(
        photos,
        thresholds,
        progress=_progress,
        should_cancel=should_cancel,
    )
    flagged = [item for item in assessments if item.issues]
    return flagged, errors
