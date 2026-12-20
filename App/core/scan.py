from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .config import MEDIA_EXTS, VIDEO_EXTS
from .models import Photo
from . import video as video_lib

_EXIF_DATETIME_ORIGINAL = 36867
_EXIF_DATETIME = 306
_EXIF_GPS_IFD = 34853


def _parse_exif_dt(value) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().strip("\x00")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _gps_coord(values, ref) -> float | None:
    try:
        d, m, s = (float(v) for v in values)
    except (TypeError, ValueError):
        return None
    coord = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode("ascii", "ignore")
    if str(ref).upper() in ("S", "W"):
        coord = -coord
    return coord


def _read_exif(path: Path) -> tuple[datetime | None, tuple[float, float] | None, int, int]:
    with Image.open(path) as im:
        width, height = im.size
        try:
            exif = im.getexif()
        except Exception:
            return None, None, width, height

        taken = _parse_exif_dt(
            exif.get(_EXIF_DATETIME_ORIGINAL) or exif.get(_EXIF_DATETIME)
        )
        gps = None
        try:
            gps_ifd = exif.get_ifd(_EXIF_GPS_IFD)
            if gps_ifd:
                lat = _gps_coord(gps_ifd.get(2), gps_ifd.get(1))
                lon = _gps_coord(gps_ifd.get(4), gps_ifd.get(3))
                if lat is not None and lon is not None and (lat, lon) != (0.0, 0.0):
                    gps = (lat, lon)
        except Exception:
            gps = None
    return taken, gps, width, height


def scan_folder(
    folder: Path,
    include_videos: bool = True,
    max_video_duration: int = 180,
    should_cancel=None,
) -> tuple[list[Photo], list[str]]:
    """Читает фото и короткие видео из выбранной папки (без рекурсии)."""
    photos: list[Photo] = []
    errors: list[str] = []

    try:
        entries = sorted(folder.iterdir(), key=lambda p: p.name.lower())
    except OSError as exc:
        return [], [f"Не удалось открыть папку: {exc}"]

    for entry in entries:
        if should_cancel and should_cancel():
            video_lib.save_probe_cache()
            raise InterruptedError("cancelled")
        suffix = entry.suffix.lower()
        if not entry.is_file() or suffix not in MEDIA_EXTS:
            continue
        try:
            stat = entry.stat()
        except OSError as exc:
            errors.append(f"{entry.name}: не удалось прочитать ({exc.__class__.__name__})")
            continue

        if suffix in VIDEO_EXTS:
            if not include_videos:
                continue
            if not video_lib.available():
                errors.append(
                    f"{entry.name}: не найден ffmpeg в Runtime\\ffmpeg"
                )
                continue
            info = video_lib.probe(entry, should_cancel=should_cancel)
            if max_video_duration and info.duration > max_video_duration:
                errors.append(
                    f"{entry.name}: видео длиннее {max_video_duration} с — пропущено"
                )
                continue
            photos.append(
                Photo(
                    path=entry,
                    rel=str(entry.relative_to(folder)),
                    mtime=stat.st_mtime,
                    mtime_ns=stat.st_mtime_ns,
                    size=stat.st_size,
                    taken_at=info.taken_at,
                    gps=info.gps,
                    width=info.width,
                    height=info.height,
                    kind="video",
                    duration=info.duration,
                    has_audio=info.has_audio,
                    rotation=info.rotation,
                )
            )
            continue

        try:
            taken, gps, width, height = _read_exif(entry)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"{entry.name}: не удалось прочитать ({exc.__class__.__name__})")
            continue

        photos.append(
            Photo(
                path=entry,
                rel=str(entry.relative_to(folder)),
                mtime=stat.st_mtime,
                mtime_ns=stat.st_mtime_ns,
                size=stat.st_size,
                taken_at=taken,
                gps=gps,
                width=width,
                height=height,
            )
        )
    video_lib.save_probe_cache()
    return photos, errors
