from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .config import BASE_DIR, CACHE_DIR, TEMP_DIR
from .file_identity import stat_key
from .processes import run_cancellable

log = logging.getLogger(__name__)

FRAME_MAX_SIDE = 512
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
AUTO_FRAMES_MIN = 8
AUTO_FRAMES_MAX = 24
AUTO_FRAMES_STEP_SECONDS = 10


def auto_frame_count(
    duration: float,
    min_frames: int = AUTO_FRAMES_MIN,
    max_frames: int = AUTO_FRAMES_MAX,
) -> int:
    """Сколько кадров извлечь из клипа данной длины.

    До 10 секунд — 8 кадров, далее +1 кадр за каждые полные 10 секунд,
    но не больше 24. Для неизвестной длины — минимум.
    """
    low = max(3, int(min_frames))
    high = max(low, int(max_frames))
    try:
        value = float(duration or 0.0)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0.0:
        return low
    frames = low + int(value // AUTO_FRAMES_STEP_SECONDS)
    return max(low, min(high, frames))

_ISO6709 = re.compile(
    r"([+-]\d{1,3}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)"
)


def _tool(name: str) -> str:
    local = BASE_DIR / "Runtime" / "ffmpeg" / f"{name}.exe"
    if local.exists():
        return str(local)
    return shutil.which(name) or ""


def ffmpeg_path() -> str:
    return _tool("ffmpeg")


def ffprobe_path() -> str:
    return _tool("ffprobe")


def available() -> bool:
    return bool(ffmpeg_path())


@dataclass
class VideoInfo:
    duration: float = 0.0
    width: int = 0
    height: int = 0
    rotation: int = 0
    taken_at: datetime | None = None
    gps: tuple[float, float] | None = None
    has_audio: bool = False


def _parse_creation(value: str | None) -> datetime | None:
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is not None:
        # EXIF-время у фото локальное; приводим время видео к локальному.
        parsed = parsed.astimezone().replace(tzinfo=None)
    return parsed


def parse_iso6709(value: str | None) -> tuple[float, float] | None:
    if not value:
        return None
    match = _ISO6709.search(str(value))
    if not match:
        return None
    try:
        lat = float(match.group(1))
        lon = float(match.group(2))
    except ValueError:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if lat == 0.0 and lon == 0.0:
        return None
    return lat, lon


def _normalize_rotation(value) -> int:
    try:
        angle = int(round(float(value)))
    except (TypeError, ValueError):
        return 0
    angle %= 360
    if angle in (90, 180, 270):
        return angle
    return 0


_PROBE_CACHE_PATH = CACHE_DIR / "video_probe.json"
_PROBE_LOCK = threading.RLock()
_probe_cache: dict[str, dict] | None = None
_probe_dirty = False


def _load_probe_cache() -> dict[str, dict]:
    global _probe_cache
    if _probe_cache is None:
        try:
            data = json.loads(_PROBE_CACHE_PATH.read_text(encoding="utf-8"))
            _probe_cache = {
                str(k): dict(v) for k, v in data.items() if isinstance(v, dict)
            }
        except (OSError, ValueError, TypeError):
            _probe_cache = {}
    return _probe_cache


def save_probe_cache() -> None:
    """Сохраняет кэш метаданных видео (вызывается после чтения папки)."""
    global _probe_dirty
    with _PROBE_LOCK:
        if not _probe_dirty:
            return
        cache = _load_probe_cache()
        try:
            _PROBE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = _PROBE_CACHE_PATH.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8"
            )
            tmp.replace(_PROBE_CACHE_PATH)
            _probe_dirty = False
        except OSError:
            pass


def _info_to_dict(info: VideoInfo) -> dict:
    return {
        "duration": info.duration,
        "width": info.width,
        "height": info.height,
        "rotation": info.rotation,
        "taken_at": info.taken_at.isoformat() if info.taken_at else "",
        "gps": list(info.gps) if info.gps else None,
        "has_audio": bool(info.has_audio),
    }


def _info_from_dict(data: dict) -> VideoInfo | None:
    try:
        taken = _parse_creation(data.get("taken_at") or "")
        gps_raw = data.get("gps")
        gps = None
        if isinstance(gps_raw, (list, tuple)) and len(gps_raw) == 2:
            gps = (float(gps_raw[0]), float(gps_raw[1]))
        return VideoInfo(
            duration=float(data.get("duration", 0.0) or 0.0),
            width=int(data.get("width", 0) or 0),
            height=int(data.get("height", 0) or 0),
            rotation=_normalize_rotation(data.get("rotation", 0)),
            taken_at=taken,
            gps=gps,
            has_audio=bool(data.get("has_audio", False)),
        )
    except (TypeError, ValueError):
        return None


def probe(path: Path, should_cancel=None) -> VideoInfo:
    """Читает метаданные видео с кэшем по пути, mtime и размеру."""
    global _probe_dirty
    key = ""
    try:
        stat = path.stat()
        key = stat_key(path)
    except OSError:
        pass
    if key:
        with _PROBE_LOCK:
            cache = _load_probe_cache()
            entry = cache.get(key)
            if entry is not None:
                info = _info_from_dict(entry)
                if info is not None:
                    return info
    info = _probe_uncached(path, should_cancel)
    if key:
        with _PROBE_LOCK:
            cache = _load_probe_cache()
            cache[key] = _info_to_dict(info)
            _probe_dirty = True
    return info


def _probe_uncached(path: Path, should_cancel=None) -> VideoInfo:
    """Читает длительность, размер, поворот, время и GPS из MP4/MOV."""
    tool = ffprobe_path()
    info = VideoInfo()
    if not tool:
        return info
    command = [
        tool,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    try:
        completed = run_cancellable(
            command,
            timeout=30,
            should_cancel=should_cancel,
            creationflags=CREATE_NO_WINDOW,
        )
        payload = json.loads(completed.stdout.decode("utf-8", "replace") or "{}")
    except InterruptedError:
        raise
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        log.warning("ffprobe не смог прочитать %s: %s", path.name, exc)
        return info

    streams = payload.get("streams") or []
    video = next(
        (s for s in streams if s.get("codec_type") == "video"), {}
    )
    fmt = payload.get("format") or {}
    info.has_audio = any(s.get("codec_type") == "audio" for s in streams)

    for raw in (video.get("duration"), fmt.get("duration")):
        try:
            info.duration = max(0.0, float(raw))
        except (TypeError, ValueError):
            continue
        if info.duration:
            break

    try:
        info.width = int(video.get("width") or 0)
        info.height = int(video.get("height") or 0)
    except (TypeError, ValueError):
        info.width = info.height = 0

    rotation = (video.get("tags") or {}).get("rotate")
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            rotation = side.get("rotation")
            break
    info.rotation = _normalize_rotation(rotation)
    if info.rotation in (90, 270):
        info.width, info.height = info.height, info.width

    tags = {}
    tags.update(fmt.get("tags") or {})
    tags.update(video.get("tags") or {})
    lowered = {str(k).lower(): v for k, v in tags.items()}

    info.taken_at = _parse_creation(
        lowered.get("com.apple.quicktime.creationdate")
        or lowered.get("creation_time")
    )
    info.gps = parse_iso6709(
        lowered.get("com.apple.quicktime.location.iso6709")
        or lowered.get("location")
    )
    return info


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    minutes, sec = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes}:{sec:02d}"


FRAMES_CACHE_DIR = CACHE_DIR / "frames"
FRAMES_CACHE_MAX_BYTES = 512 * 1024 * 1024
_FRAME_LOCKS: dict[str, threading.RLock] = {}
_FRAME_LOCKS_GUARD = threading.Lock()


def _frame_lock(key: str) -> threading.RLock:
    with _FRAME_LOCKS_GUARD:
        lock = _FRAME_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FRAME_LOCKS[key] = lock
        return lock


def _frames_dir(key: str) -> Path:
    return FRAMES_CACHE_DIR / key


def _prune_frame_cache(keep_key: str = "") -> None:
    """Ограничивает размер кэша кадров, удаляя самые старые видео."""
    try:
        if not FRAMES_CACHE_DIR.exists():
            return
        folders = [p for p in FRAMES_CACHE_DIR.iterdir() if p.is_dir()]
        if len(folders) < 8:
            return
        sizes: list[tuple[float, int, Path]] = []
        total = 0
        for path in folders:
            folder_size = 0
            newest = 0.0
            try:
                for child in path.iterdir():
                    try:
                        stat = child.stat()
                    except OSError:
                        continue
                    folder_size += int(stat.st_size)
                    newest = max(newest, float(stat.st_mtime))
            except OSError:
                continue
            total += folder_size
            sizes.append((newest, folder_size, path))
        if total <= FRAMES_CACHE_MAX_BYTES:
            return
        target = int(FRAMES_CACHE_MAX_BYTES * 0.8)
        for _newest, folder_size, path in sorted(sizes):
            if total <= target:
                break
            if path.name == keep_key:
                continue
            try:
                shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue
            total -= folder_size
    except OSError:
        pass


def _meta_path(key: str) -> Path:
    return _frames_dir(key) / "meta.json"


_META_LOCK = threading.RLock()


def read_meta(key: str) -> dict:
    with _META_LOCK:
        try:
            data = json.loads(_meta_path(key).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if "motion" not in data:
            motion = _cached_motion(key)
            if motion:
                data["motion"] = motion
        return data


def write_meta(key: str, **values) -> None:
    with _META_LOCK:
        data = read_meta(key)
        data.update(values)
        try:
            _meta_path(key).parent.mkdir(parents=True, exist_ok=True)
            tmp = _meta_path(key).with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(_meta_path(key))
        except OSError:
            pass
        if values.get("motion"):
            _store_motion(key, str(values["motion"]))


_PERSIST_META = CACHE_DIR / "video_meta.json"


def _cached_motion(key: str) -> str:
    try:
        data = json.loads(_PERSIST_META.read_text(encoding="utf-8"))
        return str(data.get(key, ""))
    except (OSError, ValueError):
        return ""


def _store_motion(key: str, motion: str) -> None:
    with _META_LOCK:
        try:
            if _PERSIST_META.exists():
                data = json.loads(_PERSIST_META.read_text(encoding="utf-8"))
            else:
                data = {}
        except (OSError, ValueError):
            data = {}
        data[key] = motion
        try:
            _PERSIST_META.parent.mkdir(parents=True, exist_ok=True)
            tmp = _PERSIST_META.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(_PERSIST_META)
        except OSError:
            pass


def _split_mjpeg(data: bytes) -> list[bytes]:
    frames: list[bytes] = []
    start = data.find(b"\xff\xd8")
    while start >= 0:
        end = data.find(b"\xff\xd9", start + 2)
        if end < 0:
            break
        frames.append(data[start : end + 2])
        start = data.find(b"\xff\xd8", end + 2)
    return frames


def _extract(
    path: Path, key: str, count: int, duration: float | None = None, should_cancel=None
) -> list[Image.Image]:
    tool = ffmpeg_path()
    if not tool:
        return []
    if duration is None:
        duration = probe(path, should_cancel).duration
    fps = count / max(duration, 0.2) if duration else 1.0
    fps = min(max(fps, 0.05), 30.0)
    command = [
        tool,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-vf",
        (
            f"fps={fps:.6f},"
            f"scale={FRAME_MAX_SIDE}:{FRAME_MAX_SIDE}:"
            "force_original_aspect_ratio=decrease"
        ),
        "-frames:v",
        str(count),
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-q:v",
        "3",
        "-",
    ]
    try:
        completed = run_cancellable(
            command,
            timeout=max(45, int(duration * 2) + 45),
            should_cancel=should_cancel,
            creationflags=CREATE_NO_WINDOW,
        )
    except InterruptedError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("ffmpeg не смог извлечь кадры из %s: %s", path.name, exc)
        return []

    images: list[Image.Image] = []
    for blob in _split_mjpeg(completed.stdout):
        try:
            with Image.open(BytesIO(blob)) as im:
                images.append(im.convert("RGB").copy())
        except OSError:
            continue
    if not images:
        log.warning(
            "ffmpeg не вернул кадры для %s: %s",
            path.name,
            completed.stderr.decode("utf-8", "replace")[:300],
        )
    return images


@contextmanager
def _cancellable_lock(lock, should_cancel):
    while not lock.acquire(timeout=.2):
        if should_cancel and should_cancel():
            raise InterruptedError("cancelled")
    try:
        if should_cancel and should_cancel():
            raise InterruptedError("cancelled")
        yield
    finally:
        lock.release()


def load_frames(
    path: Path, key: str, count: int = 7, refresh: bool = False, should_cancel=None
) -> list[Image.Image]:
    """Возвращает кадры клипа, один раз извлекая их в Config/cache/frames.

    Кадры сохраняются в постоянном кэше и переиспользуются всеми этапами:
    эмбеддингами, действиями, NSFW, цветом, текстом, VLM и миниатюрами.
    При первом обращении извлекается сразу полный набор (8–24 кадра по
    длине клипа, как в auto_frame_count), поэтому повторные вызовы с
    другим числом кадров не запускают ffmpeg заново. При изменении файла
    (mtime/размер) кэш автоматически пересчитывается.
    """
    count = max(3, min(24, int(count)))
    directory = _frames_dir(key)
    lock = _frame_lock(key)
    with _cancellable_lock(lock, should_cancel):
        meta = read_meta(key)
        try:
            stat = path.stat()
        except OSError:
            return []
        duration_value = meta.get("duration")
        if duration_value is None:
            try:
                duration_value = float(probe(path, should_cancel).duration or 0.0)
            except InterruptedError:
                raise
            except Exception:
                duration_value = 0.0
        try:
            canonical = auto_frame_count(float(duration_value or 0.0))
        except (TypeError, ValueError):
            canonical = 8
        target = max(count, canonical)
        target = max(3, min(24, int(target)))
        cached = (
            sorted(directory.glob("frame_*.jpg"))
            if directory.exists()
            else []
        )
        fresh = (
            not refresh
            and cached
            and int(meta.get("mtime_ns", -1)) == stat.st_mtime_ns
            and int(meta.get("size", -1)) == int(stat.st_size)
            and int(meta.get("count", 0)) >= target
        )
        if fresh:
            images = []
            for frame in cached:
                if should_cancel and should_cancel():
                    raise InterruptedError("cancelled")
                try:
                    with Image.open(frame) as im:
                        images.append(im.convert("RGB").copy())
                except OSError:
                    continue
            if images:
                return images

        images = _extract(path, key, target, should_cancel=should_cancel)
        if not images:
            return []
        try:
            if directory.exists():
                shutil.rmtree(directory)
            directory.mkdir(parents=True, exist_ok=True)
            for index, image in enumerate(images):
                image.save(directory / f"frame_{index:02d}.jpg", quality=90)
            write_meta(
                key,
                mtime_ns=stat.st_mtime_ns,
                size=int(stat.st_size),
                count=len(images),
                duration=float(duration_value or 0.0),
                motion=motion_label(images),
            )
        except OSError:
            pass
        _prune_frame_cache(keep_key=key)
        return images


def save_vectors(key: str, vectors: np.ndarray, recognition=None, model_tag="") -> None:
    try:
        directory = _frames_dir(key)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {"v": vectors, "model_tag": np.array(model_tag)}
        if recognition is not None:
            payload["recognition"] = recognition
        np.savez_compressed(directory / "vectors.npz", **payload)
    except OSError:
        pass


def load_vectors(key: str, recognition=False, model_tag="") -> np.ndarray | None:
    path = _frames_dir(key) / "vectors.npz"
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            if model_tag and ("model_tag" not in data or str(data["model_tag"].item()) != model_tag):
                return None
            return np.asarray(data["recognition" if recognition else "v"], dtype=np.float32)
    except (OSError, ValueError, KeyError):
        return None


def _small_gray(image: Image.Image) -> np.ndarray:
    return np.asarray(
        image.convert("L").resize((32, 32), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )


def motion_label(frames: list[Image.Image]) -> str:
    if len(frames) < 2:
        return ""
    small = [_small_gray(frame) for frame in frames]
    diffs = [
        float(np.abs(small[i] - small[i - 1]).mean())
        for i in range(1, len(small))
    ]
    value = float(np.mean(diffs)) if diffs else 0.0
    if value < 4:
        return "статичное"
    if value < 14:
        return "спокойное"
    if value < 26:
        return "с рук"
    return "активное"


def select_stable_frames(
    frames: list[Image.Image], limit: int = 7
) -> list[Image.Image]:
    """Берёт кадры из доминирующей сцены, пропуская монтажные склейки."""
    limit = max(3, int(limit))
    if len(frames) < 3:
        return list(frames)
    small = [_small_gray(frame) for frame in frames]
    cuts = []
    for index in range(1, len(small)):
        diff = float(np.abs(small[index] - small[index - 1]).mean())
        if diff > 30:
            cuts.append(index)

    segments: list[list[int]] = []
    start = 0
    for cut in cuts:
        segments.append(list(range(start, cut)))
        start = cut
    segments.append(list(range(start, len(frames))))
    segments = [segment for segment in segments if segment]

    pool = max(segments, key=len) if segments else list(range(len(frames)))
    if len(pool) < max(3, limit // 2):
        pool = list(range(len(frames)))
    if len(pool) <= limit:
        return [frames[i] for i in pool]
    picks = np.linspace(0, len(pool) - 1, limit).round().astype(int).tolist()
    return [frames[pool[i]] for i in picks]


def best_frame_index(frames: list[Image.Image], vectors: np.ndarray | None) -> int:
    if not frames:
        return 0
    if vectors is None or len(vectors) != len(frames):
        return len(frames) // 2
    mean = vectors.mean(axis=0)
    norm = float(np.linalg.norm(mean)) or 1.0
    sims = vectors @ (mean / norm)
    return int(np.argmax(sims))


def thumbnail_image(path: Path, key: str, size: int) -> Image.Image | None:
    frames = load_frames(path, key, 3)
    if not frames:
        return None
    meta = read_meta(key)
    index = int(meta.get("best", len(frames) // 2))
    index = max(0, min(index, len(frames) - 1))
    image = frames[index].copy()
    image.thumbnail((size * 2, size * 2), Image.Resampling.BILINEAR)
    return image
