from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import CACHE_DIR
from .scan import scan_folder
from .sqlite_cache import SqliteJsonStore
from . import video as video_lib

log = logging.getLogger(__name__)

DUPLICATES_CACHE_PATH = CACHE_DIR / "duplicate_hashes_v1.db"
DUPLICATES_LEGACY_CACHE_PATH = CACHE_DIR / "duplicate_hashes_v1.json"
_DUP_LOCK = threading.RLock()
_dup_store: SqliteJsonStore | None = None
_dup_store_path: Path | None = None

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


@dataclass
class FrameSample:
    frame_index: int = 0
    time_sec: float = 0.0
    dhash: int = 0
    brightness: float = 128.0
    color: tuple[float, float, float] = (128.0, 128.0, 128.0)


@dataclass
class DuplicateMatch:
    path: Path
    rel: str
    is_video: bool
    size: int
    width: int
    height: int
    frame_index: int = -1
    frame_time: float = 0.0
    distance: int = 0
    duration: float = 0.0
    cache_key: str = ""
    frame_count: int = 0

    @property
    def pixels(self) -> int:
        return int(self.width) * int(self.height)


@dataclass
class DuplicateGroup:
    kind: str  # exact | similar
    items: list[DuplicateMatch] = field(default_factory=list)
    distance: int = 0


@dataclass
class _FileEntry:
    path: Path
    rel: str
    is_video: bool
    size: int
    width: int
    height: int
    file_hash: str
    samples: list[FrameSample]
    duration: float = 0.0
    cache_key: str = ""

    @property
    def aspect(self) -> float:
        if self.width > 0 and self.height > 0:
            return float(self.width) / float(self.height)
        return 0.0


_COPY_NAME_MARKERS = (
    "copy",
    "копия",
    "дубл",
    "duplicate",
    "(1)",
    "(2)",
    " final",
    "_final",
    "-final",
)


def match_rank(item: DuplicateMatch) -> tuple:
    """Ключ «умного выбора» лучшего файла в группе (чем больше, тем лучше)."""
    lowered = item.rel.lower()
    copy_marker = any(marker in lowered for marker in _COPY_NAME_MARKERS)
    return (
        item.pixels,
        int(item.size),
        0 if not item.is_video else -1,
        0 if copy_marker else 1,
        -len(item.rel),
    )


def choose_best_match(matches: list[DuplicateMatch]) -> int:
    """Индекс лучшего файла для сохранения: разрешение, размер, имя без copy."""
    if not matches:
        return -1
    return max(range(len(matches)), key=lambda index: match_rank(matches[index]))


def _get_store() -> SqliteJsonStore:
    global _dup_store, _dup_store_path
    with _DUP_LOCK:
        target = Path(DUPLICATES_CACHE_PATH)
        if _dup_store is None or _dup_store_path != target:
            legacy = target.with_suffix(".json")
            if not legacy.exists() and DUPLICATES_LEGACY_CACHE_PATH.exists():
                default_target = CACHE_DIR / "duplicate_hashes_v1.db"
                if target == default_target:
                    legacy = DUPLICATES_LEGACY_CACHE_PATH
            _dup_store = SqliteJsonStore(target, legacy)
            _dup_store_path = target
        return _dup_store


def save_duplicates_cache() -> None:
    with _DUP_LOCK:
        if _dup_store is None:
            return
        try:
            _dup_store.save()
        except Exception:
            log.exception("Не удалось сохранить кэш дубликатов")


def image_signature(image: Image.Image) -> tuple[int, float, tuple[float, float, float]]:
    gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | (1 if bit else 0)
    brightness = float(np.asarray(gray, dtype=np.float32).mean())
    rgb = np.asarray(
        image.convert("RGB").resize((9, 8), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    means = rgb.reshape(-1, 3).mean(axis=0)
    color = (float(means[0]), float(means[1]), float(means[2]))
    return int(value), brightness, color


def dhash_image(image: Image.Image) -> int:
    return image_signature(image)[0]


def _sample_distance(a: FrameSample, b: FrameSample) -> int:
    if abs(float(a.brightness) - float(b.brightness)) > 25.0:
        return 64
    if max(
        abs(float(a.color[0]) - float(b.color[0])),
        abs(float(a.color[1]) - float(b.color[1])),
        abs(float(a.color[2]) - float(b.color[2])),
    ) > 45.0:
        return 64
    return _hamming(a.dhash, b.dhash)


def _file_sha256(path: Path, should_cancel=None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _entry_from_photo(photo, status=None, should_cancel=None, hash_file=True) -> _FileEntry:
    store = _get_store()
    key = photo.cache_key
    cached = store.get(key)
    if cached is not None:
        try:
            samples = []
            for item in cached.get("samples", []):
                raw_color = item.get("color")
                if not isinstance(raw_color, (list, tuple)) or len(raw_color) < 3:
                    raw_color = [128.0, 128.0, 128.0]
                samples.append(
                    FrameSample(
                        frame_index=int(item.get("frame", 0)),
                        time_sec=float(item.get("time", 0.0)),
                        dhash=int(str(item["hash"]), 16),
                        brightness=float(item.get("brightness", 128.0)),
                        color=(
                            float(raw_color[0]),
                            float(raw_color[1]),
                            float(raw_color[2]),
                        ),
                    )
                )
            entry = _FileEntry(
                path=photo.path,
                rel=photo.rel,
                is_video=bool(cached.get("is_video", photo.is_video)),
                size=int(cached.get("size", photo.size) or photo.size),
                width=int(cached.get("width", 0) or 0),
                height=int(cached.get("height", 0) or 0),
                file_hash=str(cached.get("file_hash", "")),
                samples=samples,
                duration=float(
                    cached.get("duration", getattr(photo, "duration", 0.0))
                    or 0.0
                ),
                cache_key=str(cached.get("cache_key", "") or key),
            )
            if hash_file and not entry.file_hash:
                entry.file_hash = _file_sha256(photo.path, should_cancel)
                cached["file_hash"] = entry.file_hash
                store.put(key, cached)
            return entry
        except (TypeError, ValueError, KeyError):
            pass

    if status:
        status(f"Отпечатки: {photo.rel}")
    file_hash = ""
    try:
        file_hash = _file_sha256(photo.path, should_cancel) if hash_file else ""
    except InterruptedError:
        raise
    except OSError:
        file_hash = ""
    samples: list[FrameSample] = []
    width = int(getattr(photo, "width", 0) or 0)
    height = int(getattr(photo, "height", 0) or 0)
    is_video = bool(photo.is_video)
    duration = float(getattr(photo, "duration", 0.0) or 0.0)
    if is_video:
        frames = video_lib.load_frames(photo.path, key, 4, should_cancel=should_cancel)
        if duration <= 0:
            try:
                duration = float(video_lib.probe(photo.path).duration)
            except Exception:
                duration = 0.0
        if frames:
            picks = (
                list(range(len(frames)))
                if len(frames) <= 4
                else [
                    int(i)
                    for i in np.linspace(0, len(frames) - 1, 4).round().astype(int)
                ]
            )
            picks = sorted(set(picks))
            for index in picks:
                frame = frames[index]
                if width <= 0 or height <= 0:
                    width, height = frame.size
                time_sec = (
                    duration * (index + 0.5) / len(frames)
                    if duration > 0
                    else 0.0
                )
                signature, brightness, color = image_signature(frame)
                samples.append(
                    FrameSample(
                        frame_index=int(index),
                        time_sec=time_sec,
                        dhash=signature,
                        brightness=brightness,
                        color=color,
                    )
                )
        if width <= 0 or height <= 0:
            try:
                info = video_lib.probe(photo.path)
                width, height = info.width, info.height
            except Exception:
                pass
    else:
        try:
            with Image.open(photo.path) as im:
                im = ImageOps.exif_transpose(im)
                width, height = im.size
                signature, brightness, color = image_signature(im)
                samples.append(
                    FrameSample(
                        frame_index=0,
                        time_sec=0.0,
                        dhash=signature,
                        brightness=brightness,
                        color=color,
                    )
                )
        except (OSError, ValueError):
            samples = []

    entry = _FileEntry(
        path=photo.path,
        rel=photo.rel,
        is_video=is_video,
        size=int(photo.size),
        width=int(width),
        height=int(height),
        file_hash=file_hash,
        samples=samples,
        duration=duration,
        cache_key=key,
    )
    store.put(
        key,
        {
            "file_hash": file_hash,
            "is_video": is_video,
            "size": int(photo.size),
            "width": int(width),
            "height": int(height),
            "duration": round(float(duration), 3),
            "cache_key": key,
            "samples": [
                {
                    "frame": sample.frame_index,
                    "time": round(sample.time_sec, 3),
                    "hash": f"{sample.dhash:016x}",
                    "brightness": round(sample.brightness, 2),
                    "color": [round(float(x), 2) for x in sample.color],
                }
                for sample in samples
            ],
        },
    )
    return entry


def _hamming(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


class _UnionFind:
    def __init__(self, count: int):
        self.parent = list(range(count))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _popcount_u64(array: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(array).astype(np.uint16)
    out = np.zeros(array.shape, dtype=np.uint16)
    value = array.copy()
    for shift in range(0, 64, 8):
        out += _POPCOUNT[((value >> shift) & 0xFF).astype(np.uint8)]
    return out


def _group_entries(
    entries: list[_FileEntry],
    max_distance: int = 6,
    should_cancel=None,
) -> list[DuplicateGroup]:
    if not entries:
        return []
    union = _UnionFind(len(entries))
    video_pairs = {}

    def videos_match(a, b):
        first, second = entries[a], entries[b]
        if not first.is_video or not second.is_video:
            return True
        pair = (min(a, b), max(a, b))
        if pair not in video_pairs:
            same_duration = abs(first.duration - second.duration) <= max(1., .05 * max(first.duration, second.duration))
            count = min(len(first.samples), len(second.samples))
            hits = sum(_sample_distance(x, y) <= max_distance
                       for x, y in zip(first.samples, second.samples))
            video_pairs[pair] = same_duration and count >= 3 and hits >= math.ceil(.75 * count)
        return video_pairs[pair]
    # Точные копии.
    by_hash: dict[str, list[int]] = {}
    for idx, entry in enumerate(entries):
        if entry.file_hash:
            by_hash.setdefault(entry.file_hash, []).append(idx)
    for indices in by_hash.values():
        if len(indices) > 1:
            first = indices[0]
            for other in indices[1:]:
                union.union(first, other)

    # Плоские списки кадров для быстрого сравнения dHash.
    owners: list[int] = []
    sample_indices: list[int] = []
    hashes: list[int] = []
    brightness_values: list[float] = []
    red_values: list[float] = []
    green_values: list[float] = []
    blue_values: list[float] = []
    for owner, entry in enumerate(entries):
        for s_idx, sample in enumerate(entry.samples):
            owners.append(owner)
            sample_indices.append(s_idx)
            hashes.append(sample.dhash)
            brightness_values.append(float(sample.brightness))
            red_values.append(float(sample.color[0]))
            green_values.append(float(sample.color[1]))
            blue_values.append(float(sample.color[2]))
    if hashes:
        arr_hashes = np.asarray(hashes, dtype=np.uint64)
        arr_owners = np.asarray(owners, dtype=np.int32)
        arr_brightness = np.asarray(brightness_values, dtype=np.float32)
        arr_red = np.asarray(red_values, dtype=np.float32)
        arr_green = np.asarray(green_values, dtype=np.float32)
        arr_blue = np.asarray(blue_values, dtype=np.float32)
        arr_aspects = np.asarray([e.aspect for e in entries], dtype=np.float32)
        arr_hashes_file = np.asarray(
            [e.file_hash for e in entries], dtype=object
        )
        count_samples = len(hashes)
        indices_range = np.arange(count_samples, dtype=np.int32)
        for first in range(count_samples):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            owner_a = int(arr_owners[first])
            aspect_a = float(arr_aspects[owner_a])
            if aspect_a <= 0:
                continue
            xor = arr_hashes[first] ^ arr_hashes
            distances = _popcount_u64(xor)
            candidate_mask = (
                (distances <= max_distance)
                & (arr_owners != owner_a)
                & (indices_range > first)
                & (np.abs(arr_brightness - arr_brightness[first]) <= 25.0)
                & (np.abs(arr_red - arr_red[first]) <= 45.0)
                & (np.abs(arr_green - arr_green[first]) <= 45.0)
                & (np.abs(arr_blue - arr_blue[first]) <= 45.0)
            )
            candidates = np.nonzero(candidate_mask)[0]
            for other in candidates:
                owner_b = int(arr_owners[int(other)])
                aspect_b = float(arr_aspects[owner_b])
                if aspect_b <= 0:
                    continue
                if abs(math.log(aspect_a / aspect_b)) > 0.18:
                    continue
                if (
                    arr_hashes_file[owner_a]
                    and arr_hashes_file[owner_a] == arr_hashes_file[owner_b]
                ):
                    # Точные копии уже объединены выше.
                    continue
                if videos_match(owner_a, owner_b):
                    union.union(owner_a, owner_b)

    grouped: dict[int, list[int]] = {}
    for idx in range(len(entries)):
        root = union.find(idx)
        grouped.setdefault(root, []).append(idx)

    groups: list[DuplicateGroup] = []
    for indices in grouped.values():
        if len(indices) < 2:
            continue
        file_hashes = {entries[i].file_hash for i in indices if entries[i].file_hash}
        is_exact = len(file_hashes) == 1 and all(entries[i].file_hash for i in indices)
        if is_exact:
            matches: list[DuplicateMatch] = []
            for idx in indices:
                entry = entries[idx]
                sample = entry.samples[0] if entry.samples else None
                matches.append(
                    DuplicateMatch(
                        path=entry.path,
                        rel=entry.rel,
                        is_video=entry.is_video,
                        size=entry.size,
                        width=entry.width,
                        height=entry.height,
                        frame_index=sample.frame_index if sample else -1,
                        frame_time=sample.time_sec if sample else 0.0,
                        distance=0,
                        duration=entry.duration,
                        cache_key=entry.cache_key,
                        frame_count=len(entry.samples),
                    )
                )
            matches.sort(key=match_rank, reverse=True)
            groups.append(DuplicateGroup(kind="exact", items=matches, distance=0))
            continue

        # Похожие кадры: для каждого файла находим самый близкий его кадр
        # к кадрам других файлов этой группы.
        all_matches: list[DuplicateMatch] = []
        group_min = 64
        for idx in indices:
            entry = entries[idx]
            best_sample = entry.samples[0] if entry.samples else None
            best_distance = 64 if best_sample else 0
            for other_idx in indices:
                if other_idx == idx:
                    continue
                other_entry = entries[other_idx]
                for sample in entry.samples:
                    for other_sample in other_entry.samples:
                        dist = _sample_distance(sample, other_sample)
                        if dist < best_distance:
                            best_distance = dist
                            best_sample = sample
                        if dist < group_min:
                            group_min = dist
            all_matches.append(
                DuplicateMatch(
                    path=entry.path,
                    rel=entry.rel,
                    is_video=entry.is_video,
                    size=entry.size,
                    width=entry.width,
                    height=entry.height,
                    frame_index=best_sample.frame_index if best_sample else -1,
                    frame_time=best_sample.time_sec if best_sample else 0.0,
                    distance=min(best_distance, 64),
                    duration=entry.duration,
                    cache_key=entry.cache_key,
                    frame_count=len(entry.samples),
                )
            )
        all_matches.sort(key=match_rank, reverse=True)
        groups.append(
            DuplicateGroup(
                kind="similar",
                items=all_matches,
                distance=group_min if group_min < 64 else max_distance,
            )
        )

    groups.sort(
        key=lambda group: (
            0 if group.kind == "exact" else 1,
            -len(group.items),
            group.items[0].rel.lower() if group.items else "",
        )
    )
    return groups


def _ensure_entries(
    photos: list,
    *,
    progress=None,
    status=None,
    should_cancel=None,
) -> list[_FileEntry]:
    total = len(photos)
    entries: list[_FileEntry] = []
    sizes = Counter(photo.size for photo in photos)
    for index, photo in enumerate(photos):
        if should_cancel and should_cancel():
            raise InterruptedError("cancelled")
        if status:
            status(f"Отпечатки: {index + 1} / {total} — {photo.rel}")
        entries.append(_entry_from_photo(photo, status=None, should_cancel=should_cancel,
                                         hash_file=sizes[photo.size] > 1))
        if progress:
            progress(index + 1, total)
    save_duplicates_cache()
    return entries


def find_duplicates_for_photos(
    photos: list,
    max_distance: int = 6,
    *,
    progress=None,
    status=None,
    should_cancel=None,
) -> list[DuplicateGroup]:
    """То же, что find_duplicates, но по уже прочитанным файлам папки."""
    max_distance = max(0, min(24, int(max_distance)))
    entries = _ensure_entries(
        photos, progress=progress, status=status, should_cancel=should_cancel
    )
    return _group_entries(entries, max_distance, should_cancel)


def find_duplicates(
    folder: Path,
    max_distance: int = 6,
    *,
    progress=None,
    status=None,
    should_cancel=None,
    include_videos: bool = True,
) -> tuple[list[DuplicateGroup], list[str]]:
    """Найти точные копии файлов и почти одинаковые кадры.

    Точные копии определяются по SHA-256, похожие кадры — по dHash (64 бита).
    Для видео берутся 4 равномерно извлечённых кадра, поэтому похожесть
    считается по кадрам, а не только по целым файлам.
    """
    max_distance = max(0, min(24, int(max_distance)))
    photos, errors = scan_folder(
        folder, include_videos=include_videos, max_video_duration=0,
        should_cancel=should_cancel,
    )
    entries = _ensure_entries(
        photos, progress=progress, status=status, should_cancel=should_cancel
    )
    return _group_entries(entries, max_distance, should_cancel), errors


def plan_duplicate_photos(groups, photos) -> tuple[list[int], dict[int, dict]]:
    """Определяет, какие файлы считать дубликатами, а какие оставить.

    Возвращает (индексы дубликатов, {индекс: сведения о дубликате}).
    Лучший файл группы остаётся в обычной раскладке, остальные скрываются
    в отдельную папку «Дубликаты».
    """
    import os

    def norm(value) -> str:
        try:
            return os.path.normcase(os.path.abspath(str(value)))
        except (OSError, ValueError):
            return str(value).lower()

    by_path: dict[str, int] = {}
    by_rel: dict[str, int] = {}
    for index, photo in enumerate(photos):
        by_path[norm(photo.path)] = index
        by_rel.setdefault(str(photo.rel).replace("\\", "/").lower(), index)

    duplicates: set[int] = set()
    info: dict[int, dict] = {}
    for photo in photos:
        photo.duplicate_of = ""
        photo.duplicate_kind = ""
        photo.duplicate_distance = 0
    for group in groups:
        if group.kind != "exact":
            continue
        if len(group.items) < 2:
            continue
        best_index = choose_best_match(group.items)
        if best_index < 0:
            continue
        keeper = group.items[best_index]
        keeper_photo = by_path.get(norm(keeper.path))
        if keeper_photo is None:
            keeper_photo = by_rel.get(
                str(keeper.rel).replace("\\", "/").lower()
            )
        for index, item in enumerate(group.items):
            if index == best_index:
                continue
            photo_index = by_path.get(norm(item.path))
            if photo_index is None:
                photo_index = by_rel.get(
                    str(item.rel).replace("\\", "/").lower()
                )
            if photo_index is None or photo_index == keeper_photo:
                continue
            duplicates.add(int(photo_index))
            info[int(photo_index)] = {
                "keeper": str(keeper.rel),
                "kind": str(group.kind),
                "distance": int(item.distance),
            }
    for index, entry in info.items():
        photos[index].duplicate_of = str(entry.get("keeper", ""))
        photos[index].duplicate_kind = str(entry.get("kind", ""))
        photos[index].duplicate_distance = int(entry.get("distance", 0) or 0)
    return sorted(duplicates), info
