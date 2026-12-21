from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QPoint,
    QRunnable,
    QRect,
    QThreadPool,
    Qt,
    Signal,
)
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap, QPolygon

from core import video as video_lib
from core.file_identity import stat_key

_cache: "OrderedDict[tuple, QPixmap]" = OrderedDict()
_CACHE_LIMIT = 256
_async_cache: "OrderedDict[tuple, bytes]" = OrderedDict()
_ASYNC_CACHE_LIMIT = 512
_ASYNC_CACHE_MAX_BYTES = 32 * 1024 * 1024
_async_cache_bytes = 0
log = logging.getLogger(__name__)


def _pil_to_pixmap(image: Image.Image) -> QPixmap:
    buffer = BytesIO()
    image.save(buffer, "PNG")
    pixmap = QPixmap()
    pixmap.loadFromData(buffer.getvalue())
    return pixmap


def _decorate_video(pixmap: QPixmap, size: int, duration: float) -> QPixmap:
    if pixmap.isNull():
        return pixmap
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    radius = max(9, size * 0.17)
    center = pixmap.rect().center()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(0, 0, 0, 150))
    painter.drawEllipse(center, int(radius), int(radius))
    painter.setBrush(QColor(255, 255, 255, 235))
    triangle = QPolygon(
        [
            center + QPoint(int(-radius * 0.32), int(-radius * 0.48)),
            center + QPoint(int(-radius * 0.32), int(radius * 0.48)),
            center + QPoint(int(radius * 0.55), 0),
        ]
    )
    painter.drawPolygon(triangle)
    if duration > 0 and size >= 52:
        text = video_lib.format_duration(duration)
        font = QFont("Segoe UI", max(7, int(size * 0.12)))
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 8
        height = metrics.height() + 2
        box = QRect(
            pixmap.width() - width - 3,
            pixmap.height() - height - 3,
            width,
            height,
        )
        painter.setBrush(QColor(0, 0, 0, 165))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(box, 3, 3)
        painter.setPen(QColor(255, 255, 255, 240))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
    painter.end()
    return pixmap


def decorate_video_pixmap(
    pixmap: QPixmap, size: int, duration: float = 0.0
) -> QPixmap:
    """Добавляет значок воспроизведения и длительность к превью видео."""
    return _decorate_video(pixmap, size, duration)


def placeholder_pixmap(size: int) -> QPixmap:
    """Заглушка на время фоновой загрузки миниатюры."""
    size = max(8, int(size))
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor("#20242c"))
    return pixmap


def render_thumbnail_png(
    path: Path,
    size: int,
    is_video: bool = False,
    duration: float = 0.0,
    cache_key: str = "",
) -> bytes:
    """Фоновая загрузка миниатюры: возвращает PNG-байты (без QPixmap)."""
    size = max(16, int(size))
    try:
        if is_video:
            image = video_lib.thumbnail_image(
                Path(path), cache_key or str(path), size
            )
            if image is None:
                return b""
            if image.mode != "RGB":
                image = image.convert("RGB")
        else:
            with Image.open(path) as im:
                try:
                    im.draft("RGB", (size * 2, size * 2))
                except Exception:
                    pass
                image = ImageOps.exif_transpose(im).convert("RGB")
                image.thumbnail((size, size), Image.Resampling.BILINEAR)
        buffer = BytesIO()
        image.save(buffer, "PNG")
        return buffer.getvalue()
    except (OSError, ValueError):
        return b""


class _ThumbSignals(QObject):
    done = Signal(int, object, bytes)


class _ThumbTask(QRunnable):
    def __init__(
        self,
        key: tuple,
        path: Path,
        size: int,
        is_video: bool,
        duration: float,
        cache_key: str,
        signals: _ThumbSignals,
        generation: int,
        cancelled: threading.Event,
    ):
        super().__init__()
        self.key = key
        self.path = Path(path)
        self.size = int(size)
        self.is_video = bool(is_video)
        self.duration = float(duration or 0.0)
        self.cache_key = str(cache_key or "")
        self.signals = signals
        self.generation = generation
        self.cancelled = cancelled

    def run(self) -> None:
        if self.cancelled.is_set():
            return
        try:
            data = render_thumbnail_png(
                self.path,
                self.size,
                is_video=self.is_video,
                duration=self.duration,
                cache_key=self.cache_key,
            )
        except Exception:
            log.exception("Не удалось загрузить миниатюру %s", self.path)
            data = b""
        try:
            if not self.cancelled.is_set():
                self.signals.done.emit(self.generation, self.key, data)
        except RuntimeError:
            pass


class AsyncThumbnailLoader(QObject):
    """Фоновая загрузка миниатюр для предпросмотра без зависания окна."""

    ready = Signal(object, bytes)

    def __init__(self, parent=None, max_threads: int = 2):
        super().__init__(parent)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, int(max_threads)))
        self._signals = _ThumbSignals(self)
        self._signals.done.connect(self._on_done)
        self._lock = threading.Lock()
        self._pending: set[tuple] = set()
        self._failed: "OrderedDict[tuple, None]" = OrderedDict()
        self._generation = 0
        self._cancelled = threading.Event()

    @staticmethod
    def key(
        path: Path,
        size: int,
        is_video: bool = False,
        duration: float = 0.0,
    ) -> tuple:
        try:
            identity = stat_key(path)
        except OSError:
            identity = "missing"
        return (
            str(path),
            int(size),
            bool(is_video),
            round(float(duration or 0.0), 1),
            identity,
        )

    def cached(self, key: tuple) -> bytes:
        with self._lock:
            data = _async_cache.get(key)
            if data is not None:
                _async_cache.move_to_end(key)
                return data
            return b""

    def failed(self, key: tuple) -> bool:
        with self._lock:
            return key in self._failed

    def request(
        self,
        key: tuple,
        path: Path,
        size: int,
        is_video: bool = False,
        duration: float = 0.0,
        cache_key: str = "",
    ) -> bytes:
        """Возвращает готовые байты PNG или запускает фоновую загрузку."""
        data = self.cached(key)
        if data:
            return data
        with self._lock:
            if key in self._pending or key in self._failed:
                return b""
            self._pending.add(key)
        self._pool.start(
            _ThumbTask(
                key,
                path,
                size,
                is_video,
                duration,
                cache_key,
                self._signals,
                self._generation,
                self._cancelled,
            )
        )
        return b""

    def _on_done(self, generation: int, key: tuple, data: bytes) -> None:
        global _async_cache_bytes
        if generation != self._generation:
            return
        with self._lock:
            self._pending.discard(key)
            if data:
                _async_cache_bytes -= len(_async_cache.pop(key, b""))
                _async_cache[key] = bytes(data)
                _async_cache_bytes += len(data)
                _async_cache.move_to_end(key)
                while (len(_async_cache) > _ASYNC_CACHE_LIMIT
                       or _async_cache_bytes > _ASYNC_CACHE_MAX_BYTES):
                    _, evicted = _async_cache.popitem(last=False)
                    _async_cache_bytes -= len(evicted)
            else:
                self._failed[key] = None
                while len(self._failed) > _ASYNC_CACHE_LIMIT:
                    self._failed.popitem(last=False)
        self.ready.emit(key, bytes(data or b""))

    def clear_pending(self) -> None:
        """Drop obsolete queued work; running requests cannot update a new view."""
        self._cancelled.set()
        self._generation += 1
        self._cancelled = threading.Event()
        self._pool.clear()
        with self._lock:
            self._pending.clear()

    def clear_cache(self) -> None:
        global _async_cache_bytes
        with self._lock:
            _async_cache.clear()
            _async_cache_bytes = 0
            self._failed.clear()


def thumbnail(
    path: Path,
    size: int = 64,
    is_video: bool = False,
    duration: float = 0.0,
    cache_key: str = "",
) -> QPixmap:
    key = AsyncThumbnailLoader.key(path, size, is_video, duration)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    try:
        if is_video:
            image = video_lib.thumbnail_image(path, cache_key or str(path), size)
            if image is None:
                pixmap = QPixmap()
            else:
                pixmap = _pil_to_pixmap(image)
                pixmap = _decorate_video(pixmap, size, duration)
        else:
            with Image.open(path) as im:
                try:
                    im.draft("RGB", (size * 2, size * 2))
                except Exception:
                    pass
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((size, size), Image.Resampling.BILINEAR)
                pixmap = _pil_to_pixmap(im)
    except (OSError, ValueError):
        pixmap = QPixmap()
    _cache[key] = pixmap
    while len(_cache) > _CACHE_LIMIT:
        _cache.popitem(last=False)
    return pixmap


def frame_thumbnail(
    path: Path,
    cache_key: str,
    frame_index: int,
    frame_count: int,
    size: int = 72,
    duration: float = 0.0,
) -> QPixmap:
    """Миниатюра конкретного кадра видео для окна дубликатов."""
    if cache_key and frame_index >= 0:
        try:
            need = max(4, min(24, int(frame_count or 4), frame_index + 1))
            frames = video_lib.load_frames(Path(path), cache_key, need)
            if 0 <= frame_index < len(frames):
                image = frames[frame_index].copy()
                image.thumbnail((size * 2, size * 2), Image.Resampling.BILINEAR)
                pixmap = _pil_to_pixmap(image)
                return _decorate_video(pixmap, size, duration)
        except Exception:
            pass
    return thumbnail(
        Path(path),
        size,
        is_video=True,
        duration=duration,
        cache_key=cache_key,
    )


def drop_prefix(prefix: str) -> None:
    for key in [k for k in _cache if k[0].startswith(prefix)]:
        _cache.pop(key, None)
