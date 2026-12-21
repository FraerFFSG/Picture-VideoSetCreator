from __future__ import annotations

import logging
import os
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
)

from core.video import format_duration
from ui.thumbnails import AsyncThumbnailLoader

log = logging.getLogger(__name__)


class _ImageView(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 320)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(
            "background:#101217;border:1px solid #2b303a;border-radius:8px;"
        )

    def set_source(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        if self._source.isNull():
            self.clear()
            self.setText("Не удалось показать изображение")
            return
        self._rescale()

    def clear_source(self) -> None:
        self._source = QPixmap()
        self.clear()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source.isNull():
            return
        target = self.size()
        if target.width() <= 4 or target.height() <= 4:
            return
        self.setPixmap(
            self._source.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class LightboxDialog(QDialog):
    """Крупный просмотр файлов сета: стрелки, пробел, видео."""

    def __init__(self, parent, photos: list, indices: list[int], start: int = 0):
        super().__init__(parent)
        self.photos = photos
        self.indices = [int(i) for i in indices if 0 <= int(i) < len(photos)]
        self.pos = max(0, min(len(self.indices) - 1, int(start)))
        self.player = None
        self.audio = None
        self.video_widget = None
        self._player_checked = False
        self._image_key = None
        self._image_loader = AsyncThumbnailLoader(self, max_threads=1)
        self._image_loader.ready.connect(self._on_image_ready)
        self.setWindowTitle("Просмотр сета")
        self.resize(1000, 740)
        self.setMinimumSize(720, 520)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        self.title_label = QLabel("")
        self.title_label.setTextFormat(Qt.TextFormat.PlainText)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title_label.setObjectName("pageTitle")
        layout.addWidget(self.title_label)
        self.details_label = QLabel("")
        self.details_label.setObjectName("hint")
        self.details_label.setWordWrap(True)
        layout.addWidget(self.details_label)

        self.stack = QStackedWidget()
        self.image_view = _ImageView()
        self.stack.addWidget(self.image_view)
        self.video_fallback = QLabel("")
        self.video_fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_fallback.setStyleSheet(
            "background:#101217;border:1px solid #2b303a;border-radius:8px;"
        )
        self.stack.addWidget(self.video_fallback)
        layout.addWidget(self.stack, 1)

        controls = QHBoxLayout()
        self.btn_prev = QPushButton("← Предыдущее")
        self.btn_prev.clicked.connect(lambda: self._go(-1))
        self.counter_label = QLabel("")
        self.counter_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.counter_label.setMinimumWidth(100)
        self.btn_next = QPushButton("Следующее →")
        self.btn_next.clicked.connect(lambda: self._go(1))
        self.play_btn = QPushButton("Пауза")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_playback)
        self.open_btn = QPushButton("Открыть во внешнем")
        self.open_btn.clicked.connect(self._open_external)
        self.close_btn = QPushButton("Закрыть (Esc)")
        self.close_btn.clicked.connect(self.accept)
        controls.addWidget(self.btn_prev)
        controls.addWidget(self.counter_label, 1)
        controls.addWidget(self.btn_next)
        controls.addSpacing(16)
        controls.addWidget(self.play_btn)
        controls.addWidget(self.open_btn)
        controls.addWidget(self.close_btn)
        layout.addLayout(controls)
        self._show_current()

    def _photo(self):
        if not self.indices:
            return None
        return self.photos[self.indices[self.pos]]

    def _ensure_player(self) -> bool:
        if not self._player_checked:
            self._player_checked = True
            try:
                from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
                from PySide6.QtMultimediaWidgets import QVideoWidget

                self.player = QMediaPlayer(self)
                self.audio = QAudioOutput(self)
                self.audio.setVolume(0.5)
                self.player.setAudioOutput(self.audio)
                self.video_widget = QVideoWidget()
                self.video_widget.setMinimumSize(480, 320)
                self.player.setVideoOutput(self.video_widget)
                self.player.errorOccurred.connect(self._on_video_error)
                self.stack.addWidget(self.video_widget)
            except Exception:
                log.exception("Не удалось создать видеоплеер в окне просмотра")
                self.player = None
        return self.player is not None and self.video_widget is not None

    def _on_video_error(self, *_args) -> None:
        photo = self._photo()
        if photo is None or not photo.is_video:
            return
        self.stack.setCurrentWidget(self.video_fallback)
        self.video_fallback.setText(
            "Не удалось воспроизвести видео.\nНажмите «Открыть во внешнем»."
        )
        self.play_btn.setEnabled(False)
        log.warning("Ошибка воспроизведения %s: %s", photo.path, self.player.errorString())

    def _on_image_ready(self, key: tuple, data: bytes) -> None:
        if key != self._image_key:
            return
        pixmap = QPixmap()
        if data:
            pixmap.loadFromData(data, "PNG")
        self.image_view.set_source(pixmap)

    def _stop_media(self) -> None:
        self._image_key = None
        self._image_loader.clear_pending()
        if self.player is not None:
            try:
                self.player.stop()
                self.player.setSource(QUrl())
            except Exception:
                pass
        self.play_btn.setEnabled(False)

    def _show_current(self) -> None:
        self._stop_media()
        if not self.indices:
            self.title_label.setText("Нет файлов для просмотра")
            self.details_label.setText("")
            self.counter_label.setText("0 / 0")
            return
        photo = self._photo()
        self.title_label.setText(photo.path.name)
        self.counter_label.setText(
            f"{self.pos + 1} / {len(self.indices)}"
        )
        kind = "видео" if photo.is_video else "фото"
        if photo.is_video and photo.duration:
            kind += f" · {format_duration(photo.duration)}"
        details = [
            kind,
            f"Стиль: {photo.style_label}",
            f"Действие: {photo.action_label}",
            f"Уточнение: {getattr(photo, 'action_detail_label', '—') or '—'}",
            f"Вид: {getattr(photo, 'view_label', '—') or '—'}",
            f"Цвет: {getattr(photo, 'clothing_color_label', '—') or '—'}",
            f"NSFW: {'да' if photo.nsfw else 'нет'} ({photo.nsfw_score:.2f})",
        ]
        self.details_label.setText("  ·  ".join(details))
        self.open_btn.setEnabled(True)
        if photo.is_video:
            if self._ensure_player():
                self.stack.setCurrentWidget(self.video_widget)
                self.player.setSource(QUrl.fromLocalFile(str(photo.path)))
                self.player.play()
                self.play_btn.setEnabled(True)
                self.play_btn.setText("Пауза")
            else:
                self.stack.setCurrentWidget(self.video_fallback)
                self.video_fallback.setText(
                    "Встроенный видеоплеер недоступен.\n"
                    "Нажмите «Открыть во внешнем»."
                )
        else:
            self.stack.setCurrentWidget(self.image_view)
            self.image_view.clear_source()
            self.image_view.setText("Загрузка изображения…")
            key = self._image_loader.key(photo.path, 2048)
            self._image_key = key
            data = self._image_loader.request(key, photo.path, 2048)
            if data:
                self._on_image_ready(key, data)
            elif self._image_loader.failed(key):
                self._on_image_ready(key, b"")

    def _go(self, delta: int) -> None:
        if not self.indices:
            return
        self.pos = (self.pos + int(delta)) % len(self.indices)
        self._show_current()

    def _toggle_playback(self) -> None:
        if self.player is None:
            return
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            state = self.player.playbackState()
            if state == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()
                self.play_btn.setText("Играть")
            else:
                self.player.play()
                self.play_btn.setText("Пауза")
        except Exception:
            log.exception("Ошибка управления видео в окне просмотра")

    def _open_external(self) -> None:
        photo = self._photo()
        if photo is None:
            return
        try:
            os.startfile(str(photo.path))
        except OSError as exc:
            log.warning("Не удалось открыть %s: %s", photo.path, exc)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        if key == Qt.Key.Key_Escape:
            self.accept()
            return
        if key == Qt.Key.Key_Left:
            self._go(-1)
            return
        if key == Qt.Key.Key_Right:
            self._go(1)
            return
        if key == Qt.Key.Key_Space:
            photo = self._photo()
            if photo is not None and photo.is_video and self.player is not None:
                self._toggle_playback()
            else:
                self._go(1)
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._stop_media()
        super().closeEvent(event)

    def accept(self) -> None:
        self._stop_media()
        super().accept()

    def reject(self) -> None:
        self._stop_media()
        super().reject()
