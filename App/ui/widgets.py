from __future__ import annotations

import json

from PySide6.QtCore import QEvent, QMimeData, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QDrag, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QLayout,
    QListWidget,
    QScrollArea,
    QTableWidget,
)

PHOTO_MIME = "application/x-psf-photos"


class PhotoTile(QLabel):
    """Миниатюра в предпросмотре сета: выбор и перетаскивание."""

    hover_started = Signal(object)
    hover_ended = Signal(object)

    def __init__(self, owner, set_index: int, photo_index: int, pixmap: QPixmap,
                 size: int, parent=None):
        super().__init__(parent)
        self.owner = owner
        self.set_index = int(set_index)
        self.photo_index = int(photo_index)
        self.selected = False
        self._drag_origin: QPoint | None = None

        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Клик — выбрать, Ctrl+клик — добавить, перетащить в сет")
        if not pixmap.isNull():
            self.setPixmap(pixmap)
        self.apply_selected(False)

    def apply_selected(self, selected: bool) -> None:
        self.selected = selected
        border = "#4f8cff" if selected else "#2b303a"
        background = "#24344f" if selected else "#232833"
        self.setStyleSheet(
            f"background:{background};border:1px solid {border};border-radius:7px;"
        )

    def enterEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().enterEvent(event)
        if self._drag_origin is None:
            self.hover_started.emit(self)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.hover_ended.emit(self)
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position().toPoint()
            self.owner._tile_clicked(self, event.modifiers())
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_origin = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.owner._open_lightbox(self.photo_index)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self.selected:
            self.owner._select_only_tile(self)
        self.owner._tile_context_menu(self, event.globalPos())
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if (
            self._drag_origin is not None
            and event.buttons() & Qt.MouseButton.LeftButton
            and (event.position().toPoint() - self._drag_origin).manhattanLength()
            >= 8
        ):
            self._drag_origin = None
            self.owner._start_photo_drag(self)
        super().mouseMoveEvent(event)


class FlowLayout(QLayout):
    """Раскладка с переносом по строкам для сетки предпросмотра."""

    def __init__(self, parent=None, margin: int = 0, spacing: int = 6):
        super().__init__(parent)
        self._items = []
        self._spacing = max(0, int(spacing))
        self.setContentsMargins(margin, margin, margin, margin)
        self.setSpacing(self._spacing)

    def addItem(self, item) -> None:  # noqa: N802 - Qt API
        self._items.append(item)
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int):  # noqa: N802 - Qt API
        if 0 <= index < len(self._items):
            item = self._items.pop(index)
            self.invalidate()
            return item
        return None

    def expandingDirections(self):  # noqa: N802 - Qt API
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API
        return int(self._do_layout(QRect(0, 0, width, 0), True))

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 - Qt API
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self):  # noqa: N802 - Qt API
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802 - Qt API
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(
            margins.left() + margins.right(),
            margins.top() + margins.bottom(),
        )
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(
            margins.left(),
            margins.top(),
            -margins.right(),
            -margins.bottom(),
        )
        x = effective.x()
        y = effective.y()
        line_height = 0
        h_spacing = self._spacing
        v_spacing = self._spacing
        for item in self._items:
            widget = item.widget()
            if widget is not None and widget.isHidden():
                continue
            hint = item.sizeHint()
            next_x = x + hint.width() + h_spacing
            if (
                next_x - h_spacing > effective.right() + 1
                and line_height > 0
            ):
                x = effective.x()
                y = y + line_height + v_spacing
                line_height = 0
                next_x = x + hint.width() + h_spacing
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + margins.bottom()


class SetTableWidget(QTableWidget):
    """Таблица сетов: Ctrl+колесо меняет размер, принимает фото перетаскиванием."""

    photos_dropped = Signal(int, int, list)
    zoom_requested = Signal(int)

    def __init__(self, rows: int, columns: int, parent=None):
        super().__init__(rows, columns, parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QTableWidget.DragDropMode.DropOnly)
        self.setDropIndicatorShown(True)
        self._drag_hover_row = -1
        self.setToolTip(
            "Ctrl+колесо — размер строк; сюда можно перетащить миниатюры "
            "из предпросмотра другого сета"
        )

    def _set_drag_hover_row(self, row: int) -> None:
        row = int(row) if 0 <= int(row) < self.rowCount() else -1
        if row != self._drag_hover_row:
            self._drag_hover_row = row
            self.viewport().update()

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(PHOTO_MIME):
            self._set_drag_hover_row(self.rowAt(int(event.position().y())))
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasFormat(PHOTO_MIME):
            self._set_drag_hover_row(self.rowAt(int(event.position().y())))
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_drag_hover_row(-1)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        if not event.mimeData().hasFormat(PHOTO_MIME):
            self._set_drag_hover_row(-1)
            event.ignore()
            return
        row = self.rowAt(int(event.position().y()))
        self._set_drag_hover_row(-1)
        if row < 0:
            event.ignore()
            return
        try:
            payload = json.loads(
                bytes(event.mimeData().data(PHOTO_MIME)).decode("utf-8")
            )
            source = int(payload["source"])
            photos = [int(index) for index in payload["photos"]]
        except (ValueError, KeyError, TypeError):
            event.ignore()
            return
        self.photos_dropped.emit(source, row, photos)
        event.acceptProposedAction()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        row = self._drag_hover_row
        if row < 0 or row >= self.rowCount():
            return
        y = self.rowViewportPosition(row)
        height = self.rowHeight(row)
        if height <= 0:
            return
        rect = QRect(1, y, max(1, self.viewport().width() - 2), height - 1)
        painter = QPainter(self.viewport())
        painter.fillRect(rect, QColor(79, 140, 255, 55))
        pen = QPen(QColor("#4f8cff"))
        pen.setWidth(2)
        painter.setPen(pen)
        painter.drawRect(rect.adjusted(1, 1, -1, -1))
        painter.end()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom_requested.emit(event.angleDelta().y())
            event.accept()
            return
        super().wheelEvent(event)


class ZoomScrollArea(QScrollArea):
    """Прокрутка предпросмотра: обычное колесо мыши прокручивает список."""

    zoom_requested = Signal(int)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().wheelEvent(event)


class ZoomListWidget(QListWidget):
    """Список вне сетов: колесо меняет размер, принимает перетаскивание из сета."""

    zoom_requested = Signal(int)
    hover_left = Signal()
    photos_dropped = Signal(int, list)
    viewport_changed = Signal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.viewport_changed.emit()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().installEventFilter(self)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DropOnly)
        self.setDropIndicatorShown(True)

    def _photo_payload(self, mime) -> tuple[int, list[int]] | None:
        if not mime.hasFormat(PHOTO_MIME):
            return None
        try:
            payload = json.loads(
                bytes(mime.data(PHOTO_MIME)).decode("utf-8")
            )
            source = int(payload["source"])
            photos = [int(index) for index in payload["photos"]]
        except (ValueError, KeyError, TypeError, UnicodeError):
            return None
        return source, photos

    def _set_drop_highlight(self, active: bool) -> None:
        if active:
            self.setStyleSheet(
                "QListWidget{background:#24344f;border:2px solid #4f8cff;"
                "border-radius:6px;}"
            )
        else:
            self.setStyleSheet("")

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._photo_payload(event.mimeData()) is not None:
            self._set_drop_highlight(True)
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._photo_payload(event.mimeData()) is not None:
            self._set_drop_highlight(True)
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._set_drop_highlight(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._set_drop_highlight(False)
        payload = self._photo_payload(event.mimeData())
        if payload is None:
            super().dropEvent(event)
            return
        source, photos = payload
        self.photos_dropped.emit(int(source), list(photos))
        event.acceptProposedAction()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if watched is self.viewport() and event.type() == QEvent.Type.Leave:
            self.hover_left.emit()
        return super().eventFilter(watched, event)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().wheelEvent(event)
