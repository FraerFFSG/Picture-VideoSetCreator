from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from core.duplicates import choose_best_match
from core.quality import QualityAssessment, QualityThresholds
from core.video import format_duration
from ui.thumbnails import frame_thumbnail, thumbnail
from ui.workers import DuplicateScanWorker, QualityScanWorker, MoveFilesWorker

log = logging.getLogger(__name__)


def _human_size(size: int) -> str:
    value = float(max(0, int(size)))
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if value < 1024.0 or unit == "ГБ":
            if unit == "Б":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{int(size)} Б"


def _dialog_progress_bar() -> QProgressBar:
    bar = QProgressBar()
    bar.setRange(0, 100)
    bar.setValue(0)
    bar.setTextVisible(False)
    bar.setFixedHeight(6)
    return bar


def _setup_table(table: QTableWidget, columns: list[str]) -> None:
    table.setColumnCount(len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(30)
    table.setAlternatingRowColors(True)
    table.setShowGrid(False)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)


def _wait_worker(dialog, worker) -> None:
    if worker is None:
        return
    try:
        if worker.isRunning():
            worker.cancel()
            worker.wait(4000)
    except RuntimeError:
        pass


def _start_file_move(dialog, paths, target) -> None:
    if dialog.worker is not None and dialog.worker.isRunning():
        return
    worker = MoveFilesWorker(paths, target)
    dialog.worker = worker
    controls = [getattr(dialog, name) for name in ("btn_rescan", "btn_smart", "btn_move", "tree", "table")
                if hasattr(dialog, name)]
    for control in controls:
        control.setEnabled(False)
    report = {}
    worker.progress.connect(dialog.progress.setValue)
    worker.done.connect(lambda result: report.update(result))
    worker.failed.connect(lambda message: report.update(errors=[message]))
    dialog.status_label.setText("Перемещение файлов… Закрытие окна остановит операцию.")

    def finished():
        dialog.worker = None
        worker.deleteLater()
        moved = int(report.get("moved", 0))
        if moved:
            dialog.moved_total += moved
            dialog.files_moved.emit(moved)
        if not dialog.isVisible():
            return
        for control in controls:
            control.setEnabled(True)
        text = f"Перемещено файлов: {moved}"
        if report.get("errors"):
            text += "\n\n" + "\n".join(report["errors"][:8])
        QMessageBox.information(dialog, "Перемещение", text)
        dialog.start_scan()

    worker.finished.connect(finished)
    worker.start()


class DuplicateDialog(QDialog):
    files_moved = Signal(int)

    def __init__(
        self,
        parent,
        folder: Path,
        max_distance: int = 6,
        include_videos: bool = True,
        initial_groups: list | None = None,
    ):
        super().__init__(parent)
        self.folder = Path(folder)
        self.worker: DuplicateScanWorker | None = None
        self.groups = list(initial_groups or [])
        self.moved_total = 0
        self._icon_cache: dict[tuple, QPixmap] = {}
        self._filling_tree = False
        self.setWindowTitle("Поиск дубликатов и похожих кадров")
        self.resize(1020, 720)
        self.setMinimumSize(780, 540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            f"Папка: {self.folder}\n"
            "Точные копии ищутся по содержимому файлов, похожие кадры — по "
            "отпечатку изображения (dHash). Для видео проверяются 4 кадра и "
            "показывается совпавший кадр. Лучший файл в группе выбирается "
            "умно: больше разрешение, затем больше размер файла, без пометок "
            "«copy/копия». У точных копий остальные отмечены для перемещения "
            "в «_Дубликаты»; похожие файлы выбирайте после просмотра."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Похожесть кадров:"))
        self.distance_spin = QSpinBox()
        self.distance_spin.setRange(0, 16)
        self.distance_spin.setValue(max(0, min(16, int(max_distance))))
        self.distance_spin.setSuffix(" бит")
        self.distance_spin.setToolTip(
            "0 — только одинаковые отпечатки; 6 — похожие кадры; "
            "больше — свободнее поиск (возможны ложные совпадения)."
        )
        controls.addWidget(self.distance_spin)
        controls.addWidget(
            QLabel("меньше — строже, больше — больше совпадений")
        )
        controls.addStretch(1)
        self.summary_label = QLabel("")
        self.summary_label.setObjectName("status")
        controls.addWidget(self.summary_label)
        layout.addLayout(controls)

        self.progress = _dialog_progress_bar()
        layout.addWidget(self.progress)

        self.tree = QTreeWidget()
        self.tree.setColumnCount(5)
        self.tree.setHeaderLabels(
            ["Файл", "Совпадение", "Разрешение", "Кадр", "Размер"]
        )
        self.tree.setAlternatingRowColors(True)
        self.tree.setIconSize(QSize(72, 72))
        self.tree.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.tree.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tree.itemChanged.connect(self._on_tree_item_changed)
        header = self.tree.header()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 155), (2, 95), (3, 135), (4, 85)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.tree.setColumnWidth(column, width)
        layout.addWidget(self.tree, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.btn_rescan = QPushButton("Искать снова")
        self.btn_rescan.clicked.connect(self.start_scan)
        self.btn_smart = QPushButton("Выбрать лучший")
        self.btn_smart.setToolTip(
            "Снять отметку с лучшего файла в каждой группе и отметить "
            "остальные: больше разрешение, больше размер, имя без copy/копия"
        )
        self.btn_smart.setEnabled(False)
        self.btn_smart.clicked.connect(self._apply_smart_selection)
        self.btn_close = QPushButton("Закрыть")
        self.btn_close.clicked.connect(self.accept)
        self.btn_move = QPushButton("Переместить отмеченные в _Дубликаты")
        self.btn_move.setObjectName("primary")
        self.btn_move.setEnabled(False)
        self.btn_move.clicked.connect(self._move_checked)
        buttons.addWidget(self.btn_rescan)
        buttons.addWidget(self.btn_smart)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        buttons.addWidget(self.btn_move)
        layout.addLayout(buttons)

        self._include_videos = include_videos
        if initial_groups is not None:
            self.distance_spin.setEnabled(False)
            self._on_done({"groups": self.groups, "errors": []})
            self.status_label.setText(
                "Готово · результат поиска до раскладки по сетам"
            )
        else:
            QTimer.singleShot(0, self.start_scan)

    def start_scan(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.distance_spin.setEnabled(False)
        self.btn_rescan.setEnabled(False)
        self.btn_smart.setEnabled(False)
        self.btn_move.setEnabled(False)
        self.tree.clear()
        self._icon_cache.clear()
        self.summary_label.setText("")
        self.progress.setValue(0)
        self.status_label.setText("Читаю файлы и считаю отпечатки…")
        worker = DuplicateScanWorker(
            self.folder,
            max_distance=self.distance_spin.value(),
        )
        worker.status.connect(self.status_label.setText)
        worker.progress.connect(self.progress.setValue)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self.worker = worker
        worker.start()

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.distance_spin.setEnabled(True)
        self.btn_rescan.setEnabled(True)

    def _on_cancelled(self) -> None:
        self.status_label.setText("Поиск отменён")

    def _on_failed(self, message: str) -> None:
        self.status_label.setText("Ошибка поиска")
        QMessageBox.warning(self, "Не удалось выполнить поиск", message)

    def _on_done(self, result) -> None:
        self.groups = list(result.get("groups", []))
        errors = list(result.get("errors", []))
        self.progress.setValue(100)
        self._fill_tree()
        if errors:
            self.status_label.setText(
                f"Готово. Замечаний чтения: {len(errors)} · "
                f"{errors[0]}"
            )
        else:
            self.status_label.setText("Готово")

    def _match_icon(self, match) -> QIcon:
        key = (
            str(match.path),
            int(match.frame_index),
            bool(match.is_video),
            round(float(match.duration), 1),
        )
        cached = self._icon_cache.get(key)
        if cached is None:
            if match.is_video:
                cached = frame_thumbnail(
                    match.path,
                    match.cache_key,
                    match.frame_index,
                    match.frame_count,
                    size=72,
                    duration=match.duration,
                )
            else:
                cached = thumbnail(match.path, 72)
            self._icon_cache[key] = cached
        return QIcon(cached) if not cached.isNull() else QIcon()

    def _fill_tree(self) -> None:
        self._filling_tree = True
        self.tree.clear()
        for group in self.groups:
            best_index = choose_best_match(group.items)
            best_match = (
                group.items[best_index] if best_index >= 0 else None
            )
            if group.kind == "exact":
                title = f"Точные копии · файлов: {len(group.items)}"
            else:
                title = (
                    f"Похожие кадры · файлов: {len(group.items)} · "
                    f"разница до {group.distance} бит"
                )
            if best_match is not None:
                title += f" · оставить: {best_match.rel}"
            header_item = QTreeWidgetItem(self.tree)
            header_item.setText(0, title)
            header_item.setFirstColumnSpanned(True)
            for index, match in enumerate(group.items):
                child = QTreeWidgetItem(header_item)
                keeper = index == best_index
                suffix = "  (лучший — оставить)" if keeper else ""
                child.setText(0, match.rel + suffix)
                child.setToolTip(0, str(match.path))
                icon = self._match_icon(match)
                if not icon.isNull():
                    child.setIcon(0, icon)
                if group.kind == "exact":
                    child.setText(
                        1, "оригинал / лучший" if keeper else "точная копия"
                    )
                else:
                    if keeper:
                        child.setText(1, "оригинал / лучший")
                    else:
                        distance = match.distance
                        child.setText(
                            1,
                            "похожий кадр"
                            if distance >= 64
                            else f"похожий кадр · {distance} бит",
                        )
                child.setText(
                    2,
                    f"{match.width}×{match.height}"
                    if match.width and match.height
                    else "—",
                )
                if match.is_video:
                    if match.frame_index >= 0:
                        child.setText(
                            3,
                            f"кадр {match.frame_index + 1} · "
                            f"{format_duration(match.frame_time)}",
                        )
                    else:
                        child.setText(3, "видео")
                else:
                    child.setText(3, "—")
                child.setText(4, _human_size(match.size))
                child.setFlags(
                    child.flags()
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsSelectable
                    | Qt.ItemFlag.ItemIsEnabled
                )
                child.setCheckState(
                    0,
                    Qt.CheckState.Checked if group.kind == "exact" and not keeper else Qt.CheckState.Unchecked,
                )
                child.setData(0, Qt.ItemDataRole.UserRole, str(match.path))
            header_item.setExpanded(True)
        self._filling_tree = False
        self.btn_smart.setEnabled(bool(self.groups))
        self._update_checked_summary()

    def _on_tree_item_changed(self, _item, _column: int) -> None:
        if self._filling_tree:
            return
        self._update_checked_summary()

    def _update_checked_summary(self) -> None:
        if not self.groups:
            self.summary_label.setText(
                "Дубликаты и похожие кадры не найдены"
            )
            self.btn_move.setEnabled(False)
            return
        total_to_move = len(self._checked_paths())
        self.summary_label.setText(
            f"Групп: {len(self.groups)} · отмечено файлов: {total_to_move}"
        )
        self.btn_move.setEnabled(total_to_move > 0)

    def _apply_smart_selection(self) -> None:
        if not self.groups:
            return
        self._filling_tree = True
        for group_index, group in enumerate(self.groups):
            header_item = self.tree.topLevelItem(group_index)
            if header_item is None:
                continue
            best_index = choose_best_match(group.items)
            for child_index in range(header_item.childCount()):
                child = header_item.child(child_index)
                child.setCheckState(
                    0,
                    Qt.CheckState.Unchecked
                    if child_index == best_index
                    else Qt.CheckState.Checked,
                )
        self._filling_tree = False
        self._update_checked_summary()
        self.status_label.setText(
            "Выбран лучший файл в каждой группе: остальные отмечены"
        )

    def _checked_paths(self) -> list[Path]:
        paths: list[Path] = []
        seen: set[str] = set()
        for i in range(self.tree.topLevelItemCount()):
            header_item = self.tree.topLevelItem(i)
            for j in range(header_item.childCount()):
                child = header_item.child(j)
                if child.checkState(0) != Qt.CheckState.Checked:
                    continue
                raw = str(child.data(0, Qt.ItemDataRole.UserRole) or "")
                if raw and raw not in seen:
                    seen.add(raw)
                    paths.append(Path(raw))
        return paths

    def _move_checked(self) -> None:
        paths = [path for path in self._checked_paths() if path.exists()]
        if not paths:
            self.status_label.setText("Отметьте файлы для перемещения")
            return
        target = self.folder / "_Дубликаты"
        answer = QMessageBox.question(
            self,
            "Перемещение дубликатов",
            f"Переместить отмеченные файлы ({len(paths)}) в папку:\n"
            f"{target}?\n\nФайлы будут перемещены внутри выбранной папки. "
            "Вернуть файлы можно кнопкой «Отменить раскладку» в главном окне.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        _start_file_move(self, paths, target)

    def reject(self) -> None:  # noqa: N802
        _wait_worker(self, self.worker)
        self.worker = None
        super().reject()

    def accept(self) -> None:
        _wait_worker(self, self.worker)
        self.worker = None
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        _wait_worker(self, self.worker)
        self.worker = None
        super().closeEvent(event)


class QualityDialog(QDialog):
    files_moved = Signal(int)

    def __init__(
        self,
        parent,
        folder: Path,
        thresholds: QualityThresholds | None = None,
    ):
        super().__init__(parent)
        self.folder = Path(folder)
        self.thresholds = thresholds or QualityThresholds()
        self.worker: QualityScanWorker | None = None
        self.items: list[QualityAssessment] = []
        self.moved_total = 0
        self.setWindowTitle("Фильтр некачественных файлов")
        self.resize(1020, 680)
        self.setMinimumSize(780, 500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        t = self.thresholds
        info = QLabel(
            f"Папка: {self.folder}\n"
            f"Порог размытия: {t.blur:.0f} · тёмное: яркость < {t.dark:.0f} · "
            f"пересвеченное: яркость > {t.bright:.0f} · "
            f"маленькое: сторона < {t.min_side} px"
            + (" · скриншоты учитываются" if t.detect_screenshots else "")
            + ". Отмеченные файлы можно переместить в «_Некачественные»."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("status")
        layout.addWidget(self.summary_label)

        self.progress = _dialog_progress_bar()
        layout.addWidget(self.progress)

        self.table = QTableWidget(0, 5)
        _setup_table(
            self.table,
            ["Файл", "Причина", "Разрешение", "Резкость", "Яркость"],
        )
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 200), (2, 105), (3, 85), (4, 85)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(column, width)
        layout.addWidget(self.table, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.btn_rescan = QPushButton("Проверить снова")
        self.btn_rescan.clicked.connect(self.start_scan)
        self.btn_close = QPushButton("Закрыть")
        self.btn_close.clicked.connect(self.accept)
        self.btn_move = QPushButton(
            "Переместить отмеченные в _Некачественные"
        )
        self.btn_move.setObjectName("primary")
        self.btn_move.setEnabled(False)
        self.btn_move.clicked.connect(self._move_checked)
        buttons.addWidget(self.btn_rescan)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        buttons.addWidget(self.btn_move)
        layout.addLayout(buttons)

        QTimer.singleShot(0, self.start_scan)

    def start_scan(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        self.btn_rescan.setEnabled(False)
        self.btn_move.setEnabled(False)
        self.table.setRowCount(0)
        self.summary_label.setText("")
        self.progress.setValue(0)
        self.status_label.setText("Проверяю качество файлов…")
        worker = QualityScanWorker(self.folder, self.thresholds)
        worker.status.connect(self.status_label.setText)
        worker.progress.connect(self.progress.setValue)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self.worker = worker
        worker.start()

    def _on_worker_finished(self) -> None:
        self.worker = None
        self.btn_rescan.setEnabled(True)

    def _on_cancelled(self) -> None:
        self.status_label.setText("Проверка отменена")

    def _on_failed(self, message: str) -> None:
        self.status_label.setText("Ошибка проверки")
        QMessageBox.warning(self, "Не удалось проверить папку", message)

    def _on_done(self, result) -> None:
        self.items = list(result.get("items", []))
        errors = list(result.get("errors", []))
        self.progress.setValue(100)
        self._fill_table()
        if errors:
            self.status_label.setText(
                f"Готово. Замечаний чтения: {len(errors)} · {errors[0]}"
            )
        else:
            self.status_label.setText("Готово")

    def _fill_table(self) -> None:
        self.table.setRowCount(0)
        for item in self.items:
            row = self.table.rowCount()
            self.table.insertRow(row)
            photo = item.photo
            metrics = item.metrics
            file_item = QTableWidgetItem(photo.rel)
            file_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            file_item.setCheckState(Qt.CheckState.Checked)
            file_item.setData(Qt.ItemDataRole.UserRole, str(photo.path))
            file_item.setToolTip(str(photo.path))
            self.table.setItem(row, 0, file_item)
            self.table.setItem(row, 1, QTableWidgetItem(item.reasons))
            self.table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{metrics.width}×{metrics.height}"
                    if metrics.width and metrics.height
                    else "—"
                ),
            )
            self.table.setItem(row, 3, QTableWidgetItem(f"{metrics.blur:.1f}"))
            self.table.setItem(
                row, 4, QTableWidgetItem(f"{metrics.brightness:.0f}")
            )
        count = len(self.items)
        if count:
            self.summary_label.setText(
                f"Найдено некачественных файлов: {count}"
            )
            self.btn_move.setEnabled(True)
        else:
            self.summary_label.setText("Некачественные файлы не найдены")
            self.btn_move.setEnabled(False)

    def _checked_paths(self) -> list[Path]:
        paths: list[Path] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is None or item.checkState() != Qt.CheckState.Checked:
                continue
            raw = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if raw:
                paths.append(Path(raw))
        return paths

    def _move_checked(self) -> None:
        paths = [path for path in self._checked_paths() if path.exists()]
        if not paths:
            self.status_label.setText("Отметьте файлы для перемещения")
            return
        target = self.folder / "_Некачественные"
        answer = QMessageBox.question(
            self,
            "Перемещение некачественных файлов",
            f"Переместить отмеченные файлы ({len(paths)}) в папку:\n"
            f"{target}?\n\nФайлы будут перемещены внутри выбранной папки. "
            "Вернуть файлы можно кнопкой «Отменить раскладку» в главном окне.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        _start_file_move(self, paths, target)

    def reject(self) -> None:  # noqa: N802
        _wait_worker(self, self.worker)
        self.worker = None
        super().reject()

    def accept(self) -> None:
        _wait_worker(self, self.worker)
        self.worker = None
        super().accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        _wait_worker(self, self.worker)
        self.worker = None
        super().closeEvent(event)
