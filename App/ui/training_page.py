from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QSize, QUrl, Signal
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.action import get_action_catalog
from core.facets import get_facets
from core.naming import slugify
from core.style import STYLE_IDS, STYLE_LABELS
from core.training import (
    TASK_TITLES,
    TrainingStore,
    active_learning_score,
    mean_semantic_embedding,
    preview_training_impact,
    rank_active_learning,
)
from core.video import format_duration
from ui.thumbnails import AsyncThumbnailLoader

log = logging.getLogger(__name__)


class AddFacetDialog(QDialog):
    """Небольшой диалог добавления уточнения/вида на лету."""

    def __init__(self, parent, title: str, show_nsfw: bool):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(360)
        self.result_data: tuple[str, str, bool] | None = None
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.id_edit = QLineEdit()
        self.id_edit.setPlaceholderText("необязательно — сделаем из подписи")
        self.label_edit = QLineEdit()
        self.label_edit.setPlaceholderText("например: обнажённая (NSFW)")
        form.addRow("ID (латиницей):", self.id_edit)
        form.addRow("Подпись:", self.label_edit)
        layout.addLayout(form)
        self.nsfw_check = QCheckBox(
            "Это NSFW-вариант (галка NSFW включится автоматически)"
        )
        if show_nsfw:
            layout.addWidget(self.nsfw_check)
        else:
            self.nsfw_check.setChecked(False)
            self.nsfw_check.hide()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self) -> None:
        label = self.label_edit.text().strip()
        if not label:
            QMessageBox.warning(self, "Новое значение", "Укажите подпись.")
            return
        raw_id = self.id_edit.text().strip().lower()
        if not raw_id:
            raw_id = slugify(label, 24).lower()
        if not raw_id:
            raw_id = "item"
        self.result_data = (
            raw_id,
            label,
            bool(self.nsfw_check.isChecked()) if not self.nsfw_check.isHidden() else False,
        )
        super().accept()


class TrainingDiagnosticsDialog(QDialog):
    """Точность адаптеров (кросс-валидация) и влияние на текущую папку."""

    def __init__(
        self,
        parent,
        store: TrainingStore,
        analysis=None,
        on_apply=None,
        on_retrained=None,
    ):
        super().__init__(parent)
        self.store = store
        self.analysis = analysis
        self.on_apply = on_apply
        self.on_retrained = on_retrained
        self.report: dict = {}
        self.impact = None
        self.setWindowTitle("Точность обучения и влияние на папку")
        self.resize(980, 720)
        self.setMinimumSize(760, 540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Точность считается кросс-валидацией по сохранённым примерам "
            "(сколько примеров модель угадывает на отложенной части). Это "
            "оценка обучаемого адаптера, а не точность базовой модели. "
            "Ниже — какие файлы текущей папки затронет адаптер и какие метки "
            "изменятся."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.summary_label = QLabel("")
        self.summary_label.setObjectName("status")
        layout.addWidget(self.summary_label)

        self.metrics_table = QTableWidget(0, 5)
        self.metrics_table.setHorizontalHeaderLabels(
            ["Признак", "Примеров", "Классов", "Точность CV", "F1 / ROC-AUC"]
        )
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.verticalHeader().setDefaultSectionSize(30)
        self.metrics_table.setShowGrid(False)
        self.metrics_table.setAlternatingRowColors(True)
        self.metrics_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.metrics_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        header = self.metrics_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.metrics_table.setColumnWidth(0, 130)
        for column, width in ((1, 90), (2, 90), (3, 120)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.metrics_table.setColumnWidth(column, width)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.metrics_table, 1)

        self.warnings_label = QLabel("")
        self.warnings_label.setObjectName("hint")
        self.warnings_label.setWordWrap(True)
        layout.addWidget(self.warnings_label)

        self.impact_label = QLabel("")
        self.impact_label.setWordWrap(True)
        layout.addWidget(self.impact_label)

        self.changes_table = QTableWidget(0, 5)
        self.changes_table.setHorizontalHeaderLabels(
            ["Файл", "Поле", "Было", "Стало", "Вес"]
        )
        self.changes_table.verticalHeader().setVisible(False)
        self.changes_table.verticalHeader().setDefaultSectionSize(28)
        self.changes_table.setShowGrid(False)
        self.changes_table.setAlternatingRowColors(True)
        self.changes_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        changes_header = self.changes_table.horizontalHeader()
        changes_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 110), (2, 150), (3, 150), (4, 65)):
            changes_header.setSectionResizeMode(column, QHeaderView.ResizeMode.Fixed)
            self.changes_table.setColumnWidth(column, width)
        layout.addWidget(self.changes_table, 1)

        buttons = QHBoxLayout()
        self.btn_recalc = QPushButton("Пересчитать точность")
        self.btn_recalc.clicked.connect(self.run_evaluation)
        self.btn_retrain = QPushButton("Переобучить адаптер")
        self.btn_retrain.setToolTip(
            "Заново обучить адаптеры на сохранённых примерах с текущим "
            "балансом классов (например, после обновления приложения)"
        )
        self.btn_retrain.clicked.connect(self._retrain)
        self.btn_apply = QPushButton("Применить к текущей папке")
        self.btn_apply.setObjectName("primary")
        self.btn_apply.setEnabled(analysis is not None and on_apply is not None)
        self.btn_apply.clicked.connect(self._apply_now)
        self.btn_close = QPushButton("Закрыть")
        self.btn_close.clicked.connect(self.accept)
        buttons.addWidget(self.btn_recalc)
        buttons.addWidget(self.btn_retrain)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_apply)
        buttons.addWidget(self.btn_close)
        layout.addLayout(buttons)

        self.run_evaluation()

    def run_evaluation(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.report = self.store.evaluate()
            self.impact = (
                preview_training_impact(self.analysis.photos)
                if self.analysis is not None
                else None
            )
        finally:
            QApplication.restoreOverrideCursor()
        self._fill()

    def _fill(self) -> None:
        report = self.report or {}
        count = int(report.get("examples", 0))
        nsfw = report.get("nsfw_counts") or {}
        video_count = int(report.get("video_examples", 0) or 0)
        photo_count = int(report.get("photo_examples", 0) or 0)
        self.summary_label.setText(
            f"Примеров: {count} · фото: {photo_count} · видео: {video_count} · "
            f"NSFW: {int(nsfw.get('nsfw', 0))} / обычных: "
            f"{int(nsfw.get('normal', 0))}"
        )
        heads = report.get("heads") or {}
        self.metrics_table.setRowCount(0)
        for task in ("style", "action", "nsfw", "detail", "view"):
            data = heads.get(task) or {}
            row = self.metrics_table.rowCount()
            self.metrics_table.insertRow(row)
            title = TASK_TITLES.get(task, task)
            accuracy = data.get("accuracy")
            accuracy_text = (
                f"{float(accuracy) * 100:.0f}%" if accuracy is not None else "—"
            )
            macro = data.get("macro_f1")
            roc = data.get("roc_auc")
            if macro is None:
                metrics_text = "—"
            elif roc is not None:
                metrics_text = f"F1 {float(macro):.2f} · AUC {float(roc):.2f}"
            else:
                metrics_text = f"F1 {float(macro):.2f}"
            values = (
                title,
                str(int(data.get("examples", 0) or 0)),
                str(len(data.get("classes") or [])),
                accuracy_text,
                metrics_text,
            )
            tooltip_lines = []
            if data.get("note"):
                tooltip_lines.append(str(data["note"]))
            for item in data.get("per_class") or []:
                tooltip_lines.append(
                    f"{item.get('class')}: примеров {item.get('support')}, "
                    f"P={item.get('precision')}, R={item.get('recall')}, "
                    f"F1={item.get('f1')}"
                )
            tooltip = "\n".join(tooltip_lines)
            for column, text in enumerate(values):
                cell = QTableWidgetItem(text)
                if tooltip:
                    cell.setToolTip(tooltip)
                self.metrics_table.setItem(row, column, cell)
        self.metrics_table.resizeRowsToContents()

        warnings = list(report.get("warnings") or [])
        if warnings:
            self.warnings_label.setText(
                "Предупреждения:\n• " + "\n• ".join(warnings)
            )
        else:
            self.warnings_label.setText("Предупреждений нет.")

        impact = self.impact
        self.changes_table.setRowCount(0)
        if impact is None:
            self.impact_label.setText(
                "Текущая папка не открыта — влияние адаптера не рассчитано."
            )
            return
        applied = [
            f"{TASK_TITLES.get(task, task)}: {value}"
            for task, value in impact.head_applied.items()
            if value
        ]
        changed = [
            f"{TASK_TITLES.get(task, task)}: {value}"
            for task, value in impact.head_changed.items()
            if value
        ]
        text = (
            f"Текущая папка: файлов {impact.total} · затронуто адаптером "
            f"{impact.affected}."
        )
        if applied:
            text += " Вес применён: " + ", ".join(applied) + "."
        if changed:
            text += " Изменится меток: " + ", ".join(changed) + "."
        else:
            text += (
                " Метки не изменятся: либо похожесть на примеры ниже порога "
                "0.55, либо адаптер не переопределяет решения базовой модели."
            )
        self.impact_label.setText(text)
        for change in impact.changes[:300]:
            row = self.changes_table.rowCount()
            self.changes_table.insertRow(row)
            values = (
                str(change.get("rel", "")),
                str(change.get("field", "")),
                str(change.get("before", "")),
                str(change.get("after", "")),
                f"{float(change.get('alpha', 0.0)):.2f}",
            )
            for column, value in enumerate(values):
                self.changes_table.setItem(row, column, QTableWidgetItem(value))

    def _apply_now(self) -> None:
        if self.on_apply is not None:
            self.on_apply()
            self.accept()

    def _retrain(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.store.train()
        except Exception as exc:  # noqa: BLE001
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(
                self, "Не удалось переобучить", str(exc)
            )
            return
        QApplication.restoreOverrideCursor()
        if self.on_retrained is not None:
            self.on_retrained()
        self.run_evaluation()
        self.summary_label.setText(
            self.summary_label.text() + " · адаптер переобучен"
        )


class TrainingHistoryDialog(QDialog):
    """История сохранений обучения с возможностью отката."""

    ACTION_LABELS = {
        "save": "Новый пример",
        "update": "Изменение меток",
        "revert": "Откат",
    }

    def __init__(self, parent, store: TrainingStore, on_changed=None):
        super().__init__(parent)
        self.store = store
        self.on_changed = on_changed
        self.entries: list[dict] = []
        self.setWindowTitle("История изменений обучения")
        self.resize(920, 560)
        self.setMinimumSize(720, 420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Каждое сохранение или изменение примера сохраняет снимок примеров "
            "и эмбеддингов. Можно отменить последнее изменение или вернуть "
            "состояние до любого изменения из списка. Адаптер переобучается "
            "автоматически."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Время", "Действие", "Файл", "Что изменилось"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(30)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 145)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(1, 130)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(2, 180)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("status")
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.btn_undo_last = QPushButton("Отменить последнее изменение")
        self.btn_undo_last.clicked.connect(self._undo_last)
        self.btn_restore_selected = QPushButton(
            "Вернуть состояние до выбранного"
        )
        self.btn_restore_selected.clicked.connect(self._restore_selected)
        self.btn_close = QPushButton("Закрыть")
        self.btn_close.clicked.connect(self.accept)
        buttons.addWidget(self.btn_undo_last)
        buttons.addWidget(self.btn_restore_selected)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_close)
        layout.addLayout(buttons)

        self._load()

    def _load(self) -> None:
        self.entries = list(reversed(self.store.history()))
        self.table.setRowCount(0)
        for row, entry in enumerate(self.entries):
            self.table.insertRow(row)
            try:
                time_text = datetime.fromtimestamp(
                    float(entry.get("time", 0.0))
                ).strftime("%d.%m.%Y %H:%M:%S")
            except (OSError, OverflowError, ValueError):
                time_text = "—"
            action = str(entry.get("action") or "")
            action_label = self.ACTION_LABELS.get(action, action or "—")
            photo_name = str(entry.get("photo") or "—")
            description = str(entry.get("description") or "")
            values = (time_text, action_label, photo_name, description)
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                self.table.setItem(row, column, item)
        self.table.resizeRowsToContents()
        self.btn_undo_last.setEnabled(bool(self.entries))
        self.btn_restore_selected.setEnabled(False)
        if self.entries:
            self.table.selectRow(0)
            self.status_label.setText(
                f"Записей в истории: {len(self.entries)} · сначала показаны "
                "самые новые изменения"
            )
        else:
            self.status_label.setText("История обучения пока пуста")

    def _selected_entry(self) -> dict | None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self.entries):
            return None
        return self.entries[row]

    def _on_selection_changed(self) -> None:
        self.btn_restore_selected.setEnabled(
            self._selected_entry() is not None
        )

    def _confirm_and_revert(self, entry: dict, title: str) -> None:
        description = str(entry.get("description") or "изменение обучения")
        answer = QMessageBox.question(
            self,
            title,
            f"{description}\n\n"
            "Текущие примеры обучения и адаптер будут заменены состоянием "
            "до этого изменения. Продолжить?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.store.revert_to_before(int(entry["id"]))
        except (ValueError, OSError) as exc:
            QMessageBox.warning(
                self, "Не удалось восстановить", str(exc)
            )
            self._load()
            return
        if self.on_changed:
            self.on_changed()
        self._load()
        self.status_label.setText(
            "Состояние восстановлено, примеры и адаптер обновлены"
        )

    def _undo_last(self) -> None:
        if not self.entries:
            return
        entry = self.entries[0]
        self._confirm_and_revert(
            entry, "Отмена последнего изменения обучения"
        )

    def _restore_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        self._confirm_and_revert(
            entry, "Восстановление состояния обучения"
        )


class ImagePreview(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(
            "background:#101217;border:1px solid #2b303a;border-radius:8px;"
        )
        self.setText("Выберите файл")

    def set_image(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        if self._source.isNull():
            self._source = QPixmap()
            self.setText("Не удалось показать изображение")
            return
        self._rescale()

    def clear_image(self) -> None:
        self._source = QPixmap()
        self.clear()
        self.setText("Выберите файл")

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._rescale()

    def _rescale(self) -> None:
        if self._source.isNull():
            return
        target = self.size() - QSize(12, 12)
        if target.width() <= 4 or target.height() <= 4:
            return
        self.setPixmap(
            self._source.scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class TrainingPage(QWidget):
    """Режим обучения: просмотр файлов и исправление меток модели."""

    back_requested = Signal()
    changed = Signal()
    apply_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.store = TrainingStore()
        self.analysis = None
        self.indices: list[int] = []
        self.pos = 0
        self.player = None
        self.audio = None
        self.video_widget = None
        self._player_checked = False
        self._image_key = None
        self._image_loader = AsyncThumbnailLoader(self, max_threads=1)
        self._image_loader.ready.connect(self._on_image_ready)
        self._updating_time_slider = False
        self._syncing_controls = False
        self._baseline_style = "unknown"
        self._baseline_action = "unknown"
        self._baseline_detail = "unknown"
        self._baseline_view = "unknown"
        self._baseline_nsfw = False
        self._build_ui()
        self._build_shortcuts()

    def _build_shortcuts(self) -> None:
        self.sc_prev = QShortcut(QKeySequence("Ctrl+Left"), self)
        self.sc_prev.activated.connect(lambda: self._go(-1))
        self.sc_next = QShortcut(QKeySequence("Ctrl+Right"), self)
        self.sc_next.activated.connect(lambda: self._go(1))
        self.sc_save = QShortcut(QKeySequence("Ctrl+Return"), self)
        self.sc_save.activated.connect(lambda: self._save_current())
        self.sc_history = QShortcut(QKeySequence("Ctrl+H"), self)
        self.sc_history.activated.connect(self._open_history)
        self.sc_diag = QShortcut(QKeySequence("Ctrl+T"), self)
        self.sc_diag.activated.connect(self._open_diagnostics)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        focus = QApplication.focusWidget()
        if not isinstance(
            focus,
            (QComboBox, QLineEdit, QAbstractSpinBox, QSlider),
        ):
            if key == Qt.Key.Key_Left:
                self._go(-1)
                event.accept()
                return
            if key == Qt.Key.Key_Right:
                self._go(1)
                event.accept()
                return
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._save_current()
                event.accept()
                return
            if key == Qt.Key.Key_Space:
                photo = self._current_photo()
                if photo is not None and photo.is_video:
                    self._toggle_playback()
                else:
                    self._go(1)
                event.accept()
                return
        super().keyPressEvent(event)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        head = QHBoxLayout()
        title = QLabel("Режим обучения")
        title.setObjectName("pageTitle")
        head.addWidget(title)
        self.examples_label = QLabel("Сохранено примеров: 0")
        self.examples_label.setObjectName("hint")
        head.addSpacing(12)
        head.addWidget(self.examples_label)
        head.addStretch(1)
        self.btn_back = QPushButton("← К сетам")
        self.btn_back.setObjectName("toolbar")
        self.btn_back.setFixedHeight(28)
        self.btn_back.clicked.connect(self.back_requested.emit)
        head.addWidget(self.btn_back)
        root.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(8)

        self.preview_stack = QStackedWidget()
        self.preview_stack.setMinimumSize(520, 380)
        self.preview_stack.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.image_preview = ImagePreview()
        self.preview_stack.addWidget(self.image_preview)

        self.fallback_video_label = QLabel(
            "Встроенный видеоплеер недоступен.\n"
            "Нажмите «Открыть во внешнем плеере»."
        )
        self.fallback_video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fallback_video_label.setWordWrap(True)
        self.fallback_video_label.setStyleSheet(
            "background:#101217;border:1px solid #2b303a;border-radius:8px;"
        )
        self.preview_stack.addWidget(self.fallback_video_label)

        left.addWidget(self.preview_stack, 1)

        playback = QHBoxLayout()
        self.play_btn = QPushButton("Пауза")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_playback)
        self.open_btn = QPushButton("Открыть во внешнем плеере")
        self.open_btn.clicked.connect(self._open_external)
        self.file_info_label = QLabel("")
        self.file_info_label.setObjectName("hint")
        self.file_info_label.setTextFormat(Qt.TextFormat.PlainText)
        self.file_info_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        playback.addWidget(self.play_btn)
        playback.addWidget(self.open_btn)
        playback.addWidget(self.file_info_label, 1)
        left.addLayout(playback)

        time_row = QHBoxLayout()
        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setRange(0, 0)
        self.time_slider.setEnabled(False)
        self.time_slider.setToolTip(
            "Ползунок времени видео: перетащите, чтобы перейти к нужному моменту"
        )
        self.time_slider.valueChanged.connect(self._on_slider_value_changed)
        self.time_slider.sliderReleased.connect(self._seek_to_slider)
        self.time_label = QLabel("0:00 / 0:00")
        self.time_label.setObjectName("hint")
        self.time_label.setMinimumWidth(92)
        self.time_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        time_row.addWidget(self.time_slider, 1)
        time_row.addWidget(self.time_label)
        left.addLayout(time_row)

        self.nav_row = QHBoxLayout()
        self.btn_prev = QPushButton("← Назад")
        self.btn_prev.setToolTip("Предыдущий файл (Ctrl+← или ←)")
        self.btn_prev.clicked.connect(lambda: self._go(-1))
        self.btn_next = QPushButton("Далее →")
        self.btn_next.setToolTip("Следующий файл (Ctrl+→ или →)")
        self.btn_next.clicked.connect(lambda: self._go(1))
        self.position_label = QLabel("")
        self.nav_row.addWidget(self.btn_prev)
        self.nav_row.addWidget(self.position_label, 1, Qt.AlignmentFlag.AlignCenter)
        self.nav_row.addWidget(self.btn_next)
        left.addLayout(self.nav_row)

        body.addLayout(left, 1)

        panel = QWidget()
        panel.setObjectName("settingsCard")
        panel.setMinimumWidth(300)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(14, 12, 14, 12)
        panel_layout.setSpacing(8)

        self.model_label = QLabel("")
        self.model_label.setWordWrap(True)
        self.model_label.setObjectName("hint")
        panel_layout.addWidget(self.model_label)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)

        self.style_combo = QComboBox()
        self.style_combo.addItem("— не менять стиль —", "unknown")
        for style_id in STYLE_IDS:
            self.style_combo.addItem(
                STYLE_LABELS.get(style_id, style_id), style_id
            )
        form.addRow("Стиль:", self.style_combo)

        self.action_combo = QComboBox()
        self.action_combo.setMaxVisibleItems(18)
        self._populate_action_combo(False)
        self.action_combo.currentIndexChanged.connect(self._on_action_changed)
        form.addRow("Действие:", self.action_combo)

        self.detail_combo = QComboBox()
        self.detail_combo.setMaxVisibleItems(18)
        self.btn_add_detail = QPushButton("+")
        self.btn_add_detail.setFixedWidth(30)
        self.btn_add_detail.setToolTip(
            "Добавить своё уточнение к выбранному действию "
            "(например, nude для walk с признаком NSFW)"
        )
        self.btn_add_detail.clicked.connect(self._add_detail_option)
        detail_row = QWidget()
        detail_layout = QHBoxLayout(detail_row)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(4)
        detail_layout.addWidget(self.detail_combo, 1)
        detail_layout.addWidget(self.btn_add_detail)
        form.addRow("Уточнение:", detail_row)
        self._populate_detail_combo("unknown")

        self.view_combo = QComboBox()
        self.view_combo.setMaxVisibleItems(18)
        self.btn_add_view = QPushButton("+")
        self.btn_add_view.setFixedWidth(30)
        self.btn_add_view.setToolTip("Добавить свой вид/ракурс в условный список")
        self.btn_add_view.clicked.connect(self._add_view_option)
        view_row = QWidget()
        view_layout = QHBoxLayout(view_row)
        view_layout.setContentsMargins(0, 0, 0, 0)
        view_layout.setSpacing(4)
        view_layout.addWidget(self.view_combo, 1)
        view_layout.addWidget(self.btn_add_view)
        form.addRow("Вид:", view_row)
        self._populate_view_combo("unknown")

        self.nsfw_check = QCheckBox("NSFW-контент")
        self.nsfw_check.toggled.connect(self._on_nsfw_toggled)
        form.addRow("NSFW:", self.nsfw_check)
        self.detail_combo.currentIndexChanged.connect(self._on_detail_changed)
        panel_layout.addLayout(form)

        self.example_state_label = QLabel("")
        self.example_state_label.setObjectName("hint")
        self.example_state_label.setWordWrap(True)
        panel_layout.addWidget(self.example_state_label)

        self.save_btn = QPushButton("Сохранить и обучить")
        self.save_btn.setObjectName("primary")
        self.save_btn.setToolTip(
            "Сохранить пример и обучить адаптеры (Ctrl+Enter или Enter)"
        )
        self.save_btn.clicked.connect(lambda: self._save_current())
        panel_layout.addWidget(self.save_btn)

        self.history_btn = QPushButton("История обучения")
        self.history_btn.setToolTip(
            "Посмотреть изменения примеров обучения и при необходимости "
            "откатить их (Ctrl+H)"
        )
        self.history_btn.clicked.connect(self._open_history)
        panel_layout.addWidget(self.history_btn)

        self.diag_btn = QPushButton("Точность и влияние")
        self.diag_btn.setToolTip(
            "Кросс-валидация адаптеров и какие файлы текущей папки изменятся "
            "(Ctrl+T)"
        )
        self.diag_btn.clicked.connect(self._open_diagnostics)
        panel_layout.addWidget(self.diag_btn)

        self.apply_btn = QPushButton("Применить к текущей папке")
        self.apply_btn.setToolTip(
            "Пересчитать метки и сеты текущей папки с учётом обучения"
        )
        self.apply_btn.clicked.connect(self._apply_to_current)
        panel_layout.addWidget(self.apply_btn)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Показывать:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("Все файлы", "all")
        self.filter_combo.addItem("Только видео", "video")
        self.filter_combo.addItem("Только фото", "photo")
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self.filter_combo, 1)
        panel_layout.addLayout(filter_row)

        self.queue_check = QCheckBox("Очередь активного обучения")
        self.queue_check.setToolTip(
            "Сначала показывать файлы без примера, где модель меньше всего "
            "уверена в стиле, действии или NSFW — они дают больше всего "
            "пользы для обучения"
        )
        self.queue_check.toggled.connect(self._on_queue_toggled)
        panel_layout.addWidget(self.queue_check)

        self.status_label = QLabel(
            "Выберите правильные стиль/действие и нажмите «Сохранить и обучить». "
            "Модель запоминает пример и подстраивает распознавание похожих файлов.\n"
            "Горячие клавиши: Ctrl+←/→ или ←/→ — файлы, Ctrl+Enter — сохранить, "
            "Пробел — видео/далее, Ctrl+H — история, Ctrl+T — точность."
        )
        self.status_label.setObjectName("hint")
        self.status_label.setWordWrap(True)
        panel_layout.addWidget(self.status_label)
        panel_layout.addStretch(1)

        panel_scroll = QScrollArea()
        panel_scroll.setObjectName("trainingPanel")
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setFixedWidth(360)
        panel_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel_scroll.setStyleSheet("QScrollArea#trainingPanel { border: none; background: transparent; }")
        panel_scroll.setWidget(panel)
        body.addWidget(panel_scroll, 0)
        root.addLayout(body, 1)

    # ---------- загрузка и навигация ----------

    def load_analysis(self, analysis, start_index: int | None = None) -> None:
        self.analysis = analysis
        self._update_examples_count()
        self.filter_combo.blockSignals(True)
        self.filter_combo.setCurrentIndex(0)
        self.filter_combo.blockSignals(False)
        self.queue_check.blockSignals(True)
        self.queue_check.setChecked(False)
        self.queue_check.blockSignals(False)
        self._rebuild_indices(preferred=start_index)

    def _update_examples_count(self) -> None:
        count = self.store.count()
        self.examples_label.setText(f"Сохранено примеров: {count}")

    def _rebuild_indices(
        self, preferred: int | None = None, start_first: bool = False
    ) -> None:
        current_index = None
        if self.indices and 0 <= self.pos < len(self.indices):
            current_index = self.indices[self.pos]
        if preferred is None and not start_first:
            preferred = current_index
        if self.analysis is None:
            self.indices = []
            self.pos = 0
            self._show_index()
            return
        mode = self.filter_combo.currentData() or "all"
        indices = []
        for index, photo in enumerate(self.analysis.photos):
            if mode == "video" and not photo.is_video:
                continue
            if mode == "photo" and photo.is_video:
                continue
            indices.append(index)
        if self.queue_check.isChecked():
            ranked = rank_active_learning(
                self.analysis.photos,
                indices=indices,
                labelled_keys=self.store.example_keys(),
            )
            indices = [index for index, _info in ranked]
        self.indices = indices
        if not indices:
            self.pos = 0
        elif start_first:
            self.pos = 0
        elif preferred is not None and preferred in indices:
            self.pos = indices.index(preferred)
        else:
            self.pos = min(self.pos, len(indices) - 1)
            if self.pos < 0:
                self.pos = 0
        self._show_index()

    def _on_filter_changed(self, *_args) -> None:
        self._rebuild_indices()

    def _on_queue_toggled(self, checked: bool) -> None:
        self._rebuild_indices(preferred=-1, start_first=True)
        if checked:
            self.status_label.setText(
                "Очередь активного обучения: сначала файлы без примера, где "
                "модель меньше всего уверена."
            )
        else:
            self.status_label.setText(
                "Обычный порядок файлов. Очередь обучения выключена."
            )

    def _current_photo(self):
        if self.analysis is None or not self.indices:
            return None
        if not (0 <= self.pos < len(self.indices)):
            return None
        return self.analysis.photos[self.indices[self.pos]]

    def _go(self, delta: int) -> None:
        if not self.indices:
            return
        if delta > 0 and self._has_unsaved_changes():
            if not self._save_current(silent=True):
                return
        new_pos = max(0, min(len(self.indices) - 1, self.pos + int(delta)))
        if new_pos == self.pos:
            return
        self.pos = new_pos
        self._show_index()

    def _populate_action_combo(
        self,
        nsfw: bool,
        desired: str | None = None,
        keep_action: str | None = None,
    ) -> None:
        if desired is None:
            desired = self.action_combo.currentData()
        catalog = get_action_catalog()
        self.action_combo.blockSignals(True)
        self.action_combo.clear()
        self.action_combo.addItem("— не действие —", "unknown")
        for item in catalog.items:
            if bool(item.get("nsfw", False)) != bool(nsfw):
                continue
            self.action_combo.addItem(
                f"{item['label']} ({item['id']})", item["id"]
            )
        # Сохранённая комбинация «SFW-действие + NSFW-уточнение»
        # (например, walk + nude) должна оставаться доступной для правки.
        if (
            keep_action
            and keep_action != "unknown"
            and self.action_combo.findData(str(keep_action)) < 0
        ):
            for item in catalog.items:
                if item["id"] == keep_action:
                    self.action_combo.addItem(
                        f"{item['label']} ({item['id']})", item["id"]
                    )
                    break
        index = -1
        if desired not in (None, ""):
            index = self.action_combo.findData(str(desired))
        if index < 0:
            index = 0
        self.action_combo.setCurrentIndex(index)
        self.action_combo.blockSignals(False)

    def _populate_detail_combo(
        self, action_id: str, desired: str | None = None
    ) -> None:
        if desired is None:
            desired = self.detail_combo.currentData()
        action_id = str(action_id or "unknown")
        self.detail_combo.blockSignals(True)
        self.detail_combo.clear()
        self.detail_combo.addItem("— не указано —", "unknown")
        for item in get_facets().details_for(action_id):
            suffix = " [NSFW]" if item.get("nsfw") else ""
            self.detail_combo.addItem(
                f"{item['label']} ({item['id']}){suffix}", item["id"]
            )
        if desired in (None, "", "unknown"):
            index = 0
        else:
            index = self.detail_combo.findData(str(desired))
            if index < 0:
                index = 0
        self.detail_combo.setCurrentIndex(index)
        self.detail_combo.setEnabled(True)
        self.btn_add_detail.setEnabled(action_id not in ("", "unknown"))
        self.detail_combo.blockSignals(False)

    def _populate_view_combo(self, desired: str | None = None) -> None:
        if desired is None:
            desired = self.view_combo.currentData()
        self.view_combo.blockSignals(True)
        self.view_combo.clear()
        self.view_combo.addItem("— не указано —", "unknown")
        for item in get_facets().views:
            self.view_combo.addItem(
                f"{item['label']} ({item['id']})", item["id"]
            )
        if desired in (None, "", "unknown"):
            index = 0
        else:
            index = self.view_combo.findData(str(desired))
            if index < 0:
                index = 0
        self.view_combo.setCurrentIndex(index)
        self.view_combo.blockSignals(False)

    def _on_action_changed(self, *_args) -> None:
        if self._syncing_controls:
            return
        action = str(self.action_combo.currentData() or "unknown")
        self._populate_detail_combo(action)

    def _on_detail_changed(self, *_args) -> None:
        if self._syncing_controls:
            return
        action = str(self.action_combo.currentData() or "unknown")
        detail = str(self.detail_combo.currentData() or "unknown")
        if get_facets().detail_is_nsfw(action, detail) and not self.nsfw_check.isChecked():
            self._syncing_controls = True
            self.nsfw_check.setChecked(True)
            self._syncing_controls = False
            self.status_label.setText(
                "Выбрано NSFW-уточнение — галка NSFW включена автоматически."
            )

    def _on_nsfw_toggled(self, checked: bool) -> None:
        if self._syncing_controls:
            return
        current_action = str(self.action_combo.currentData() or "unknown")
        detail = str(self.detail_combo.currentData() or "unknown")
        keep_action = None
        if checked and get_facets().detail_is_nsfw(current_action, detail):
            keep_action = current_action
        self._syncing_controls = True
        self._populate_action_combo(
            bool(checked), desired=current_action, keep_action=keep_action
        )
        selected_action = str(self.action_combo.currentData() or "unknown")
        if selected_action != current_action:
            self._populate_detail_combo(selected_action)
        self._syncing_controls = False

    def _add_detail_option(self) -> None:
        action = str(self.action_combo.currentData() or "unknown")
        if action == "unknown":
            QMessageBox.information(
                self,
                "Новое уточнение",
                "Сначала выберите действие (например, walk или sex), "
                "затем можно добавить к нему своё уточнение.",
            )
            return
        dialog = AddFacetDialog(self, "Новое уточнение", show_nsfw=True)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_data is None:
            return
        detail_id, label, nsfw = dialog.result_data
        try:
            info = get_facets().add_detail(action, detail_id, label, nsfw)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Не удалось добавить", str(exc))
            return
        self._populate_detail_combo(action, desired=info["id"])
        if info.get("nsfw") and not self.nsfw_check.isChecked():
            self._syncing_controls = True
            self.nsfw_check.setChecked(True)
            self._syncing_controls = False
        self.status_label.setText(
            f"Добавлено уточнение «{info['label']}» ({info['id']}) для действия "
            f"{action}" + (" — NSFW включается автоматически." if info.get("nsfw") else ".")
        )

    def _add_view_option(self) -> None:
        dialog = AddFacetDialog(self, "Новый вид", show_nsfw=False)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.result_data is None:
            return
        view_id, label, _nsfw = dialog.result_data
        try:
            info = get_facets().add_view(view_id, label)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Не удалось добавить", str(exc))
            return
        self._populate_view_combo(desired=info["id"])
        self.status_label.setText(
            f"Добавлен вид «{info['label']}» ({info['id']})."
        )

    def _has_unsaved_changes(self) -> bool:
        if self._current_photo() is None:
            return False
        style = self.style_combo.currentData()
        style = style if style in STYLE_IDS else "unknown"
        action = str(self.action_combo.currentData() or "unknown")
        detail = str(self.detail_combo.currentData() or "unknown")
        view = str(self.view_combo.currentData() or "unknown")
        nsfw = bool(self.nsfw_check.isChecked())
        return (
            style != self._baseline_style
            or action != self._baseline_action
            or detail != self._baseline_detail
            or view != self._baseline_view
            or nsfw != self._baseline_nsfw
        )

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)

    # ---------- ползунок времени видео ----------

    def _reset_time_ui(self) -> None:
        self._updating_time_slider = True
        self.time_slider.setRange(0, 0)
        self.time_slider.setValue(0)
        self.time_slider.setEnabled(False)
        self._updating_time_slider = False
        self.time_label.setText("0:00 / 0:00")

    def _on_duration_changed(self, duration: int) -> None:
        value = max(0, int(duration))
        self._updating_time_slider = True
        self.time_slider.setRange(0, value)
        self.time_slider.setEnabled(value > 0)
        self._updating_time_slider = False
        self._update_time_label()

    def _on_position_changed(self, position: int) -> None:
        if not self.time_slider.isSliderDown():
            self._updating_time_slider = True
            self.time_slider.setValue(max(0, int(position)))
            self._updating_time_slider = False
        self._update_time_label()

    def _on_slider_value_changed(self, value: int) -> None:
        if self._updating_time_slider:
            return
        if self.time_slider.isSliderDown():
            self._update_time_label()
            return
        if self.player is not None:
            self.player.setPosition(int(value))
        self._update_time_label()

    def _seek_to_slider(self) -> None:
        if self.player is not None:
            self.player.setPosition(int(self.time_slider.value()))
        self._update_time_label()

    def _update_time_label(self) -> None:
        position = self.time_slider.value()
        duration = self.time_slider.maximum()
        self.time_label.setText(
            f"{format_duration(max(0, position) / 1000.0)} / "
            f"{format_duration(max(0, duration) / 1000.0)}"
        )

    def _ensure_player(self) -> bool:
        if self._player_checked:
            return self.player is not None and self.video_widget is not None
        self._player_checked = True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget

            self.player = QMediaPlayer(self)
            self.audio = QAudioOutput(self)
            self.audio.setVolume(0.5)
            self.player.setAudioOutput(self.audio)
            self.video_widget = QVideoWidget()
            self.video_widget.setMinimumSize(480, 360)
            self.video_widget.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            self.player.setVideoOutput(self.video_widget)
            self.player.errorOccurred.connect(self._on_player_error)
            self.player.durationChanged.connect(self._on_duration_changed)
            self.player.positionChanged.connect(self._on_position_changed)
            self.preview_stack.addWidget(self.video_widget)
        except Exception:
            log.exception("Не удалось создать встроенный видеоплеер")
            self.player = None
            self.audio = None
            self.video_widget = None

        return self.player is not None and self.video_widget is not None

    def _stop_media(self) -> None:
        self._image_key = None
        self._image_loader.clear_pending()
        if self.player is not None:
            try:
                self.player.stop()
                self.player.setSource(QUrl())
            except Exception:
                pass
        self._reset_time_ui()

    def _on_image_ready(self, key: tuple, data: bytes) -> None:
        if key != self._image_key:
            return
        pixmap = QPixmap()
        if data:
            pixmap.loadFromData(data, "PNG")
        self.image_preview.set_image(pixmap)

    def _model_text(self, photo, saved: bool = False) -> str:
        score = float(getattr(photo, "nsfw_score", 0.0) or 0.0)
        parts = [f"{score:.2f}"]
        model_score = float(getattr(photo, "nsfw_model_score", 0.0) or 0.0)
        if model_score > 0.0:
            parts.append(f"Falconsai {model_score:.2f}")
        zero = getattr(photo, "nsfw_zeroshot_score", None)
        if zero is not None:
            parts.append(f"zero-shot {float(zero):.2f}")
        vlm_score = getattr(photo, "nsfw_vlm_score", None)
        if vlm_score is not None:
            parts.append(f"VLM {float(vlm_score):.2f}")
        clothing_label = str(
            getattr(photo, "clothing_color_label", "—") or "—"
        )
        text = (
            "Сейчас модель считает:\n"
            f"Стиль: {photo.style_label}  ·  Действие: {photo.action_label}\n"
            f"Уточнение: {getattr(photo, 'action_detail_label', '—') or '—'}  ·  "
            f"Вид: {getattr(photo, 'view_label', '—') or '—'}\n"
            f"Цвет одежды: {clothing_label}\n"
            f"Текст на фото: {'есть' if getattr(photo, 'has_text', False) else 'нет'}\n"
            f"NSFW: {'да' if photo.nsfw else 'нет'} ({', '.join(parts)})"
        )
        alpha = float(getattr(photo, "adapter_alpha", 0.0) or 0.0)
        if alpha > 0.0:
            text += f"\nОбучение: применено (вес до {alpha:.2f})"
        else:
            text += "\nОбучение: не применено (похожесть на примеры ниже порога)"
        if self.queue_check.isChecked():
            info = active_learning_score(photo, labelled=saved)
            parts = [
                f"Неуверенность: {int(round(info.score * 100))}%",
                f"стиль {int(round(info.style * 100))}%",
            ]
            if photo.is_video or info.action > 0.0:
                parts.append(f"действие {int(round(info.action * 100))}%")
            parts.append(f"NSFW {int(round(info.nsfw * 100))}%")
            text += "\n" + " · ".join(parts)
        return text

    def _show_index(self) -> None:
        photo = self._current_photo()
        self._stop_media()
        if photo is None:
            self.image_preview.clear_image()
            self.preview_stack.setCurrentWidget(self.image_preview)
            self.file_info_label.setText("Нет файлов для обучения")
            self.position_label.setText("0 / 0")
            self.model_label.setText("")
            self.example_state_label.setText("")
            self.play_btn.setEnabled(False)
            self.open_btn.setEnabled(False)
            self.save_btn.setEnabled(False)
            self.btn_prev.setEnabled(False)
            self.btn_next.setEnabled(False)
            return

        self.position_label.setText(
            f"{self.pos + 1} / {len(self.indices)}"
        )
        kind = "видео" if photo.is_video else "фото"
        if photo.is_video and photo.duration:
            kind += f" · {format_duration(photo.duration)}"
        self.file_info_label.setText(f"{photo.path.name} · {kind}")
        self.file_info_label.setToolTip(str(photo.path))
        saved = self.store.has_example(photo.cache_key)
        self.model_label.setText(self._model_text(photo, saved=saved))
        self._syncing_controls = True
        style_value = photo.style if photo.style in STYLE_IDS else "unknown"
        self._set_combo_data(self.style_combo, style_value)
        expected_nsfw = bool(photo.nsfw)
        self.nsfw_check.blockSignals(True)
        self.nsfw_check.setChecked(expected_nsfw)
        self.nsfw_check.blockSignals(False)
        action_value = photo.action if photo.action else "unknown"
        detail_value = getattr(photo, "action_detail", "unknown") or "unknown"
        view_value = getattr(photo, "view", "unknown") or "unknown"
        keep_action = None
        if expected_nsfw and get_facets().detail_is_nsfw(action_value, detail_value):
            keep_action = action_value
        self._populate_action_combo(
            expected_nsfw, desired=action_value, keep_action=keep_action
        )
        selected_action = str(self.action_combo.currentData() or "unknown")
        self._populate_detail_combo(selected_action, desired=detail_value)
        self._populate_view_combo(desired=view_value)
        self._syncing_controls = False
        self._baseline_style = style_value
        self._baseline_action = selected_action
        self._baseline_detail = str(
            self.detail_combo.currentData() or "unknown"
        )
        self._baseline_view = str(self.view_combo.currentData() or "unknown")
        self._baseline_nsfw = expected_nsfw
        self.example_state_label.setText(
            "Этот файл уже есть в примерах — можно пересохранить с новыми метками."
            if saved
            else "Примера для этого файла ещё нет."
        )
        self.play_btn.setEnabled(False)
        self.open_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.btn_prev.setEnabled(self.pos > 0)
        self.btn_next.setEnabled(self.pos < len(self.indices) - 1)

        if photo.is_video:
            if self._ensure_player():
                self.preview_stack.setCurrentWidget(self.video_widget)
                self.player.setSource(QUrl.fromLocalFile(str(photo.path)))
                self.player.play()
                self.play_btn.setEnabled(True)
                self.play_btn.setText("Пауза")
            else:
                self.fallback_video_label.setText(
                    "Встроенный видеоплеер недоступен.\n\n"
                    f"{photo.path.name}\n\n"
                    "Нажмите «Открыть во внешнем плеере»."
                )
                self.preview_stack.setCurrentWidget(self.fallback_video_label)
        else:
            self.preview_stack.setCurrentWidget(self.image_preview)
            self.image_preview.clear_image()
            self.image_preview.setText("Загрузка изображения…")
            key = self._image_loader.key(photo.path, 2048)
            self._image_key = key
            data = self._image_loader.request(key, photo.path, 2048)
            if data or self._image_loader.failed(key):
                self._on_image_ready(key, data)

    def _toggle_playback(self) -> None:
        if self.player is None:
            return
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            state = self.player.playbackState()
            if state == QMediaPlayer.PlaybackState.PlayingState:
                self.player.pause()
                self.play_btn.setText("Играть")
            elif state == QMediaPlayer.PlaybackState.PausedState:
                self.player.play()
                self.play_btn.setText("Пауза")
            else:
                self.player.setPosition(0)
                self.player.play()
                self.play_btn.setText("Пауза")
        except Exception:
            log.exception("Ошибка управления воспроизведением")

    def _on_player_error(self, *_args) -> None:
        photo = self._current_photo()
        log.warning(
            "Ошибка встроенного плеера для %s: %s",
            photo.path.name if photo else "?",
            _args,
        )
        self.play_btn.setEnabled(False)
        self.status_label.setText(
            "Встроенный плеер не смог открыть видео — нажмите "
            "«Открыть во внешнем плеере»."
        )

    def _open_external(self) -> None:
        photo = self._current_photo()
        if photo is None:
            return
        try:
            os.startfile(str(photo.path))
        except OSError as exc:
            QMessageBox.warning(self, "Не удалось открыть файл", str(exc))

    # ---------- история / диагностика обучения ----------

    def _open_diagnostics(self) -> None:
        dialog = TrainingDiagnosticsDialog(
            self,
            self.store,
            analysis=self.analysis,
            on_apply=self._apply_to_current,
            on_retrained=self._on_adapter_retrained,
        )
        dialog.exec()

    def _on_adapter_retrained(self) -> None:
        self._update_examples_count()
        self.changed.emit()
        self.status_label.setText(
            "Адаптер переобучен. Нажмите «Применить к текущей папке» "
            "или вернитесь к сетам — сеты пересчитаются."
        )

    def _apply_to_current(self) -> None:
        if self.analysis is None:
            self.status_label.setText("Нет открытого анализа для применения")
            return
        self.changed.emit()
        self.apply_requested.emit()

    def _open_history(self) -> None:
        dialog = TrainingHistoryDialog(
            self, self.store, on_changed=self._on_history_changed
        )
        dialog.exec()

    def _on_history_changed(self) -> None:
        self._update_examples_count()
        current_index = None
        if self.indices and 0 <= self.pos < len(self.indices):
            current_index = self.indices[self.pos]
        self._rebuild_indices(preferred=current_index)
        self.changed.emit()
        self.status_label.setText(
            "История обучения изменена — примеры и адаптер восстановлены."
        )

    # ---------- сохранение и обучение ----------

    def _save_current(self, silent: bool = False) -> bool:
        photo = self._current_photo()
        if photo is None:
            return False
        style = self.style_combo.currentData()
        style = style if style in STYLE_IDS else None
        action = str(self.action_combo.currentData() or "unknown")
        detail = str(self.detail_combo.currentData() or "unknown")
        view = str(self.view_combo.currentData() or "unknown")
        facets = get_facets()
        auto_nsfw = facets.detail_is_nsfw(action, detail)
        nsfw = bool(self.nsfw_check.isChecked()) or auto_nsfw
        if nsfw and not self.nsfw_check.isChecked():
            self._syncing_controls = True
            self.nsfw_check.setChecked(True)
            self._syncing_controls = False
        embedding = mean_semantic_embedding(photo)
        if embedding is None:
            message = (
                "Для этого файла не найден смысловой вектор. "
                "Пересканируйте папку и попробуйте снова."
            )
            if silent:
                self.status_label.setText(message)
            else:
                QMessageBox.warning(self, "Нет эмбеддинга", message)
            return False
        self.status_label.setText("Сохраняю пример и обучаю адаптер…")
        try:
            self.store.upsert(
                photo,
                embedding,
                style,
                action,
                nsfw,
                action_detail=detail if detail != "unknown" else None,
                view=view if view != "unknown" else None,
            )
            adapter = self.store.train()
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка обучения")
            if not silent:
                QMessageBox.critical(
                    self, "Ошибка обучения",
                    f"Не удалось обучить модель:\n{exc}",
                )
            self.status_label.setText("Ошибка обучения")
            return False

        catalog = get_action_catalog()
        photo.style = style or "unknown"
        photo.style_label = STYLE_LABELS.get(photo.style, "—")
        photo.style_confidence = 1.0 if style else 0.0
        photo.style_probs = None
        photo.action = action
        photo.action_label = catalog.label(action)
        photo.action_confidence = 1.0
        photo.action_probs = None
        photo.extra_actions = []
        photo.action_detail = detail if detail != "unknown" else "unknown"
        photo.action_detail_label = facets.detail_label(
            photo.action, photo.action_detail
        )
        photo.view = view if view != "unknown" else "unknown"
        photo.view_label = facets.view_label(photo.view)
        photo.nsfw = nsfw
        photo.nsfw_score = 1.0 if nsfw else 0.0
        self._baseline_style = style or "unknown"
        self._baseline_action = action
        self._baseline_detail = photo.action_detail
        self._baseline_view = photo.view
        self._baseline_nsfw = nsfw

        self._update_examples_count()
        count = self.store.count()
        heads = []
        if adapter is not None:
            if adapter.style is not None:
                heads.append("стиль")
            if adapter.action is not None:
                heads.append("действия")
            if adapter.nsfw is not None:
                heads.append("NSFW")
            if getattr(adapter, "detail", None) is not None:
                heads.append("уточнение")
            if getattr(adapter, "view", None) is not None:
                heads.append("вид")
        self.model_label.setText(self._model_text(photo, saved=True))
        self.example_state_label.setText(
            "Этот файл уже есть в примерах — можно пересохранить с новыми метками."
        )
        self.status_label.setText(
            f"Сохранено. Примеров: {count}. "
            f"Обучены адаптеры: {', '.join(heads) if heads else '—'}. "
            "Похожие файлы будут учитывать этот пример."
        )
        log.info(
            "Обучение: сохранён пример %s (стиль=%s, действие=%s, "
            "уточнение=%s, вид=%s, nsfw=%s)",
            photo.path.name,
            style,
            action,
            photo.action_detail,
            photo.view,
            nsfw,
        )
        self.changed.emit()
        return True

    def stop(self) -> None:
        self._stop_media()
