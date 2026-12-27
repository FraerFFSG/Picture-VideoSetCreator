from __future__ import annotations

import html
import copy
import json
import logging
import os
import re
import time
from datetime import date
from pathlib import Path

from PySide6.QtCore import QByteArray, QMimeData, QSignalBlocker, Qt, QTimer, QSize
from PySide6.QtGui import (
    QBrush,
    QColor,
    QDrag,
    QIcon,
    QImage,
    QKeySequence,
    QCursor,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from core.action import default_action_items, get_action_catalog
from core.checkpoint import describe_checkpoint, read_checkpoint
from core.clothing import set_color_fields_from_photos
from core.config import CONFIG_DIR, Settings, load_settings, save_settings
from core.facets import default_facets, get_facets
from core.models import Analysis, PhotoSet
from core.manual_edits import ManualEdits, layout as manual_layout
from core.file_identity import normalized_path
from core.move_history import latest_move
from core.mover import plan_set_moves
from core.name_words import default_name_words, get_name_words
from core.naming import slugify, unique_name
from core.pipeline import ModelHub
from core.profiles import (
    all_profiles,
    delete_custom_profile,
    save_custom_profile,
)
from core.quality import QualityThresholds
from core.recycle import recycle_files
from core.style import STYLE_NAME_HINTS
from core.templates import (
    render_preview,
    render_set_path,
    validate_name_template,
    validate_path_template,
)
from core.video import available as ffmpeg_available, format_duration
from core.vlm import close_vlm, vlm_status
from ui.lightbox import LightboxDialog
from ui.thumbnails import (
    AsyncThumbnailLoader,
    decorate_video_pixmap,
    placeholder_pixmap,
    thumbnail,
)
from ui.tools_dialogs import DuplicateDialog, QualityDialog
from ui.widgets import (
    PHOTO_MIME,
    FlowLayout,
    PhotoTile,
    SetTableWidget,
    ZoomListWidget,
    ZoomScrollArea,
)
from ui.training_page import TrainingPage
from ui.workers import AnalyzeWorker, MoveWorker, ReclusterWorker, RefineWorker, UndoMoveWorker

log = logging.getLogger(__name__)


def _media_title(photo) -> str:
    text = photo.path.name
    if photo.is_video:
        parts = ["видео", format_duration(photo.duration)]
        if photo.motion:
            parts.append(photo.motion)
        if photo.has_audio:
            parts.append("со звуком")
        text += "\n" + " · ".join(parts)
    return text


THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.40
VIDEO_THRESHOLD_MAX = 0.45
THRESHOLD_STEP = 0.01
HOVER_PREVIEW_MS = 2000
PREVIEW_PAGE_SIZE = 64
MEDIA_KEYS_ROLE = int(Qt.ItemDataRole.UserRole) + 1


def _threshold_to_slider(value: float, minimum: float = THRESHOLD_MIN) -> int:
    return int(round((float(value) - minimum) / THRESHOLD_STEP))


def _slider_to_threshold(position: int, minimum: float = THRESHOLD_MIN) -> float:
    return round(minimum + int(position) * THRESHOLD_STEP, 3)


def _photo_details(photo) -> str:
    lines = []
    if getattr(photo, "manual_labels", False):
        lines.append("Метки: подтверждены вручную")
    if photo.style_label and photo.style_label != "—":
        lines.append(f"Стиль: {photo.style_label}")
    if photo.action_label and photo.action_label != "—":
        lines.append(f"Действие: {photo.action_label}")
    extra_labels = []
    for action_id in getattr(photo, "extra_actions", []) or []:
        label = get_action_catalog().label(str(action_id))
        if (
            label not in ("", "—")
            and label != photo.action_label
            and label not in extra_labels
        ):
            extra_labels.append(label)
    if extra_labels:
        lines.append("Также: " + ", ".join(extra_labels))
    detail_label = getattr(photo, "action_detail_label", "")
    if detail_label and detail_label != "—":
        lines.append(f"Уточнение: {detail_label}")
    view_label = getattr(photo, "view_label", "")
    if view_label and view_label != "—":
        lines.append(f"Вид: {view_label}")
    clothing_label = getattr(photo, "clothing_color_label", "")
    if clothing_label and clothing_label != "—":
        lines.append(f"Цвет одежды: {clothing_label}")
    if getattr(photo, "has_text", False):
        lines.append(
            f"Текст на фото: есть (строк: {int(getattr(photo, 'text_lines', 0) or 0)})"
        )
    score = float(getattr(photo, "nsfw_score", 0.0) or 0.0)
    threshold = float(getattr(photo, "nsfw_threshold", 0.50) or 0.50)
    nsfw_parts = [f"итог {score:.2f}", f"порог {threshold:.2f}"]
    model_score = float(getattr(photo, "nsfw_model_score", 0.0) or 0.0)
    if model_score > 0.0:
        nsfw_parts.append(f"Falconsai {model_score:.2f}")
    zero = getattr(photo, "nsfw_zeroshot_score", None)
    if zero is not None:
        nsfw_parts.append(f"zero-shot {float(zero):.2f}")
    vlm_score = getattr(photo, "nsfw_vlm_score", None)
    if vlm_score is not None:
        nsfw_parts.append(f"VLM {float(vlm_score):.2f}")
    alpha = float(getattr(photo, "adapter_alpha", 0.0) or 0.0)
    if alpha > 0.0:
        nsfw_parts.append(f"адаптер до {alpha:.2f}")
    lines.append(
        f"NSFW: {'да' if getattr(photo, 'nsfw', False) else 'нет'} "
        f"({', '.join(nsfw_parts)})"
    )
    if alpha > 0.0:
        lines.append(f"Обучение: применено (вес {alpha:.2f})")
    if photo.theme_label and photo.theme_label != "—":
        text = photo.theme_label
        if photo.pose_label:
            text += f" · {photo.pose_label}"
        lines.append(text)
    elif photo.pose_label:
        lines.append(photo.pose_label)
    return "".join(f"\n{line}" for line in lines)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.settings = load_settings()
        self.hub = ModelHub()
        self.analysis: Analysis | None = None
        self.folder: Path | None = None
        self.worker = None
        self._refine_worker = None
        self._refine_generation = 0
        self._refine_requested = False
        self._closing = False
        self._manual_baseline = None
        self._manual_edits = None
        self._manual_undo = []
        self._manual_redo = []
        self._search_text_cache = {}
        self._uncertain_cache = {}
        self._unchecked_media: set[str] = set()
        self._selection_folder = ""
        self._updating = False
        self._preview_pixmaps: list[QPixmap] = []
        self._started_at = 0.0
        self._pending_recluster = False
        self._pending_force_themes = False
        self._force_themes_next = False
        self._actions_loading = False
        self._actions_dirty = False
        self._words_loading = False
        self._words_dirty = False
        self._facets_loading = False
        self._facets_dirty = False
        self._facets_current_action = ""
        self._facets_draft_details: dict[str, list[dict]] = {}
        self._facets_draft_views: list[dict] = []
        self._training_changed = False
        self._preview_tile = max(
            48, min(160, int(getattr(self.settings, "preview_tile_size", 84) or 84))
        )
        self._leftover_tile = max(
            44,
            min(
                140,
                int(getattr(self.settings, "leftover_tile_size", 72) or 72),
            ),
        )
        self._table_icon = 32
        self._preview_tiles: list[PhotoTile] = []
        self._preview_keys: list[tuple] = []
        self._preview_page = 0
        self._preview_total = 0
        self._preview_context = None
        self._leftover_keys: dict[int, tuple] = {}
        self._leftover_items = {}
        self._leftover_by_key = {}
        self._leftover_folder = None
        self._last_tile: PhotoTile | None = None
        self._user_split = False
        self._thumb_loader = AsyncThumbnailLoader(self, max_threads=2)
        self._thumb_loader.ready.connect(self._on_async_thumb_ready)

        self.setWindowTitle("PictureSetFinder — раскладка фото по сетам")
        self.resize(1120, 780)
        self.setMinimumSize(920, 640)

        self._build_ui()
        self._panel_save_timer = QTimer(self)
        self._panel_save_timer.setSingleShot(True)
        self._panel_save_timer.setInterval(400)
        self._panel_save_timer.timeout.connect(self._save_panel_layout)
        geometry_b64 = str(
            getattr(self.settings, "window_geometry", "") or ""
        ).strip()
        if geometry_b64:
            try:
                self.restoreGeometry(
                    QByteArray.fromBase64(geometry_b64.encode("ascii"))
                )
            except Exception:
                log.warning("Не удалось восстановить положение окна")
        self._hover_timer = QTimer(self)
        self._hover_timer.setSingleShot(True)
        self._hover_timer.setInterval(HOVER_PREVIEW_MS)
        self._hover_timer.timeout.connect(self._hover_preview_timeout)
        self._hover_media_index: int | None = None
        self._hover_source: str | None = None
        self._load_settings_to_ui()
        self._leftover_timer = QTimer(self)
        self._leftover_timer.setSingleShot(True)
        self._leftover_timer.setInterval(30)
        self._leftover_timer.timeout.connect(self._load_visible_leftovers)
        self.leftovers_list.verticalScrollBar().valueChanged.connect(lambda _: self._leftover_timer.start())
        self.leftovers_list.viewport_changed.connect(self._leftover_timer.start)
        self._set_busy(False)
        self._update_preview()
        self._refresh_leftovers()
        self._fit_panels()
        self._restore_panel_layout()

        if self.settings.last_folder:
            candidate = Path(self.settings.last_folder)
            if candidate.is_dir():
                self.folder = candidate
                self.path_edit.setText(str(candidate))
                self.btn_open.setEnabled(True)
        self._update_duplicate_button()

        self._recluster_timer = QTimer(self)
        self._recluster_timer.setSingleShot(True)
        self._recluster_timer.setInterval(500)
        self._recluster_timer.timeout.connect(self._apply_and_recluster)

        QShortcut(QKeySequence.StandardKey.Open, self).activated.connect(
            self._pick_folder
        )
        QShortcut(QKeySequence("F5"), self).activated.connect(self.start_scan)
        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self._undo_manual)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self).activated.connect(self._redo_manual)
        space_shortcut = QShortcut(QKeySequence("Space"), self.table)
        space_shortcut.setContext(
            Qt.ShortcutContext.WidgetWithChildrenShortcut
        )
        space_shortcut.activated.connect(self._open_lightbox)
        QShortcut(QKeySequence("Ctrl+F"), self).activated.connect(
            self._focus_filter_edit
        )
        QShortcut(QKeySequence("Alt+Left"), self).activated.connect(
            lambda: self._change_preview_page(-1)
        )
        QShortcut(QKeySequence("Alt+Right"), self).activated.connect(
            lambda: self._change_preview_page(1)
        )

    # ---------- построение окна ----------

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 10, 12, 8)
        root.setSpacing(6)

        self.pages = QStackedWidget()
        self.main_page = QWidget()
        main = QVBoxLayout(self.main_page)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.path_edit = QLineEdit()
        self.path_edit.setReadOnly(True)
        self.path_edit.setFixedHeight(28)
        self.path_edit.setPlaceholderText("Папка с фотографиями не выбрана")
        self.btn_pick = QPushButton("Папка…")
        self.btn_pick.setObjectName("toolbar")
        self.btn_pick.setFixedHeight(28)
        self.btn_pick.setToolTip("Выбрать папку с фотографиями (Ctrl+O)")
        self.btn_pick.clicked.connect(self._pick_folder)
        self.btn_scan = QPushButton("Сканировать")
        self.btn_scan.setObjectName("primary")
        self.btn_scan.setFixedHeight(28)
        self.btn_scan.setMinimumWidth(110)
        self.btn_scan.clicked.connect(self.start_scan)
        self.btn_duplicates = QPushButton("Дубликаты")
        self.btn_duplicates.setObjectName("toolbar")
        self.btn_duplicates.setFixedHeight(28)
        self.btn_duplicates.setToolTip(
            "Найти точные копии файлов и похожие кадры в выбранной папке"
        )
        self.btn_duplicates.clicked.connect(self._open_duplicates_dialog)
        self.btn_training = QPushButton("Обучение")
        self.btn_training.setObjectName("toolbar")
        self.btn_training.setFixedHeight(28)
        self.btn_training.setToolTip(
            "Режим обучения: посмотреть файлы и исправить распознавание "
            "стиля/действия/NSFW на своих примерах"
        )
        self.btn_training.setEnabled(False)
        self.btn_training.clicked.connect(self._open_training_page)
        self.btn_settings = QPushButton("Настройки")
        self.btn_settings.setObjectName("toolbar")
        self.btn_settings.setFixedHeight(28)
        self.btn_settings.setToolTip("Параметры анализа")
        self.btn_settings.clicked.connect(self._show_settings)
        top.addWidget(self.path_edit, 1)
        top.addWidget(self.btn_pick)
        top.addWidget(self.btn_scan)
        top.addWidget(self.btn_duplicates)
        top.addWidget(self.btn_training)
        top.addWidget(self.btn_settings)
        main.addLayout(top)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText(
            "Поиск по сетам: имя, тема, действие, цвет одежды, стиль, NSFW, имена файлов…"
        )
        self.filter_edit.setClearButtonEnabled(True)
        self.filter_edit.setMinimumHeight(26)
        self._filter_timer = QTimer(self)
        self._filter_timer.setSingleShot(True)
        self._filter_timer.setInterval(120)
        self._filter_timer.timeout.connect(self._apply_table_filters)
        self.filter_edit.textChanged.connect(self._schedule_table_filters)
        filter_row.addWidget(self.filter_edit, 1)
        self.filter_nsfw_check = QCheckBox("NSFW")
        self.filter_nsfw_check.setToolTip("Показывать только NSFW-сеты")
        self.filter_nsfw_check.toggled.connect(self._apply_table_filters)
        self.filter_video_check = QCheckBox("Видео")
        self.filter_video_check.setToolTip("Показывать только сеты с видео")
        self.filter_video_check.toggled.connect(self._apply_table_filters)
        self.filter_text_check = QCheckBox("С текстом")
        self.filter_text_check.setToolTip(
            "Текст в средней части фото/кадра, включая облачки. Верхние и нижние подписи не учитываются."
        )
        self.filter_text_check.toggled.connect(self._apply_table_filters)
        self.filter_uncertain_check = QCheckBox("Неуверенные")
        self.filter_uncertain_check.setToolTip(
            "Сеты, где модель не уверена, спорный NSFW-скор или есть файлы, "
            "изменённые обучением"
        )
        self.filter_uncertain_check.toggled.connect(self._apply_table_filters)
        self.filter_reset_btn = QPushButton("Сбросить")
        self.filter_reset_btn.setObjectName("toolbar")
        self.filter_reset_btn.setFixedHeight(24)
        self.filter_reset_btn.clicked.connect(self._reset_table_filters)
        self.filter_info_label = QLabel("")
        self.filter_info_label.setObjectName("hint")
        filter_row.addWidget(self.filter_nsfw_check)
        filter_row.addWidget(self.filter_video_check)
        filter_row.addWidget(self.filter_text_check)
        filter_row.addWidget(self.filter_uncertain_check)
        filter_row.addWidget(self.filter_reset_btn)
        filter_row.addWidget(self.filter_info_label)
        main.addLayout(filter_row)

        self.table = SetTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [
                "✓",
                "Имя папки",
                "Тема",
                "Действие",
                "Файлы",
            ]
        )
        header = self.table.horizontalHeader()
        header.sectionClicked.connect(self._on_table_header_clicked)
        self.table.horizontalHeaderItem(0).setToolTip(
            "Нажмите, чтобы отметить или снять галочки со всех видимых строк"
        )
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 40)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 200)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(2, 125)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(3, 125)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(4, 60)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.itemSelectionChanged.connect(self._update_preview)
        self.table.itemSelectionChanged.connect(self._update_merge_button)
        self.table.itemSelectionChanged.connect(self._update_leftover_actions)
        self.table.photos_dropped.connect(self._on_photos_dropped)
        self.table.zoom_requested.connect(self._zoom_table)
        self.table.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.table.customContextMenuRequested.connect(
            self._table_context_menu
        )

        self.preview_group = QGroupBox("Предпросмотр сета")
        preview_group_layout = QVBoxLayout(self.preview_group)
        preview_group_layout.setContentsMargins(6, 8, 6, 6)
        preview_group_layout.setSpacing(4)
        self.preview_group.setMinimumWidth(250)
        self.preview_scroll = ZoomScrollArea()
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setObjectName("preview")
        self.preview_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.preview_scroll.viewport().setAutoFillBackground(False)
        self.preview_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.preview_scroll.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.preview_scroll.setToolTip(
            "Колесо — обычная прокрутка · кнопки −/+ — размер миниатюр · "
            "правая кнопка на фото — меню"
        )
        self.preview_inner = QWidget()
        self.preview_layout = FlowLayout(self.preview_inner, margin=4, spacing=6)
        self.preview_scroll.setWidget(self.preview_inner)
        preview_controls = QHBoxLayout()
        preview_controls.setContentsMargins(0, 0, 0, 0)
        preview_controls.setSpacing(4)
        self.preview_page_label = QLabel("")
        self.preview_page_label.setObjectName("hint")
        preview_controls.addWidget(self.preview_page_label)
        self.btn_preview_prev = QPushButton("‹")
        self.btn_preview_prev.setFixedSize(28, 24)
        self.btn_preview_prev.setToolTip("Предыдущие 64 файла (Alt+←)")
        self.btn_preview_prev.clicked.connect(lambda: self._change_preview_page(-1))
        self.btn_preview_next = QPushButton("›")
        self.btn_preview_next.setFixedSize(28, 24)
        self.btn_preview_next.setToolTip("Следующие 64 файла (Alt+→)")
        self.btn_preview_next.clicked.connect(lambda: self._change_preview_page(1))
        preview_controls.addWidget(self.btn_preview_prev)
        preview_controls.addWidget(self.btn_preview_next)
        preview_controls.addStretch(1)
        self.preview_size_label = QLabel(f"{self._preview_tile} px")
        self.preview_size_label.setObjectName("hint")
        self.btn_preview_minus = QPushButton("−")
        self.btn_preview_minus.setFixedSize(28, 24)
        self.btn_preview_minus.setToolTip(
            "Уменьшить миниатюры предпросмотра сета"
        )
        self.btn_preview_minus.clicked.connect(
            lambda: self._zoom_set_preview(-1)
        )
        self.btn_preview_plus = QPushButton("+")
        self.btn_preview_plus.setFixedSize(28, 24)
        self.btn_preview_plus.setToolTip(
            "Увеличить миниатюры предпросмотра сета"
        )
        self.btn_preview_plus.clicked.connect(
            lambda: self._zoom_set_preview(1)
        )
        preview_controls.addWidget(self.preview_size_label)
        preview_controls.addWidget(self.btn_preview_minus)
        preview_controls.addWidget(self.btn_preview_plus)
        preview_group_layout.addLayout(preview_controls)
        preview_group_layout.addWidget(self.preview_scroll, 1)

        self.leftovers_group = QGroupBox("Вне сетов")
        left_layout = QVBoxLayout(self.leftovers_group)
        left_layout.setContentsMargins(6, 4, 6, 6)
        left_layout.setSpacing(4)
        self.leftovers_list = ZoomListWidget()
        self.leftovers_list.setViewMode(QListView.ViewMode.IconMode)
        self.leftovers_list.setResizeMode(QListView.ResizeMode.Adjust)
        self.leftovers_list.setFlow(QListView.Flow.LeftToRight)
        self.leftovers_list.setMovement(QListView.Movement.Static)
        self.leftovers_list.setWrapping(True)
        self.leftovers_list.setUniformItemSizes(True)
        self.leftovers_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.leftovers_list.setLayoutMode(QListView.LayoutMode.Batched)
        self.leftovers_list.setBatchSize(256)
        self.leftovers_list.setIconSize(QSize(72, 72))
        self.leftovers_list.setGridSize(QSize(84, 84))
        self.leftovers_list.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.leftovers_list.setToolTip(
            "Колесо — обычная прокрутка · кнопки −/+ — размер миниатюр\n"
            "Правая кнопка на файле — меню (удалить в корзину и др.)\n"
            "Перетащите сюда миниатюры из предпросмотра сета, чтобы убрать их из сета"
        )
        self.leftovers_list.itemDoubleClicked.connect(
            self._assign_one_leftover
        )
        self.leftovers_list.itemEntered.connect(self._on_leftover_hovered)
        self.leftovers_list.hover_left.connect(self._on_leftover_hover_left)
        self.leftovers_list.photos_dropped.connect(
            self._on_photos_dropped_to_leftovers
        )
        self.leftovers_list.setContextMenuPolicy(
            Qt.ContextMenuPolicy.CustomContextMenu
        )
        self.leftovers_list.customContextMenuRequested.connect(
            self._leftover_context_menu
        )
        left_layout.addWidget(self.leftovers_list)

        left_controls = QHBoxLayout()
        left_controls.setSpacing(4)
        self.btn_add_to_set = QPushButton("В выбранный сет")
        self.btn_add_to_set.setToolTip("Добавить выбранные файлы в сет, выделенный в таблице сверху")
        self.btn_add_to_set.clicked.connect(self._assign_leftovers)
        self.btn_new_set = QPushButton("Новый сет")
        self.btn_new_set.clicked.connect(self._create_set_from_leftovers)
        self.btn_open_leftover = QPushButton("Открыть")
        self.btn_open_leftover.setToolTip("Открыть выбранный файл во внешней программе")
        self.btn_open_leftover.setEnabled(False)
        self.btn_open_leftover.clicked.connect(self._open_selected_leftover)
        self.leftovers_list.itemSelectionChanged.connect(
            self._update_leftover_actions
        )
        left_controls.addWidget(self.btn_add_to_set)
        left_controls.addWidget(self.btn_new_set)
        left_controls.addWidget(self.btn_open_leftover)
        left_controls.addStretch(1)
        self.leftover_size_label = QLabel(f"{self._leftover_tile} px")
        self.leftover_size_label.setObjectName("hint")
        self.btn_leftover_minus = QPushButton("−")
        self.btn_leftover_minus.setFixedSize(28, 24)
        self.btn_leftover_minus.setToolTip(
            "Уменьшить миниатюры в «Вне сетов»"
        )
        self.btn_leftover_minus.clicked.connect(
            lambda: self._zoom_leftovers(-1)
        )
        self.btn_leftover_plus = QPushButton("+")
        self.btn_leftover_plus.setFixedSize(28, 24)
        self.btn_leftover_plus.setToolTip(
            "Увеличить миниатюры в «Вне сетов»"
        )
        self.btn_leftover_plus.clicked.connect(
            lambda: self._zoom_leftovers(1)
        )
        left_controls.addWidget(self.leftover_size_label)
        left_controls.addWidget(self.btn_leftover_minus)
        left_controls.addWidget(self.btn_leftover_plus)
        for button in (self.btn_add_to_set, self.btn_new_set, self.btn_open_leftover):
            button.setObjectName("toolbar")
            button.setFixedHeight(24)
        left_layout.addLayout(left_controls)

        self.top_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.top_splitter.addWidget(self.table)
        self.top_splitter.addWidget(self.preview_group)
        self.top_splitter.setStretchFactor(0, 1)
        self.top_splitter.setStretchFactor(1, 0)
        self.top_splitter.setChildrenCollapsible(False)
        self.top_splitter.setSizes([720, 360])
        self.top_splitter.splitterMoved.connect(lambda *_: self._panel_save_timer.start())

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.addWidget(self.top_splitter)
        self.splitter.addWidget(self.leftovers_group)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.setSizes([500, 0])
        self.splitter.splitterMoved.connect(self._on_splitter_moved)
        main.addWidget(self.splitter, 1)

        bottom = QHBoxLayout()
        bottom.setSpacing(4)
        self.summary_label = QLabel("Выберите папку и запустите сканирование")
        self.summary_label.setObjectName("summary")
        self.status_label = QLabel("Готово")
        self.status_label.setObjectName("status")
        self.footer_info = QStackedWidget()
        self.footer_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.footer_info.setFixedHeight(28)
        for label in (self.summary_label, self.status_label):
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.footer_info.addWidget(label)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.setInterval(5000)
        self._status_timer.timeout.connect(
            lambda: self.footer_info.setCurrentWidget(self.summary_label)
        )
        self.btn_merge = QPushButton("Слить")
        self.btn_merge.setToolTip(
            "Объединить выделенные сеты (Ctrl/Shift) в первый из списка"
        )
        self.btn_merge.setEnabled(False)
        self.btn_merge.clicked.connect(self._merge_selected_sets)
        self.btn_logs = QPushButton("Логи")
        self.btn_logs.setToolTip(
            "Открыть папку с журналами: app.log, crash.log, move_log.txt"
        )
        self.btn_logs.clicked.connect(self._open_logs)
        self.btn_open = QPushButton("Открыть папку")
        self.btn_open.clicked.connect(self._open_folder)
        self.btn_move = QPushButton("Разложить")
        self.btn_move.setObjectName("primary")
        self.btn_move.clicked.connect(self._move_selected)
        bottom.addWidget(self.footer_info, 1)
        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.clicked.connect(self._cancel_worker)
        self.cancel_btn.hide()
        bottom.addWidget(self.cancel_btn)
        self.refine_cancel = QPushButton("Пропустить уточнение")
        self.refine_cancel.setToolTip("Фоновое уточнение VLM")
        self.refine_cancel.clicked.connect(self._stop_refinement)
        self.refine_cancel.hide()
        bottom.addWidget(self.refine_cancel)
        bottom.addWidget(self.btn_merge)
        bottom.addWidget(self.btn_logs)
        bottom.addWidget(self.btn_open)
        bottom.addWidget(self.btn_move)
        self.btn_undo_move = QPushButton("Отменить раскладку")
        self.btn_undo_move.setToolTip("Вернуть файлы последнего перемещения в этой папке")
        self.btn_undo_move.clicked.connect(self._undo_move)
        bottom.addWidget(self.btn_undo_move)
        for button in (self.cancel_btn, self.refine_cancel, self.btn_merge,
                       self.btn_logs, self.btn_open, self.btn_move, self.btn_undo_move):
            button.setFixedHeight(28)
            if button is not self.btn_move:
                button.setObjectName("toolbar")

        self.settings_page = QWidget()
        settings_page_layout = QVBoxLayout(self.settings_page)
        settings_page_layout.setContentsMargins(0, 0, 0, 0)
        settings_page_layout.setSpacing(8)

        settings_head = QHBoxLayout()
        title = QLabel("Настройки")
        title.setObjectName("pageTitle")
        settings_head.addWidget(title)
        settings_head.addStretch(1)
        self.btn_back = QPushButton("← К сетам")
        self.btn_back.setObjectName("toolbar")
        self.btn_back.setFixedHeight(28)
        self.btn_back.clicked.connect(self._show_sets)
        settings_head.addWidget(self.btn_back)
        settings_page_layout.addLayout(settings_head)

        self.settings_group = self._build_settings()
        self._inputs.extend(
            [
                self.filter_edit,
                self.filter_nsfw_check,
                self.filter_video_check,
                self.filter_text_check,
                self.filter_uncertain_check,
                self.filter_reset_btn,
                self.btn_preview_minus,
                self.btn_preview_plus,
                self.btn_preview_prev,
                self.btn_preview_next,
                self.btn_leftover_minus,
                self.btn_leftover_plus,
            ]
        )
        profile_row = QHBoxLayout()
        profile_row.setSpacing(6)
        profile_row.addWidget(QLabel("Профиль настроек:"))
        self.profile_combo = QComboBox()
        self.profile_combo.setMinimumWidth(190)
        self.profile_combo.currentIndexChanged.connect(
            self._on_profile_changed
        )
        profile_row.addWidget(self.profile_combo)
        self.btn_profile_apply = QPushButton("Применить")
        self.btn_profile_apply.setObjectName("toolbar")
        self.btn_profile_apply.setFixedHeight(26)
        self.btn_profile_apply.clicked.connect(self._apply_selected_profile)
        self.btn_profile_save = QPushButton("Сохранить как…")
        self.btn_profile_save.setObjectName("toolbar")
        self.btn_profile_save.setFixedHeight(26)
        self.btn_profile_save.clicked.connect(self._save_profile_as)
        self.btn_profile_delete = QPushButton("Удалить")
        self.btn_profile_delete.setObjectName("toolbar")
        self.btn_profile_delete.setFixedHeight(26)
        self.btn_profile_delete.clicked.connect(self._delete_selected_profile)
        self.profile_status_label = QLabel("")
        self.profile_status_label.setObjectName("hint")
        profile_row.addWidget(self.btn_profile_apply)
        profile_row.addWidget(self.btn_profile_save)
        profile_row.addWidget(self.btn_profile_delete)
        profile_row.addWidget(self.profile_status_label, 1)
        settings_page_layout.addLayout(profile_row)
        self._refresh_profiles_combo()

        settings_hint = QLabel(
            "Изменения применяются сразу: сеты пересчитываются в фоне. "
            "Длительность и число кадров видео применяются при следующем "
            "сканировании. Ручные правки сохраняются."
        )
        settings_hint.setObjectName("hint")
        settings_hint.setWordWrap(True)
        settings_hint.setMaximumWidth(620)

        analysis_tab = QWidget()
        analysis_layout = QVBoxLayout(analysis_tab)
        analysis_layout.setContentsMargins(14, 14, 14, 12)
        analysis_layout.setSpacing(8)
        analysis_layout.addWidget(
            self.settings_group, 0, Qt.AlignmentFlag.AlignLeft
        )
        analysis_layout.addWidget(
            settings_hint, 0, Qt.AlignmentFlag.AlignLeft
        )
        reset_layout_btn = QPushButton("Сбросить расположение панелей")
        reset_layout_btn.setObjectName("toolbar")
        reset_layout_btn.clicked.connect(self._reset_panel_layout)
        analysis_layout.addWidget(reset_layout_btn, 0, Qt.AlignmentFlag.AlignLeft)
        analysis_layout.addStretch(1)

        self.actions_tab = self._build_actions_tab()
        self.facets_tab = self._build_facets_tab()
        self.name_words_tab = self._build_name_words_tab()
        self.naming_tab = self._build_naming_tab()
        self.quality_tab = self._build_quality_tab()
        self.nsfw_tab = self._build_nsfw_tab()
        self.vlm_tab = self._build_vlm_tab()
        self.settings_tabs = QTabWidget()
        self.settings_tabs.setTabPosition(QTabWidget.TabPosition.West)
        self.settings_tabs.setStyleSheet(
            "QTabWidget::pane{border:1px solid #2b303a;border-radius:10px;"
            "background:#1b1e25;top:0px;}"
            "QTabBar::tab{background:#232833;color:#9aa3b4;border:1px solid "
            "#2b303a;border-radius:6px;padding:8px 12px;margin:2px 4px 2px 0px;"
            "min-width:150px;text-align:left;}"
            "QTabBar::tab:selected{background:#24344f;color:#ffffff;"
            "border-color:#4f8cff;}"
            "QTabBar::tab:hover{color:#e8ebf2;}"
        )
        self.settings_tabs.addTab(analysis_tab, "Параметры анализа")
        self.settings_tabs.addTab(self.actions_tab, "Действия видео")
        self.settings_tabs.addTab(self.facets_tab, "Уточнения и виды")
        self.settings_tabs.addTab(self.name_words_tab, "Имена файлов")
        self.settings_tabs.addTab(self.naming_tab, "Имена и пути")
        self.settings_tabs.addTab(self.quality_tab, "Качество")
        self.settings_tabs.addTab(self.nsfw_tab, "NSFW")
        self.settings_tabs.addTab(self.vlm_tab, "VLM")
        settings_page_layout.addWidget(self.settings_tabs, 1)

        self.pages.addWidget(self.main_page)
        self.pages.addWidget(self.settings_page)
        self.training_page = TrainingPage(self)
        self.training_page.back_requested.connect(self._close_training_page)
        self.training_page.changed.connect(self._on_training_changed)
        self.training_page.apply_requested.connect(
            self._apply_training_to_current
        )
        self.pages.addWidget(self.training_page)
        root.addWidget(self.pages, 1)
        root.addLayout(bottom)
        self.pages.currentChanged.connect(self._sync_footer_actions)

        self.setCentralWidget(central)
        self.btn_open.setEnabled(False)

    def _build_settings(self) -> QWidget:
        box = QWidget()
        box.setObjectName("settingsCard")
        box.setMaximumWidth(620)
        layout = QVBoxLayout(box)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        caption = QLabel("Параметры анализа")
        caption.setObjectName("cardTitle")
        layout.addWidget(caption)

        self.min_spin = QSpinBox()
        self.min_spin.setRange(2, 20)
        self.min_spin.setSuffix(" фото")
        self.min_spin.setFixedWidth(120)
        self.min_spin.setToolTip(
            "Минимум файлов в сете для фото. Если в сете есть видео, "
            "действует минимум для видео."
        )
        self.min_video_spin = QSpinBox()
        self.min_video_spin.setRange(2, 20)
        self.min_video_spin.setSuffix(" видео")
        self.min_video_spin.setFixedWidth(120)
        self.min_video_spin.setToolTip(
            "Минимум файлов в сете для видео (по умолчанию 3)"
        )

        self.use_names_check = QCheckBox("Создавать сеты по именам файлов")
        self.use_names_check.setToolTip(
            "Искать повторяющиеся слова в именах фото и видео (включая "
            "скобки и номера) и собирать такие файлы в отдельные сеты. "
            "Список исключаемых слов — на вкладке «Имена файлов»."
        )
        self.color_split_check = QCheckBox("Разделять сеты по цвету одежды")
        self.color_split_check.setToolTip(
            "Определять цвет верха и низа одежды (SigLIP zero-shot) и не "
            "смешивать в одном сете разные цвета, например зелёный и "
            "бежевый комплекты. Небольшие цветовые группы уходят в «Вне "
            "сетов»; цвет также добавляется в имя сета."
        )
        self.text_split_check = QCheckBox("Распознавать текст в центре фото")
        self.text_split_check.setToolTip(
            "Находить текст между 20% и 65% высоты фото и видео, включая облачки любого цвета. "
            "Нижние 35%, плашки с подписью под фото, верхние даты и время не учитываются. "
            "Файлы с таким текстом выделяются в отдельные сеты _text. "
            "Выключено: детектор не запускается, метки текста скрываются."
        )
        self.dup_first_check = QCheckBox("Искать до раскладки по сетам")
        self.dup_first_check.setToolTip(
            "Перед эмбеддингами и кластеризацией искать точные копии и "
            "похожие кадры. Дубликаты не попадают ни в сеты, ни в «Вне "
            "сетов»: они скрыты в отдельной строке «Дубликаты», а при "
            "подтверждённой раскладке переносятся в папку _Дубликаты."
        )
        self.duplicate_distance_spin = QSpinBox()
        self.duplicate_distance_spin.setRange(0, 16)
        self.duplicate_distance_spin.setSuffix(" бит")
        self.duplicate_distance_spin.setFixedWidth(74)
        self.duplicate_distance_spin.setToolTip(
            "Порог похожести кадров dHash: 0 — только одинаковые отпечатки, "
            "6 — похожие кадры, больше — свободнее поиск."
        )
        dup_row = QWidget()
        dup_layout = QHBoxLayout(dup_row)
        dup_layout.setContentsMargins(0, 0, 0, 0)
        dup_layout.setSpacing(8)
        dup_layout.addWidget(self.dup_first_check)
        dup_layout.addWidget(self.duplicate_distance_spin)
        dup_layout.addStretch(1)

        self.threshold_slider, self.threshold_row = self._build_threshold_slider(
            "Похоже", "Совсем не похоже", THRESHOLD_MAX,
            "Похожесть: левее — строже (сеты меньше и точнее), "
            "правее — совсем не похоже (сеты крупнее).",
        )
        self.name_spin = QSpinBox()
        self.name_spin.setRange(12, 48)
        self.name_spin.setSuffix(" симв.")
        self.name_spin.setFixedWidth(110)
        self.weight_semantic_spin = QSpinBox()
        self.weight_dino_spin = QSpinBox()
        self.weight_color_spin = QSpinBox()
        self.weight_pose_spin = QSpinBox()
        for spin, value, tip in (
            (self.weight_semantic_spin, 45, "Вес SigLIP (смысл/сцена), %"),
            (self.weight_dino_spin, 35, "Вес DINOv2 (композиция/объекты), %"),
            (self.weight_color_spin, 12, "Вес цвета одежды, %"),
            (self.weight_pose_spin, 8, "Вес позы/ракурса, %"),
        ):
            spin.setRange(0, 100)
            spin.setSingleStep(5)
            spin.setSuffix("%")
            spin.setFixedWidth(56)
            spin.setToolTip(tip)
            spin.setValue(value)
        weights_row = QWidget()
        weights_layout = QHBoxLayout(weights_row)
        weights_layout.setContentsMargins(0, 0, 0, 0)
        weights_layout.setSpacing(6)
        for title, spin in (
            ("SigLIP", self.weight_semantic_spin),
            ("DINO", self.weight_dino_spin),
            ("Цвет", self.weight_color_spin),
            ("Поза", self.weight_pose_spin),
        ):
            weights_layout.addWidget(QLabel(title))
            weights_layout.addWidget(spin)
        weights_layout.addStretch(1)

        self.exif_check = QCheckBox("Учитывать дату и место")
        self.exif_check.setToolTip("Учитывать дату и место съёмки")
        self.exif_weight = QSpinBox()
        self.exif_weight.setRange(0, 30)
        self.exif_weight.setSuffix(" %")
        self.exif_weight.setFixedWidth(80)

        self.use_videos_check = QCheckBox("Сортировать MP4/MOV/M4V")
        self.use_videos_check.setToolTip(
            "Короткие видео анализируются по кадрам: фон, люди, поза"
        )
        self.video_max_spin = QSpinBox()
        self.video_max_spin.setRange(10, 900)
        self.video_max_spin.setSingleStep(30)
        self.video_max_spin.setSuffix(" с")
        self.video_max_spin.setFixedWidth(100)
        self.video_max_spin.setToolTip(
            "Видео длиннее этого значения пропускаются"
        )
        self.video_frames_info = QLabel("Авто по длине клипа (8–24)")
        self.video_frames_info.setObjectName("hint")
        self.video_frames_info.setToolTip(
            "Количество кадров подбирается для каждого видео автоматически: "
            "8 кадров до 10 секунд, далее +1 кадр за каждые 10 секунд, "
            "максимум 24. X-CLIP использует 8 равномерно выбранных кадров."
        )
        (
            self.video_threshold_slider,
            self.video_threshold_row,
        ) = self._build_threshold_slider(
            "Похоже",
            "Совсем не похоже",
            VIDEO_THRESHOLD_MAX,
            "Похожесть для видео: левее — строже, правее — шире видео-сеты.",
        )

        self.device_combo = QComboBox()
        self.device_combo.addItem("Авто (GPU/CPU)", "auto")
        self.device_combo.addItem("Только GPU", "gpu")
        self.device_combo.addItem("Только CPU", "cpu")
        self.device_combo.setFixedWidth(170)

        exif_row = QWidget()
        exif_layout = QHBoxLayout(exif_row)
        exif_layout.setContentsMargins(0, 0, 0, 0)
        exif_layout.setSpacing(8)
        exif_layout.addWidget(self.exif_check)
        exif_layout.addWidget(self.exif_weight)
        exif_layout.addStretch(1)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(22)
        form.setVerticalSpacing(10)
        form.setLabelAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        form.addRow("Мин. фото в сете", self.min_spin)
        form.addRow("Мин. видео в сете", self.min_video_spin)
        form.addRow("Похожесть", self.threshold_row)
        form.addRow("Веса сцены / видео", weights_row)
        weights_row.setToolTip("Для фото приоритет имеют люди, одежда, позы и действия. Эти веса используются для видео и файлов без признаков содержимого.")
        form.addRow("Длина имени", self.name_spin)
        form.addRow("Дата и место", exif_row)
        form.addRow("Имена файлов", self.use_names_check)
        form.addRow("Цвет одежды", self.color_split_check)
        form.addRow("Текст на фото", self.text_split_check)
        form.addRow("Дубликаты", dup_row)
        form.addRow("Видео", self.use_videos_check)
        form.addRow("Макс. длина видео", self.video_max_spin)
        form.addRow("Кадров на видео", self.video_frames_info)
        form.addRow("Похожесть видео", self.video_threshold_row)
        form.addRow("Устройство", self.device_combo)
        layout.addLayout(form)

        self.min_spin.valueChanged.connect(self._settings_changed)
        self.min_video_spin.valueChanged.connect(self._settings_changed)
        self.threshold_slider.valueChanged.connect(self._settings_changed)
        self.weight_semantic_spin.valueChanged.connect(self._settings_changed)
        self.weight_dino_spin.valueChanged.connect(self._settings_changed)
        self.weight_color_spin.valueChanged.connect(self._settings_changed)
        self.weight_pose_spin.valueChanged.connect(self._settings_changed)
        self.name_spin.valueChanged.connect(self._settings_changed)
        self.exif_check.toggled.connect(self._settings_changed)
        self.exif_weight.valueChanged.connect(self._settings_changed)
        self.use_names_check.toggled.connect(self._settings_changed)
        self.color_split_check.toggled.connect(self._settings_changed)
        self.text_split_check.toggled.connect(self._settings_changed)
        self.dup_first_check.toggled.connect(self._settings_changed)
        self.duplicate_distance_spin.valueChanged.connect(
            self._settings_changed
        )
        self.use_videos_check.toggled.connect(self._settings_changed)
        self.video_max_spin.valueChanged.connect(self._settings_changed)
        self.video_threshold_slider.valueChanged.connect(self._settings_changed)
        self.device_combo.currentIndexChanged.connect(self._device_changed)

        self._inputs = [
            self.min_spin,
            self.min_video_spin,
            self.threshold_slider,
            self.weight_semantic_spin,
            self.weight_dino_spin,
            self.weight_color_spin,
            self.weight_pose_spin,
            self.name_spin,
            self.exif_check,
            self.exif_weight,
            self.use_names_check,
            self.color_split_check,
            self.text_split_check,
            self.dup_first_check,
            self.duplicate_distance_spin,
            self.use_videos_check,
            self.video_max_spin,
            self.video_threshold_slider,
            self.device_combo,
        ]
        return box

    def _build_threshold_slider(
        self, left_text: str, right_text: str, maximum: float, tooltip: str
    ) -> tuple[QSlider, QWidget]:
        container = QWidget()
        box = QVBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(2)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setFixedWidth(260)
        slider.setRange(0, int(round((maximum - THRESHOLD_MIN) / THRESHOLD_STEP)))
        slider.setSingleStep(1)
        slider.setPageStep(4)
        slider.setToolTip(tooltip)
        box.addWidget(slider)
        labels = QHBoxLayout()
        labels.setContentsMargins(0, 0, 0, 0)
        left = QLabel(left_text)
        left.setObjectName("hint")
        right = QLabel(right_text)
        right.setObjectName("hint")
        labels.addWidget(left)
        labels.addStretch(1)
        labels.addWidget(right)
        box.addLayout(labels)
        return slider, container

    def _build_actions_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Список действий видео для CLIP. ID — латиницей, до 15 символов "
            "(попадает в имя папки сета). Промпты — английские, разделяйте "
            "знаком |. NSFW отмечает взрослые категории. После «Сохранить» "
            "список применяется сразу, эмбеддинги и действия видео "
            "пересчитываются."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.actions_table = QTableWidget(0, 4)
        self.actions_table.setHorizontalHeaderLabels(
            ["ID (папка)", "Подпись", "NSFW", "Промпты для CLIP (через |)"]
        )
        header = self.actions_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.actions_table.setColumnWidth(0, 130)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.actions_table.setColumnWidth(1, 160)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.actions_table.setColumnWidth(2, 60)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.actions_table.verticalHeader().setVisible(False)
        self.actions_table.verticalHeader().setDefaultSectionSize(36)
        self.actions_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.actions_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.actions_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.actions_table.itemChanged.connect(self._actions_table_changed)
        layout.addWidget(self.actions_table, 1)

        controls = QHBoxLayout()
        self.btn_action_add = QPushButton("Добавить")
        self.btn_action_add.clicked.connect(self._add_action_row)
        self.btn_action_remove = QPushButton("Удалить")
        self.btn_action_remove.clicked.connect(self._remove_action_rows)
        self.btn_action_reset = QPushButton("По умолчанию")
        self.btn_action_reset.setToolTip(
            "Заполнить таблицу исходным списком действий"
        )
        self.btn_action_reset.clicked.connect(self._reset_action_rows)
        self.actions_status_label = QLabel("")
        self.actions_status_label.setObjectName("status")
        self.btn_action_save = QPushButton("Сохранить")
        self.btn_action_save.setObjectName("primary")
        self.btn_action_save.clicked.connect(self._save_actions_from_table)
        controls.addWidget(self.btn_action_add)
        controls.addWidget(self.btn_action_remove)
        controls.addWidget(self.btn_action_reset)
        controls.addWidget(self.actions_status_label, 1)
        controls.addWidget(self.btn_action_save)
        layout.addLayout(controls)

        action_controls = [
            self.actions_table,
            self.btn_action_add,
            self.btn_action_remove,
            self.btn_action_reset,
            self.btn_action_save,
        ]
        self._inputs.extend(action_controls)
        self._load_actions_to_table()
        return page

    def _build_facets_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Уточнения (поза/подтип) привязаны к действию: например, для "
            "«ходьбы» — обычная или обнажённая, для «секса» — позы. Виды "
            "(ракурсы) — общий список. Галочка NSFW у уточнения включает "
            "NSFW автоматически при выборе в обучении. Изменения вступят в "
            "силу после «Сохранить» и сохранятся в Config\\facets.json."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        columns = QHBoxLayout()
        columns.setSpacing(10)

        left_group = QGroupBox("Уточнения (поза / подтип)")
        left_layout = QVBoxLayout(left_group)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(6)
        action_row = QHBoxLayout()
        action_row.addWidget(QLabel("Действие:"))
        self.facets_action_combo = QComboBox()
        self.facets_action_combo.setMaxVisibleItems(20)
        self.facets_action_combo.setToolTip(
            "Выберите действие, для которого редактируются уточнения"
        )
        self.facets_action_combo.currentIndexChanged.connect(
            self._on_facets_action_changed
        )
        action_row.addWidget(self.facets_action_combo, 1)
        left_layout.addLayout(action_row)

        self.facets_details_table = QTableWidget(0, 3)
        self.facets_details_table.setHorizontalHeaderLabels(
            ["ID", "Подпись", "NSFW"]
        )
        details_header = self.facets_details_table.horizontalHeader()
        details_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.facets_details_table.setColumnWidth(0, 130)
        details_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        details_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.facets_details_table.setColumnWidth(2, 52)
        self.facets_details_table.verticalHeader().setVisible(False)
        self.facets_details_table.verticalHeader().setDefaultSectionSize(30)
        self.facets_details_table.setAlternatingRowColors(True)
        self.facets_details_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.facets_details_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.facets_details_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.facets_details_table.itemChanged.connect(
            self._facets_details_changed
        )
        left_layout.addWidget(self.facets_details_table, 1)
        detail_buttons = QHBoxLayout()
        self.btn_facet_detail_add = QPushButton("Добавить")
        self.btn_facet_detail_add.clicked.connect(self._add_facet_detail_row)
        self.btn_facet_detail_remove = QPushButton("Удалить")
        self.btn_facet_detail_remove.clicked.connect(
            self._remove_facet_detail_rows
        )
        detail_buttons.addWidget(self.btn_facet_detail_add)
        detail_buttons.addWidget(self.btn_facet_detail_remove)
        detail_buttons.addStretch(1)
        left_layout.addLayout(detail_buttons)
        columns.addWidget(left_group, 1)

        right_group = QGroupBox("Виды (ракурсы)")
        right_layout = QVBoxLayout(right_group)
        right_layout.setContentsMargins(10, 10, 10, 10)
        right_layout.setSpacing(6)
        views_hint = QLabel("Общий список для всех действий")
        views_hint.setObjectName("hint")
        right_layout.addWidget(views_hint)

        self.facets_views_table = QTableWidget(0, 2)
        self.facets_views_table.setHorizontalHeaderLabels(["ID", "Подпись"])
        views_header = self.facets_views_table.horizontalHeader()
        views_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.facets_views_table.setColumnWidth(0, 150)
        views_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.facets_views_table.verticalHeader().setVisible(False)
        self.facets_views_table.verticalHeader().setDefaultSectionSize(30)
        self.facets_views_table.setAlternatingRowColors(True)
        self.facets_views_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.facets_views_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.facets_views_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.facets_views_table.itemChanged.connect(self._facets_views_changed)
        right_layout.addWidget(self.facets_views_table, 1)
        view_buttons = QHBoxLayout()
        self.btn_facet_view_add = QPushButton("Добавить")
        self.btn_facet_view_add.clicked.connect(self._add_facet_view_row)
        self.btn_facet_view_remove = QPushButton("Удалить")
        self.btn_facet_view_remove.clicked.connect(self._remove_facet_view_rows)
        view_buttons.addWidget(self.btn_facet_view_add)
        view_buttons.addWidget(self.btn_facet_view_remove)
        view_buttons.addStretch(1)
        right_layout.addLayout(view_buttons)
        columns.addWidget(right_group, 1)

        layout.addLayout(columns, 1)

        bottom = QHBoxLayout()
        self.btn_facets_reset = QPushButton("По умолчанию")
        self.btn_facets_reset.setToolTip(
            "Загрузить исходные списки уточнений и видов (до нажатия «Сохранить»)"
        )
        self.btn_facets_reset.clicked.connect(self._reset_facets_rows)
        self.facets_status_label = QLabel("")
        self.facets_status_label.setObjectName("status")
        self.btn_facets_save = QPushButton("Сохранить")
        self.btn_facets_save.setObjectName("primary")
        self.btn_facets_save.clicked.connect(self._save_facets_from_tables)
        bottom.addWidget(self.btn_facets_reset)
        bottom.addWidget(self.facets_status_label, 1)
        bottom.addWidget(self.btn_facets_save)
        layout.addLayout(bottom)

        self._inputs.extend(
            [
                self.facets_action_combo,
                self.facets_details_table,
                self.btn_facet_detail_add,
                self.btn_facet_detail_remove,
                self.facets_views_table,
                self.btn_facet_view_add,
                self.btn_facet_view_remove,
                self.btn_facets_reset,
                self.btn_facets_save,
            ]
        )
        self._load_facets_to_ui()
        return page

    def _build_naming_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Шаблоны управляют именами сетов и папками при раскладке. "
            "Подстановки заключаются в фигурные скобки. Для имени сета: "
            "{base} — основа из подписи/сцены, {theme}, {style}, {action}, "
            "{detail}, {view}, {color}, {text}, {nsfw}, {count}, {date} и подписи "
            "{theme_label}, {style_label}, {action_label}, {detail_label}, "
            "{view_label}, {color_label}. Пустое имя — старый способ: основа + "
            "тема/стиль/действие/цвет одежды/текст/NSFW.\n"
            "Шаблон пути: {name} — имя сета; можно добавить те же поля и "
            "вложенные папки через /, например {style}/{action}/{name}. "
            "Пустые сегменты (например, {nsfw} у обычного сета) пропускаются. "
            "Итоговое имя сета ограничено параметром «Длина имени» "
            "(вкладка «Параметры анализа», до 48 символов)."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(10)
        self.name_template_edit = QLineEdit()
        self.name_template_edit.setPlaceholderText(
            "{base}_{theme}_{style}_{action}_{nsfw}"
        )
        self.name_template_edit.setClearButtonEnabled(True)
        self.name_template_edit.setToolTip(
            "Например: {base}_{style}_{action}_{nsfw} или {base}_{date}. "
            "Оставьте пустым для прежнего автоименования."
        )
        self.name_template_edit.textChanged.connect(self._update_naming_preview)
        self.path_template_edit = QLineEdit()
        self.path_template_edit.setPlaceholderText("{name}")
        self.path_template_edit.setToolTip(
            "Например: {style}/{action}/{name} или {theme}/{nsfw}/{name}. "
            "Папки создаются внутри выбранной папки."
        )
        self.path_template_edit.textChanged.connect(self._update_naming_preview)
        form.addRow("Шаблон имени сета:", self.name_template_edit)
        form.addRow("Шаблон пути при раскладке:", self.path_template_edit)
        layout.addLayout(form)

        self.naming_preview_label = QLabel("")
        self.naming_preview_label.setObjectName("hint")
        self.naming_preview_label.setWordWrap(True)
        layout.addWidget(self.naming_preview_label)

        controls = QHBoxLayout()
        self.naming_status_label = QLabel("")
        self.naming_status_label.setObjectName("status")
        self.btn_naming_apply = QPushButton("Сохранить шаблоны")
        self.btn_naming_apply.setObjectName("primary")
        self.btn_naming_apply.clicked.connect(self._apply_naming_templates)
        controls.addWidget(self.naming_status_label, 1)
        controls.addWidget(self.btn_naming_apply)
        layout.addLayout(controls)
        layout.addStretch(1)

        self._inputs.extend(
            [self.name_template_edit, self.path_template_edit, self.btn_naming_apply]
        )
        return page

    def _build_quality_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Некачественные файлы: размытые, слишком тёмные, пересвеченные, "
            "слишком маленькие и скриншоты. При включённой фильтрации они "
            "исключаются из сетов при сканировании и пересчёте (остаются в "
            "папке, в таблице не показываются). Кнопка ниже позволяет "
            "просмотреть и при желании переместить их в «_Некачественные»."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.quality_filter_check = QCheckBox(
            "Исключать некачественные файлы из сетов"
        )
        self.quality_filter_check.setToolTip(
            "После включения сеты пересчитаются: плохие файлы не попадут в сеты"
        )
        layout.addWidget(self.quality_filter_check)

        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(8)
        self.quality_min_side_spin = QSpinBox()
        self.quality_min_side_spin.setRange(100, 4000)
        self.quality_min_side_spin.setSingleStep(20)
        self.quality_min_side_spin.setSuffix(" px")
        self.quality_min_side_spin.setFixedWidth(120)
        self.quality_min_side_spin.setToolTip(
            "Минимальная длина меньшей стороны кадра (по умолчанию 480 px)"
        )
        self.quality_blur_spin = QSpinBox()
        self.quality_blur_spin.setRange(0, 300)
        self.quality_blur_spin.setSingleStep(5)
        self.quality_blur_spin.setSuffix(" ед.")
        self.quality_blur_spin.setFixedWidth(120)
        self.quality_blur_spin.setToolTip(
            "Порог резкости (дисперсия Лапласа): ниже — считается размытым. "
            "0 — не проверять размытие."
        )
        self.quality_dark_spin = QSpinBox()
        self.quality_dark_spin.setRange(0, 128)
        self.quality_dark_spin.setSuffix(" / 255")
        self.quality_dark_spin.setFixedWidth(120)
        self.quality_dark_spin.setToolTip(
            "Средняя яркость ниже этого значения — слишком тёмное фото"
        )
        self.quality_bright_spin = QSpinBox()
        self.quality_bright_spin.setRange(128, 255)
        self.quality_bright_spin.setSuffix(" / 255")
        self.quality_bright_spin.setFixedWidth(120)
        self.quality_bright_spin.setToolTip(
            "Средняя яркость выше этого значения (или много пересвеченных "
            "пикселей) — пересвеченное фото"
        )
        self.quality_screenshot_check = QCheckBox(
            "Считать скриншоты некачественными (по имени и типовым размерам экрана)"
        )
        form.addRow("Мин. сторона кадра", self.quality_min_side_spin)
        form.addRow("Порог размытия", self.quality_blur_spin)
        form.addRow("Тёмное: яркость ниже", self.quality_dark_spin)
        form.addRow("Пересвеченное: яркость выше", self.quality_bright_spin)
        form.addRow("Скриншоты", self.quality_screenshot_check)
        layout.addLayout(form)

        controls = QHBoxLayout()
        self.quality_status_label = QLabel(
            "Изменения порогов применяются сразу и пересчитывают сеты."
        )
        self.quality_status_label.setObjectName("hint")
        self.quality_status_label.setWordWrap(True)
        self.btn_quality_check = QPushButton("Проверить папку…")
        self.btn_quality_check.setToolTip(
            "Показать некачественные файлы в текущей папке и при желании "
            "переместить отмеченные в «_Некачественные»"
        )
        self.btn_quality_check.clicked.connect(self._open_quality_dialog)
        controls.addWidget(self.quality_status_label, 1)
        controls.addWidget(self.btn_quality_check)
        layout.addLayout(controls)
        layout.addStretch(1)

        for widget in (
            self.quality_filter_check,
            self.quality_min_side_spin,
            self.quality_blur_spin,
            self.quality_dark_spin,
            self.quality_bright_spin,
            self.quality_screenshot_check,
        ):
            if isinstance(widget, QCheckBox):
                widget.toggled.connect(self._settings_changed)
            else:
                widget.valueChanged.connect(self._settings_changed)
        self._inputs.extend(
            [
                self.quality_filter_check,
                self.quality_min_side_spin,
                self.quality_blur_spin,
                self.quality_dark_spin,
                self.quality_bright_spin,
                self.quality_screenshot_check,
                self.btn_quality_check,
            ]
        )
        return page

    def _build_nsfw_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        info = QLabel(
            "Порог итогового NSFW-скора (после ансамбля Falconsai + "
            "zero-shot SigLIP + VLM и обучаемого адаптера). Если стиль файла "
            "определён, используется порог для его стиля; иначе — порог для "
            "фото или видео. Порог можно менять отдельно для каждого стиля и "
            "типа файлов."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)
        form = QFormLayout()
        form.setHorizontalSpacing(18)
        form.setVerticalSpacing(8)
        self.nsfw_threshold_photo_spin = QDoubleSpinBox()
        self.nsfw_threshold_video_spin = QDoubleSpinBox()
        self.nsfw_threshold_live_spin = QDoubleSpinBox()
        self.nsfw_threshold_anime_spin = QDoubleSpinBox()
        self.nsfw_threshold_cartoon_spin = QDoubleSpinBox()
        self.nsfw_threshold_cgi_spin = QDoubleSpinBox()
        for spin, value in (
            (self.nsfw_threshold_photo_spin, 0.50),
            (self.nsfw_threshold_video_spin, 0.50),
            (self.nsfw_threshold_live_spin, 0.50),
            (self.nsfw_threshold_anime_spin, 0.50),
            (self.nsfw_threshold_cartoon_spin, 0.50),
            (self.nsfw_threshold_cgi_spin, 0.50),
        ):
            spin.setRange(0.05, 0.95)
            spin.setDecimals(2)
            spin.setSingleStep(0.05)
            spin.setValue(value)
            spin.setFixedWidth(90)
            spin.valueChanged.connect(self._settings_changed)
        form.addRow("Порог: фото (стиль неизв.)", self.nsfw_threshold_photo_spin)
        form.addRow("Порог: видео (стиль неизв.)", self.nsfw_threshold_video_spin)
        form.addRow("Порог: живое (live)", self.nsfw_threshold_live_spin)
        form.addRow("Порог: аниме", self.nsfw_threshold_anime_spin)
        form.addRow("Порог: мультфильм", self.nsfw_threshold_cartoon_spin)
        form.addRow("Порог: 3D-анимация (cgi)", self.nsfw_threshold_cgi_spin)
        layout.addLayout(form)
        self.nsfw_status_label = QLabel(
            "Меньше порог — больше файлов считается NSFW; больше — строже. "
            "Порог применяется при следующем пересчёте/сканировании."
        )
        self.nsfw_status_label.setObjectName("hint")
        self.nsfw_status_label.setWordWrap(True)
        layout.addWidget(self.nsfw_status_label)
        layout.addStretch(1)
        self._inputs.extend(
            [
                self.nsfw_threshold_photo_spin,
                self.nsfw_threshold_video_spin,
                self.nsfw_threshold_live_spin,
                self.nsfw_threshold_anime_spin,
                self.nsfw_threshold_cartoon_spin,
                self.nsfw_threshold_cgi_spin,
            ]
        )
        return page

    def _build_vlm_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Второй уровень проверки: локальная vision-модель "
            "Qwen3.5-9B-Uncensored через llama-server (GGUF + mmproj). "
            "Вызывается только для спорных NSFW-файлов, у которых итоговый "
            "скор между нижним и верхним порогом. Результат уточняет NSFW, "
            "действие, уточнение и вид; ответы кэшируются. Модель загружается "
            "по требованию и может занимать ~6,7 ГБ видеопамяти. Копии модели "
            "и mmproj лежат в Models\\vlm-qwen3.5-9b-uncensored, а llama-server "
            "с DLL — в Runtime\\llama."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        self.vlm_enabled_check = QCheckBox(
            "Использовать VLM-проверку спорных файлов"
        )
        layout.addWidget(self.vlm_enabled_check)

        form = QFormLayout()
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        self.vlm_model_edit = QLineEdit()
        self.vlm_model_edit.setClearButtonEnabled(True)
        self.vlm_model_edit.setToolTip("Путь к GGUF-модели Qwen3.5-9B-Uncensored")
        self.vlm_mmproj_edit = QLineEdit()
        self.vlm_mmproj_edit.setClearButtonEnabled(True)
        self.vlm_mmproj_edit.setToolTip("Путь к mmproj-файлу (vision projector)")
        self.vlm_server_edit = QLineEdit()
        self.vlm_server_edit.setClearButtonEnabled(True)
        self.vlm_server_edit.setToolTip(
            "Путь к llama-server.exe с поддержкой mmproj (llama.cpp)"
        )
        self.vlm_low_spin = QDoubleSpinBox()
        self.vlm_low_spin.setRange(0.0, 0.95)
        self.vlm_low_spin.setDecimals(2)
        self.vlm_low_spin.setSingleStep(0.05)
        self.vlm_low_spin.setFixedWidth(90)
        self.vlm_high_spin = QDoubleSpinBox()
        self.vlm_high_spin.setRange(0.05, 1.0)
        self.vlm_high_spin.setDecimals(2)
        self.vlm_high_spin.setSingleStep(0.05)
        self.vlm_high_spin.setFixedWidth(90)
        self.vlm_gpu_layers_spin = QSpinBox()
        self.vlm_gpu_layers_spin.setRange(0, 999)
        self.vlm_gpu_layers_spin.setFixedWidth(90)
        self.vlm_gpu_layers_spin.setToolTip(
            "Сколько слоёв VLM выгружать на GPU (-ngl); 0 — только CPU, 99 — все"
        )
        form.addRow("Модель (GGUF):", self.vlm_model_edit)
        form.addRow("mmproj:", self.vlm_mmproj_edit)
        form.addRow("llama-server.exe:", self.vlm_server_edit)
        form.addRow("Нижний порог NSFW:", self.vlm_low_spin)
        form.addRow("Верхний порог NSFW:", self.vlm_high_spin)
        form.addRow("Слоёв на GPU:", self.vlm_gpu_layers_spin)
        self.vlm_verify_color_check = QCheckBox(
            "Проверять неуверенный цвет одежды"
        )
        self.vlm_verify_color_check.setToolTip(
            "Если zero-shot не определил цвет одежды, спросить VLM"
        )
        self.vlm_verify_action_check = QCheckBox(
            "Проверять неуверенное действие/уточнение"
        )
        self.vlm_verify_action_check.setToolTip(
            "Если действие не определено или уверенность низкая, спросить VLM"
        )
        self.vlm_extended_limit_spin = QSpinBox()
        self.vlm_extended_limit_spin.setRange(0, 1000)
        self.vlm_extended_limit_spin.setSuffix(" файл.")
        self.vlm_extended_limit_spin.setFixedWidth(110)
        self.vlm_extended_limit_spin.setToolTip(
            "Максимум дополнительных файлов на один скан для проверки цвета "
            "и действия (0 — не проверять). Спорные NSFW-файлы проверяются "
            "всегда."
        )
        form.addRow("Доп. VLM-проверки:", self.vlm_verify_color_check)
        form.addRow("", self.vlm_verify_action_check)
        form.addRow("Лимит доп. файлов:", self.vlm_extended_limit_spin)
        layout.addLayout(form)

        controls = QHBoxLayout()
        self.vlm_status_label = QLabel("")
        self.vlm_status_label.setObjectName("hint")
        self.vlm_status_label.setWordWrap(True)
        self.btn_vlm_check = QPushButton("Проверить файлы")
        self.btn_vlm_check.clicked.connect(self._refresh_vlm_status_label)
        controls.addWidget(self.vlm_status_label, 1)
        controls.addWidget(self.btn_vlm_check)
        layout.addLayout(controls)
        layout.addStretch(1)

        self.vlm_enabled_check.toggled.connect(self._settings_changed)
        self.vlm_low_spin.valueChanged.connect(self._settings_changed)
        self.vlm_high_spin.valueChanged.connect(self._settings_changed)
        self.vlm_gpu_layers_spin.valueChanged.connect(self._settings_changed)
        self.vlm_verify_color_check.toggled.connect(self._settings_changed)
        self.vlm_verify_action_check.toggled.connect(self._settings_changed)
        self.vlm_extended_limit_spin.valueChanged.connect(
            self._settings_changed
        )
        for edit in (
            self.vlm_model_edit,
            self.vlm_mmproj_edit,
            self.vlm_server_edit,
        ):
            edit.editingFinished.connect(self._vlm_path_changed)
        self._inputs.extend(
            [
                self.vlm_enabled_check,
                self.vlm_model_edit,
                self.vlm_mmproj_edit,
                self.vlm_server_edit,
                self.vlm_low_spin,
                self.vlm_high_spin,
                self.vlm_gpu_layers_spin,
                self.vlm_verify_color_check,
                self.vlm_verify_action_check,
                self.vlm_extended_limit_spin,
                self.btn_vlm_check,
            ]
        )
        return page

    def _vlm_path_changed(self) -> None:
        if self._updating:
            return
        self._settings_changed()

    def _refresh_vlm_status_label(self, *_args) -> None:
        if not hasattr(self, "vlm_status_label"):
            return
        ok, message = vlm_status(
            self.vlm_enabled_check.isChecked(),
            self.vlm_model_edit.text().strip(),
            self.vlm_mmproj_edit.text().strip(),
            self.vlm_server_edit.text().strip(),
        )
        self.vlm_status_label.setText(("Готово: " if ok else "Недоступно: ") + message)

    # ---------- редактор уточнений и видов ----------

    def _load_facets_to_ui(self, status_text: str | None = None) -> None:
        catalog = get_facets()
        self._facets_draft_details = {
            str(action): [dict(item) for item in items]
            for action, items in catalog.details.items()
        }
        self._facets_draft_views = [dict(item) for item in catalog.views]
        self._facets_dirty = False
        self._refresh_facets_action_choices(selected="")
        if status_text:
            self.facets_status_label.setText(status_text)
        else:
            details_count = sum(
                len(items) for items in self._facets_draft_details.values()
            )
            self.facets_status_label.setText(
                f"Действий с уточнениями: {len(self._facets_draft_details)} · "
                f"уточнений: {details_count} · видов: "
                f"{len(self._facets_draft_views)} · сохранено"
            )

    def _refresh_facets_action_choices(self, selected: str | None = None) -> None:
        combo = self.facets_action_combo
        previous = selected
        if previous is None:
            previous = str(combo.currentData() or "")
        catalog = get_action_catalog()
        entries: list[tuple[str, str]] = []
        known: set[str] = set()
        for item in catalog.items:
            action_id = str(item.get("id", ""))
            if not action_id or action_id in known:
                continue
            known.add(action_id)
            entries.append(
                (action_id, f"{item.get('label', action_id)} ({action_id})")
            )
        for action_id in self._facets_draft_details:
            action_id = str(action_id)
            if action_id and action_id not in known:
                known.add(action_id)
                entries.append((action_id, f"{action_id} (своё действие)"))
        combo.blockSignals(True)
        combo.clear()
        for action_id, label in entries:
            combo.addItem(label, action_id)
        ids = [action_id for action_id, _label in entries]
        desired = str(previous or "")
        if desired not in ids:
            desired = ""
            for action_id, _label in entries:
                if self._facets_draft_details.get(action_id):
                    desired = action_id
                    break
            if not desired and ids:
                desired = ids[0]
        index = combo.findData(desired) if desired else 0
        combo.setCurrentIndex(max(0, index))
        combo.blockSignals(False)
        self._facets_current_action = str(combo.currentData() or "")
        self._populate_facets_details_table(self._facets_current_action)
        self._populate_facets_views_table()

    def _populate_facets_details_table(self, action_id: str) -> None:
        table = self.facets_details_table
        self._facets_loading = True
        table.setRowCount(0)
        for item in self._facets_draft_details.get(action_id, []):
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(item.get("id", ""))))
            table.setItem(row, 1, QTableWidgetItem(str(item.get("label", ""))))
            nsfw_item = QTableWidgetItem("")
            nsfw_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            nsfw_item.setCheckState(
                Qt.CheckState.Checked
                if item.get("nsfw")
                else Qt.CheckState.Unchecked
            )
            table.setItem(row, 2, nsfw_item)
        self._facets_loading = False

    def _populate_facets_views_table(self) -> None:
        table = self.facets_views_table
        self._facets_loading = True
        table.setRowCount(0)
        for item in self._facets_draft_views:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(item.get("id", ""))))
            table.setItem(row, 1, QTableWidgetItem(str(item.get("label", ""))))
        self._facets_loading = False

    def _collect_facets_details_table(self) -> list[dict]:
        items: list[dict] = []
        table = self.facets_details_table
        for row in range(table.rowCount()):
            id_item = table.item(row, 0)
            label_item = table.item(row, 1)
            nsfw_item = table.item(row, 2)
            items.append(
                {
                    "id": id_item.text().strip().lower() if id_item else "",
                    "label": label_item.text().strip() if label_item else "",
                    "nsfw": bool(
                        nsfw_item is not None
                        and nsfw_item.checkState() == Qt.CheckState.Checked
                    ),
                }
            )
        return items

    def _collect_facets_views_table(self) -> list[dict]:
        items: list[dict] = []
        table = self.facets_views_table
        for row in range(table.rowCount()):
            id_item = table.item(row, 0)
            label_item = table.item(row, 1)
            items.append(
                {
                    "id": id_item.text().strip().lower() if id_item else "",
                    "label": label_item.text().strip() if label_item else "",
                }
            )
        return items

    def _sync_current_facets_details(self) -> None:
        action_id = str(self._facets_current_action or "")
        if not action_id:
            return
        items = self._collect_facets_details_table()
        if items:
            self._facets_draft_details[action_id] = items
        else:
            self._facets_draft_details.pop(action_id, None)

    def _sync_facets_views(self) -> None:
        self._facets_draft_views = self._collect_facets_views_table()

    def _mark_facets_dirty(self, text: str = "Есть несохранённые изменения") -> None:
        self._facets_dirty = True
        self.facets_status_label.setText(text)

    def _on_facets_action_changed(self, _index: int) -> None:
        if self._facets_loading:
            return
        self._sync_current_facets_details()
        action_id = str(self.facets_action_combo.currentData() or "")
        self._facets_current_action = action_id
        self._populate_facets_details_table(action_id)

    def _facets_details_changed(self, _item) -> None:
        if self._facets_loading:
            return
        self._sync_current_facets_details()
        self._mark_facets_dirty()

    def _facets_views_changed(self, _item) -> None:
        if self._facets_loading:
            return
        self._sync_facets_views()
        self._mark_facets_dirty()

    def _add_facet_detail_row(self) -> None:
        action_id = str(self.facets_action_combo.currentData() or "")
        if not action_id:
            return
        table = self.facets_details_table
        used = {
            str(table.item(row, 0).text().strip().lower())
            for row in range(table.rowCount())
            if table.item(row, 0) is not None
        }
        candidate = "new_detail"
        suffix = 2
        while candidate in used:
            candidate = f"new_detail_{suffix}"
            suffix += 1
        row = table.rowCount()
        self._facets_loading = True
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(candidate))
        table.setItem(row, 1, QTableWidgetItem("новое уточнение"))
        nsfw_item = QTableWidgetItem("")
        nsfw_item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        nsfw_item.setCheckState(Qt.CheckState.Unchecked)
        table.setItem(row, 2, nsfw_item)
        self._facets_loading = False
        self._sync_current_facets_details()
        self._mark_facets_dirty(
            "Добавлено уточнение — заполните ID и подпись, затем сохраните"
        )
        table.selectRow(row)
        label_item = table.item(row, 1)
        if label_item is not None:
            table.scrollToItem(label_item)
            table.editItem(label_item)

    def _remove_facet_detail_rows(self) -> None:
        rows = sorted(
            {index.row() for index in self.facets_details_table.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            self.facets_status_label.setText(
                "Выделите строки уточнений для удаления"
            )
            return
        for row in rows:
            self.facets_details_table.removeRow(row)
        self._sync_current_facets_details()
        self._mark_facets_dirty(
            f"Удалено строк: {len(rows)} · не забудьте сохранить"
        )

    def _add_facet_view_row(self) -> None:
        table = self.facets_views_table
        used = {
            str(table.item(row, 0).text().strip().lower())
            for row in range(table.rowCount())
            if table.item(row, 0) is not None
        }
        candidate = "new_view"
        suffix = 2
        while candidate in used:
            candidate = f"new_view_{suffix}"
            suffix += 1
        row = table.rowCount()
        self._facets_loading = True
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(candidate))
        table.setItem(row, 1, QTableWidgetItem("новый вид"))
        self._facets_loading = False
        self._sync_facets_views()
        self._mark_facets_dirty(
            "Добавлен вид — заполните ID и подпись, затем сохраните"
        )
        table.selectRow(row)
        label_item = table.item(row, 1)
        if label_item is not None:
            table.scrollToItem(label_item)
            table.editItem(label_item)

    def _remove_facet_view_rows(self) -> None:
        rows = sorted(
            {index.row() for index in self.facets_views_table.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            self.facets_status_label.setText("Выделите строки видов для удаления")
            return
        for row in rows:
            self.facets_views_table.removeRow(row)
        self._sync_facets_views()
        self._mark_facets_dirty(
            f"Удалено строк: {len(rows)} · не забудьте сохранить"
        )

    def _reset_facets_rows(self) -> None:
        answer = QMessageBox.question(
            self,
            "Сброс уточнений и видов",
            "Заменить списки исходными значениями (уточнения, виды)?\n\n"
            "Изменения вступят в силу только после нажатия «Сохранить».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        defaults = default_facets()
        self._facets_draft_details = {
            str(action): [dict(item) for item in items]
            for action, items in defaults["details"].items()
        }
        self._facets_draft_views = [
            dict(item) for item in defaults["views"]
        ]
        self._refresh_facets_action_choices(selected="")
        self._mark_facets_dirty(
            "Загружены значения по умолчанию · нажмите «Сохранить»"
        )

    def _save_facets_from_tables(self) -> None:
        if self._is_busy():
            return
        self._sync_current_facets_details()
        self._sync_facets_views()
        details = {
            action_id: items
            for action_id, items in self._facets_draft_details.items()
            if items
        }
        catalog = get_facets()
        try:
            catalog.replace_all(details, self._facets_draft_views)
        except ValueError as exc:
            self.facets_status_label.setText("Ошибка в списках уточнений/видов")
            QMessageBox.warning(
                self, "Проверьте уточнения и виды", str(exc)
            )
            return
        except OSError as exc:
            self.facets_status_label.setText("Не удалось сохранить файл")
            self._error("Не удалось сохранить уточнения и виды", str(exc))
            return
        current_action = self._facets_current_action
        self._load_facets_to_ui()
        if current_action:
            index = self.facets_action_combo.findData(current_action)
            if index >= 0:
                self.facets_action_combo.setCurrentIndex(index)
                self._facets_current_action = current_action
                self._populate_facets_details_table(current_action)
        self.facets_status_label.setText(
            "Сохранено · подписи и NSFW-признаки уточнений/видов обновлены"
        )
        self._refresh_photo_facets_in_analysis()
        log.info(
            "Уточнения и виды изменены: действий=%d, уточнений=%d, видов=%d",
            len(catalog.details),
            sum(len(items) for items in catalog.details.values()),
            len(catalog.views),
        )
        if self.analysis is not None:
            self._set_status(
                "Уточнения и виды сохранены — подписи обновлены"
            )
        else:
            self._set_status("Уточнения и виды сохранены")

    def _refresh_photo_facets_in_analysis(self) -> None:
        if self.analysis is None:
            return
        facets = get_facets()
        for photo in self.analysis.photos:
            if photo.action_detail not in ("", "unknown"):
                photo.action_detail_label = facets.detail_label(
                    photo.action, photo.action_detail
                )
            if photo.view not in ("", "unknown"):
                photo.view_label = facets.view_label(photo.view)
        self._update_preview()

    # ---------- шаблоны имён и путей ----------

    def _sample_naming_tokens(self) -> dict[str, str]:
        return {
            "base": "park",
            "name": "park_solo_dance",
            "theme": "solo",
            "theme_label": "solo",
            "style": "live",
            "style_label": "live",
            "action": "dance",
            "action_label": "dance",
            "detail": "casual",
            "detail_label": "casual",
            "view": "side",
            "view_label": "side",
            "color": "green",
            "color_label": "green",
            "text": "",
            "nsfw": "nsfw",
            "count": "8",
            "date": date.today().isoformat(),
        }

    def _update_naming_preview(self, *_args) -> None:
        if not hasattr(self, "naming_preview_label"):
            return
        name_text = self.name_template_edit.text().strip()
        path_text = self.path_template_edit.text().strip() or "{name}"
        tokens = self._sample_naming_tokens()
        try:
            if name_text:
                name_preview = render_preview(
                    name_text,
                    tokens,
                    is_path=False,
                    max_len=self.settings.name_max_len,
                )
                if not name_preview:
                    name_preview = "пусто — будет использована основа из подписи"
            else:
                name_preview = (
                    "как раньше: основа + тема/стиль/действие/NSFW"
                )
            path_preview = render_preview(
                path_text, tokens, is_path=True, max_len=48
            )
            self.naming_preview_label.setText(
                f"Пример имени сета: {name_preview}\n"
                f"Пример пути при раскладке: {path_preview}"
            )
        except ValueError as exc:
            self.naming_preview_label.setText(f"Ошибка в шаблоне: {exc}")

    def _apply_naming_templates(self) -> None:
        if self._is_busy():
            return
        try:
            name_template = validate_name_template(
                self.name_template_edit.text()
            )
            path_template = validate_path_template(
                self.path_template_edit.text()
            )
        except ValueError as exc:
            self.naming_status_label.setText("Ошибка в шаблоне")
            QMessageBox.warning(self, "Проверьте шаблоны", str(exc))
            return
        previous_name = self.settings.name_template
        self.settings.name_template = name_template
        self.settings.path_template = path_template
        save_settings(self.settings)
        if self.name_template_edit.text().strip() != name_template:
            self.name_template_edit.setText(name_template)
        if self.path_template_edit.text().strip() != path_template:
            self.path_template_edit.setText(path_template)
        self._update_naming_preview()
        self.naming_status_label.setText("Шаблоны сохранены")
        log.info(
            "Шаблоны сохранены: имя=%r, путь=%r",
            name_template,
            path_template,
        )
        if self.analysis is not None and name_template != previous_name:
            if self._is_busy():
                self._pending_recluster = True
            else:
                self._recluster_timer.start()
            self._set_status(
                "Шаблоны сохранены — пересчитываю имена сетов…"
            )
        else:
            self._set_status("Шаблоны сохранены")

    # ---------- проверка качества и дубликаты ----------

    def _open_quality_dialog(self) -> None:
        if self._is_busy():
            return
        folder = self.folder
        if folder is None or not folder.is_dir():
            chosen = QFileDialog.getExistingDirectory(
                self,
                "Выберите папку для проверки качества",
                str(folder or Path.home()),
            )
            if not chosen:
                return
            folder = Path(chosen)
        dialog = QualityDialog(
            self,
            folder,
            QualityThresholds.from_settings(self.settings),
        )
        dialog.files_moved.connect(
            lambda moved, f=folder: self._on_tool_files_moved(moved, f)
        )
        dialog.exec()

    def _open_duplicates_dialog(self) -> None:
        if self._is_busy():
            return
        if self.folder is None or not self.folder.is_dir():
            self._set_status("Сначала выберите папку")
            QMessageBox.information(
                self,
                "Поиск дубликатов",
                "Сначала выберите папку с файлами (кнопка «Папка…»).",
            )
            return
        max_distance = int(
            getattr(self.settings, "duplicate_max_distance", 6) or 6
        )
        initial = None
        if self.analysis is not None and self.analysis.folder == self.folder:
            initial = list(
                getattr(self.analysis, "duplicate_groups", []) or []
            )
        dialog = DuplicateDialog(
            self,
            self.folder,
            max_distance=max_distance,
            initial_groups=initial,
        )
        dialog.files_moved.connect(
            lambda moved, f=self.folder: self._on_tool_files_moved(moved, f)
        )
        dialog.exec()

    def _on_tool_files_moved(self, moved: int, folder: Path | None = None) -> None:
        if not moved:
            return
        if self.analysis is None:
            return
        if folder is not None and self.analysis.folder != Path(folder):
            return
        self._stop_refinement()
        self.analysis = None
        self.table.setRowCount(0)
        self._update_preview()
        self._refresh_leftovers()
        self._fit_panels()
        self._update_move_button()
        self._update_merge_button()
        self._update_summary()
        self._update_duplicate_button()
        self.summary_label.setText(
            f"Перемещено файлов: {moved}. Нажмите «Сканировать», чтобы "
            "обработать оставшиеся."
        )
        self._set_status("Файлы перемещены")

    def _update_duplicate_button(self) -> None:
        if not hasattr(self, "btn_duplicates"):
            return
        ready = (
            self.folder is not None
            and self.folder.is_dir()
            and not self._is_busy()
        )
        self.btn_duplicates.setEnabled(bool(ready))

    # ---------- редактор действий ----------

    def _fill_actions_table(self, items: list[dict], status_text: str) -> None:
        self._actions_loading = True
        table = self.actions_table
        table.setRowCount(0)
        for item in items:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(row, 0, QTableWidgetItem(str(item.get("id", ""))))
            table.setItem(
                row, 1, QTableWidgetItem(str(item.get("label", "")))
            )
            nsfw_item = QTableWidgetItem("")
            nsfw_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            nsfw_item.setCheckState(
                Qt.CheckState.Checked
                if item.get("nsfw")
                else Qt.CheckState.Unchecked
            )
            table.setItem(row, 2, nsfw_item)
            prompts = list(item.get("prompts", []))
            prompts_item = QTableWidgetItem(" | ".join(prompts))
            prompts_item.setToolTip("\n".join(prompts))
            table.setItem(row, 3, prompts_item)
        self._actions_loading = False
        self.actions_status_label.setText(status_text)

    def _load_actions_to_table(self, status_text: str | None = None) -> None:
        catalog = get_action_catalog()
        self._fill_actions_table(
            catalog.items,
            status_text or f"Действий: {len(catalog.items)} · сохранено",
        )
        self._actions_dirty = False

    def _actions_table_changed(self, _item) -> None:
        if self._actions_loading:
            return
        self._actions_dirty = True
        self.actions_status_label.setText("Есть несохранённые изменения")

    def _add_action_row(self) -> None:
        table = self.actions_table
        used = {
            table.item(row, 0).text().strip().lower()
            for row in range(table.rowCount())
            if table.item(row, 0) is not None
        }
        used.update(get_action_catalog().ids)
        candidate = "new_action"
        suffix = 2
        while candidate in used or candidate == "unknown":
            candidate = f"new_action_{suffix}"
            suffix += 1
        row = table.rowCount()
        self._actions_loading = True
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(candidate))
        table.setItem(row, 1, QTableWidgetItem("новое действие"))
        nsfw_item = QTableWidgetItem("")
        nsfw_item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        nsfw_item.setCheckState(Qt.CheckState.Unchecked)
        table.setItem(row, 2, nsfw_item)
        table.setItem(row, 3, QTableWidgetItem(""))
        self._actions_loading = False
        self._actions_dirty = True
        self.actions_status_label.setText(
            "Добавлено действие — заполните ID, подпись и промпты"
        )
        table.selectRow(row)
        first = table.item(row, 0)
        if first is not None:
            table.scrollToItem(first)
            table.editItem(first)

    def _remove_action_rows(self) -> None:
        rows = sorted(
            {index.row() for index in self.actions_table.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            self.actions_status_label.setText(
                "Выделите строки действий для удаления"
            )
            return
        for row in rows:
            self.actions_table.removeRow(row)
        self._actions_dirty = True
        self.actions_status_label.setText(
            f"Удалено строк: {len(rows)} · не забудьте сохранить"
        )

    def _reset_action_rows(self) -> None:
        answer = QMessageBox.question(
            self,
            "Сброс действий",
            "Заменить таблицу исходным списком действий?\n\n"
            "Изменения вступят в силу только после нажатия «Сохранить».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._fill_actions_table(
            default_action_items(),
            "Загружен список по умолчанию · нажмите «Сохранить»",
        )
        self._actions_dirty = True

    def _collect_actions_from_table(self) -> list[dict]:
        items: list[dict] = []
        table = self.actions_table
        for row in range(table.rowCount()):
            id_item = table.item(row, 0)
            label_item = table.item(row, 1)
            nsfw_item = table.item(row, 2)
            prompts_item = table.item(row, 3)
            prompts_text = prompts_item.text() if prompts_item else ""
            prompts = [
                part.strip()
                for part in re.split(r"[|\n\r]+", prompts_text)
                if part.strip()
            ]
            items.append(
                {
                    "id": id_item.text().strip().lower() if id_item else "",
                    "label": label_item.text().strip() if label_item else "",
                    "nsfw": bool(
                        nsfw_item is not None
                        and nsfw_item.checkState() == Qt.CheckState.Checked
                    ),
                    "prompts": prompts,
                }
            )
        return items

    def _save_actions_from_table(self) -> None:
        if self._is_busy():
            return
        items = self._collect_actions_from_table()
        catalog = get_action_catalog()
        try:
            catalog.save(items)
        except ValueError as exc:
            self.actions_status_label.setText("Ошибка в списке действий")
            QMessageBox.warning(
                self, "Проверьте список действий", str(exc)
            )
            return
        except OSError as exc:
            self.actions_status_label.setText("Не удалось сохранить файл")
            self._error("Не удалось сохранить действия", str(exc))
            return

        self._load_actions_to_table(
            f"Сохранено: {len(catalog.items)} действий · кэш обновится"
        )
        self._refresh_facets_action_choices()
        self.hub.reset_theme_analyzer()
        log.info("Действия видео изменены в интерфейсе: %d", len(catalog.items))
        if self.analysis is not None:
            if self._is_busy():
                self._pending_recluster = True
                self._pending_force_themes = True
            else:
                self._force_themes_next = True
                self._recluster_timer.start()
            self._set_status(
                "Действия сохранены — пересчёт сетов…"
            )
        else:
            self._set_status(
                "Действия сохранены — применятся при сканировании"
            )

    # ---------- исключаемые слова в именах файлов ----------

    def _build_name_words_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        info = QLabel(
            "Слова из этого списка не считаются значимыми при поиске "
            "повторений в именах фото и видео (в любом месте имени, включая "
            "скобки в конце). По умолчанию исключены английские артикли, "
            "местоимения, предлоги, союзы и частицы, русские местоимения и "
            "служебные слова, а также типовые технические слова вроде IMG, "
            "video, photo, final, part. Регистр не важен; числа и случайные "
            "наборы букв/цифр игнорируются автоматически. После «Сохранить» "
            "сеты по именам пересчитываются."
        )
        info.setObjectName("hint")
        info.setWordWrap(True)
        layout.addWidget(info)

        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Поиск:"))
        self.words_filter_edit = QLineEdit()
        self.words_filter_edit.setPlaceholderText("Найти слово в списке…")
        self.words_filter_edit.setClearButtonEnabled(True)
        self.words_filter_edit.textChanged.connect(self._filter_words_table)
        filter_row.addWidget(self.words_filter_edit, 1)
        layout.addLayout(filter_row)

        self.words_table = QTableWidget(0, 2)
        self.words_table.setHorizontalHeaderLabels(["Слово", "Категория"])
        header = self.words_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.words_table.setColumnWidth(0, 220)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.words_table.verticalHeader().setVisible(False)
        self.words_table.verticalHeader().setDefaultSectionSize(32)
        self.words_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.words_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.words_table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.words_table.itemChanged.connect(self._words_table_changed)
        layout.addWidget(self.words_table, 1)

        controls = QHBoxLayout()
        self.btn_word_add = QPushButton("Добавить")
        self.btn_word_add.clicked.connect(self._add_word_row)
        self.btn_word_remove = QPushButton("Удалить")
        self.btn_word_remove.clicked.connect(self._remove_word_rows)
        self.btn_word_reset = QPushButton("По умолчанию")
        self.btn_word_reset.setToolTip(
            "Вернуть исходный список артиклей, местоимений и служебных слов"
        )
        self.btn_word_reset.clicked.connect(self._reset_word_rows)
        self.words_status_label = QLabel("")
        self.words_status_label.setObjectName("status")
        self.btn_word_save = QPushButton("Сохранить")
        self.btn_word_save.setObjectName("primary")
        self.btn_word_save.clicked.connect(self._save_words_from_table)
        controls.addWidget(self.btn_word_add)
        controls.addWidget(self.btn_word_remove)
        controls.addWidget(self.btn_word_reset)
        controls.addWidget(self.words_status_label, 1)
        controls.addWidget(self.btn_word_save)
        layout.addLayout(controls)

        self._inputs.extend(
            [
                self.words_table,
                self.words_filter_edit,
                self.btn_word_add,
                self.btn_word_remove,
                self.btn_word_reset,
                self.btn_word_save,
            ]
        )
        self._load_words_to_table()
        return page

    def _fill_words_table(self, items: list[dict], status_text: str) -> None:
        self._words_loading = True
        table = self.words_table
        table.setRowCount(0)
        for item in items:
            row = table.rowCount()
            table.insertRow(row)
            table.setItem(
                row, 0, QTableWidgetItem(str(item.get("word", "")))
            )
            table.setItem(
                row, 1, QTableWidgetItem(str(item.get("category", "")))
            )
        self._words_loading = False
        self.words_status_label.setText(status_text)
        self._filter_words_table()

    def _load_words_to_table(self, status_text: str | None = None) -> None:
        catalog = get_name_words()
        self._fill_words_table(
            catalog.items,
            status_text or f"Исключено слов: {len(catalog.words)} · сохранено",
        )
        self._words_dirty = False

    def _filter_words_table(self, *_args) -> None:
        if not hasattr(self, "words_table") or not hasattr(
            self, "words_filter_edit"
        ):
            return
        needle = (
            self.words_filter_edit.text().strip().lower().replace("ё", "е")
        )
        table = self.words_table
        for row in range(table.rowCount()):
            word_item = table.item(row, 0)
            category_item = table.item(row, 1)
            word = word_item.text().strip().lower() if word_item else ""
            category = (
                category_item.text().strip().lower() if category_item else ""
            )
            hidden = bool(needle) and (
                needle not in word and needle not in category
            )
            table.setRowHidden(row, hidden)

    def _words_table_changed(self, _item) -> None:
        if self._words_loading:
            return
        self._words_dirty = True
        self.words_status_label.setText("Есть несохранённые изменения")

    def _add_word_row(self) -> None:
        self.words_filter_edit.clear()
        table = self.words_table
        row = table.rowCount()
        self._words_loading = True
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(""))
        table.setItem(row, 1, QTableWidgetItem("своё"))
        self._words_loading = False
        self._words_dirty = True
        self.words_status_label.setText(
            "Добавлено слово — введите его и нажмите «Сохранить»"
        )
        table.selectRow(row)
        first = table.item(row, 0)
        if first is not None:
            table.scrollToItem(first)
            table.editItem(first)

    def _remove_word_rows(self) -> None:
        rows = sorted(
            {index.row() for index in self.words_table.selectedIndexes()},
            reverse=True,
        )
        if not rows:
            self.words_status_label.setText(
                "Выделите строки слов для удаления"
            )
            return
        for row in rows:
            self.words_table.removeRow(row)
        self._words_dirty = True
        self.words_status_label.setText(
            f"Удалено строк: {len(rows)} · не забудьте сохранить"
        )

    def _reset_word_rows(self) -> None:
        answer = QMessageBox.question(
            self,
            "Сброс списка слов",
            "Заменить список исключаемых слов значениями по умолчанию?\n\n"
            "Изменения вступят в силу только после нажатия «Сохранить».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.words_filter_edit.clear()
        self._fill_words_table(
            default_name_words(),
            "Загружен список по умолчанию · нажмите «Сохранить»",
        )
        self._words_dirty = True

    def _collect_words_from_table(self) -> list[dict]:
        items: list[dict] = []
        table = self.words_table
        for row in range(table.rowCount()):
            word_item = table.item(row, 0)
            category_item = table.item(row, 1)
            items.append(
                {
                    "word": word_item.text().strip() if word_item else "",
                    "category": (
                        category_item.text().strip()
                        if category_item
                        else ""
                    ),
                }
            )
        return items

    def _save_words_from_table(self) -> None:
        if self._is_busy():
            return
        items = self._collect_words_from_table()
        catalog = get_name_words()
        try:
            catalog.save(items)
        except ValueError as exc:
            self.words_status_label.setText("Ошибка в списке слов")
            QMessageBox.warning(
                self, "Проверьте список слов", str(exc)
            )
            return
        except OSError as exc:
            self.words_status_label.setText("Не удалось сохранить файл")
            self._error("Не удалось сохранить список слов", str(exc))
            return

        self._load_words_to_table(
            f"Сохранено: {len(catalog.words)} слов · сеты пересчитаются"
        )
        log.info(
            "Список исключаемых слов изменён: %d", len(catalog.words)
        )
        if self.analysis is not None:
            if self._is_busy():
                self._pending_recluster = True
            else:
                self._recluster_timer.start()
            self._set_status(
                "Список слов сохранён — пересчёт сетов…"
            )
        else:
            self._set_status(
                "Список слов сохранён — применится при сканировании"
            )

    # ---------- профили настроек ----------

    def _profile_by_id(self, profile_id: str) -> dict | None:
        for item in all_profiles():
            if item.get("id") == profile_id:
                return item
        return None

    def _refresh_profiles_combo(self, select_id: str | None = None) -> None:
        if not hasattr(self, "profile_combo"):
            return
        current = select_id or self.profile_combo.currentData()
        self.profile_combo.blockSignals(True)
        self.profile_combo.clear()
        self.profile_combo.addItem("— выберите профиль —", "")
        for item in all_profiles():
            suffix = "" if item.get("builtin") else " · свой"
            self.profile_combo.addItem(
                f"{item.get('name', '')}{suffix}", item.get("id")
            )
        index = self.profile_combo.findData(current) if current else 0
        if index < 0:
            index = 0
        self.profile_combo.setCurrentIndex(index)
        self.profile_combo.blockSignals(False)
        self._on_profile_changed()

    def _on_profile_changed(self, *_args) -> None:
        if not hasattr(self, "profile_combo"):
            return
        item = self._profile_by_id(str(self.profile_combo.currentData() or ""))
        if hasattr(self, "btn_profile_delete"):
            self.btn_profile_apply.setEnabled(item is not None)
            self.btn_profile_delete.setEnabled(
                bool(item is not None and not item.get("builtin"))
            )

    def _apply_selected_profile(self) -> None:
        if self._is_busy():
            return
        profile_id = str(self.profile_combo.currentData() or "")
        item = self._profile_by_id(profile_id)
        if item is None:
            self.profile_status_label.setText("Выберите профиль из списка")
            return
        validated = Settings.from_dict({**self.settings.to_dict(), **(item.get("values") or {})})
        for key, value in validated.to_dict().items():
            setattr(self.settings, key, value)
        save_settings(self.settings)
        self._load_settings_to_ui()
        self._refresh_profiles_combo(profile_id)
        self.profile_status_label.setText(
            f"Применён профиль «{item.get('name', '')}»"
        )
        self._set_status(
            f"Профиль «{item.get('name', '')}» применён"
        )
        if self.analysis is not None:
            if self._is_busy():
                self._pending_recluster = True
            else:
                self._recluster_timer.start()
        log.info("Применён профиль настроек: %s", item.get("name"))

    def _save_profile_as(self) -> None:
        name, ok = QInputDialog.getText(
            self, "Сохранить профиль", "Название профиля:"
        )
        if not ok or not name.strip():
            return
        def pop_profile_values(settings_dict: dict) -> dict:
            values = dict(settings_dict)
            for key in (
                "last_folder",
                "window_geometry",
                "sets_splitter_state",
                "leftovers_splitter_state",
                "preview_tile_size",
                "leftover_tile_size",
            ):
                values.pop(key, None)
            return values

        values = pop_profile_values(self.settings.to_dict())
        try:
            item = save_custom_profile(name.strip(), values)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Не удалось сохранить профиль", str(exc))
            return
        self._refresh_profiles_combo(item["id"])
        self.profile_status_label.setText(
            f"Профиль «{item['name']}» сохранён"
        )

    def _delete_selected_profile(self) -> None:
        profile_id = str(self.profile_combo.currentData() or "")
        item = self._profile_by_id(profile_id)
        if item is None:
            return
        if item.get("builtin"):
            QMessageBox.information(
                self,
                "Профиль настроек",
                "Встроенный профиль удалить нельзя.",
            )
            return
        answer = QMessageBox.question(
            self,
            "Удалить профиль",
            f"Удалить профиль «{item.get('name', '')}»?\n\n"
            "Текущие настройки при этом не изменятся.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            delete_custom_profile(profile_id)
        except OSError as exc:
            QMessageBox.warning(self, "Не удалось удалить профиль", str(exc))
            return
        self._refresh_profiles_combo()
        self.profile_status_label.setText("Профиль удалён")

    # ---------- настройки ----------

    def _show_settings(self) -> None:
        if hasattr(self, "facets_action_combo"):
            self._refresh_facets_action_choices()
        if hasattr(self, "name_template_edit"):
            self._update_naming_preview()
        self.pages.setCurrentWidget(self.settings_page)

    def _show_sets(self) -> None:
        self.pages.setCurrentWidget(self.main_page)
        self._fit_panels()

    # ---------- режим обучения ----------

    def _update_training_button(self) -> None:
        if hasattr(self, "btn_training"):
            self.btn_training.setEnabled(
                self.analysis is not None and not self._is_busy()
            )

    def _open_training_page(self) -> None:
        if self.analysis is None or self._is_busy():
            return
        self._stop_refinement()
        self._cancel_hover_preview()
        start_index = 0
        photo_set = self._row_set(self.table.currentRow())
        if photo_set is not None:
            start_index = photo_set.medoid
        self._training_changed = False
        self.training_page.load_analysis(self.analysis, start_index=start_index)
        self.pages.setCurrentWidget(self.training_page)

    def _on_training_changed(self) -> None:
        self._training_changed = True

    def _apply_training_to_current(self) -> None:
        if self.analysis is None or self._is_busy():
            return
        self._training_changed = True
        self._close_training_page()

    def _close_training_page(self) -> None:
        self.training_page.stop()
        self.pages.setCurrentWidget(self.main_page)
        self._fit_panels()
        if self._training_changed and self.analysis is not None:
            self._training_changed = False
            self.hub.reset_theme_analyzer()
            if self._is_busy():
                self._pending_recluster = True
                self._pending_force_themes = True
            else:
                self._force_themes_next = True
                self._recluster_timer.start()
            self._set_status(
                "Обучение сохранено — обновляю распознавание и сеты…"
            )
        else:
            self._set_status("Готово")

    def _load_settings_to_ui(self) -> None:
        self._updating = True
        s = self.settings
        self.min_spin.setValue(s.min_set_size)
        self.min_video_spin.setValue(s.min_video_set_size)
        self.threshold_slider.setValue(
            _threshold_to_slider(s.threshold, THRESHOLD_MIN)
        )
        self.weight_semantic_spin.setValue(
            int(round(float(s.weight_semantic) * 100))
        )
        self.weight_dino_spin.setValue(int(round(float(s.weight_dino) * 100)))
        self.weight_color_spin.setValue(
            int(round(float(s.weight_color) * 100))
        )
        self.weight_pose_spin.setValue(int(round(float(s.weight_pose) * 100)))
        self.name_spin.setValue(s.name_max_len)
        self.exif_check.setChecked(s.use_exif)
        self.exif_weight.setValue(int(round(s.exif_weight * 100)))
        self.settings.use_themes = True
        self.use_names_check.setChecked(bool(s.use_name_sets))
        self.color_split_check.setChecked(
            bool(getattr(s, "split_by_clothing_color", True))
        )
        self.text_split_check.setChecked(
            bool(getattr(s, "split_by_text", True))
        )
        self.dup_first_check.setChecked(
            bool(getattr(s, "find_duplicates_first", True))
        )
        self.duplicate_distance_spin.setValue(
            int(getattr(s, "duplicate_max_distance", 6) or 6)
        )
        ready = ffmpeg_available()
        self.use_videos_check.setChecked(s.use_videos and ready)
        self.use_videos_check.setEnabled(ready)
        if not ready:
            self.use_videos_check.setToolTip(
                "ffmpeg не найден: положите ffmpeg.exe в Runtime\\ffmpeg"
            )
        self.video_max_spin.setValue(s.video_max_duration)
        self.video_threshold_slider.setValue(
            _threshold_to_slider(s.video_threshold, THRESHOLD_MIN)
        )
        index = max(0, self.device_combo.findData(s.device))
        self.device_combo.setCurrentIndex(index)
        self.name_template_edit.setText(s.name_template or "")
        self.path_template_edit.setText(s.path_template or "{name}")
        self.quality_filter_check.setChecked(bool(s.filter_bad_quality))
        self.quality_min_side_spin.setValue(int(s.quality_min_side))
        self.quality_blur_spin.setValue(int(round(s.quality_blur)))
        self.quality_dark_spin.setValue(int(round(s.quality_dark)))
        self.quality_bright_spin.setValue(int(round(s.quality_bright)))
        self.quality_screenshot_check.setChecked(
            bool(s.quality_detect_screenshots)
        )
        self.nsfw_threshold_photo_spin.setValue(
            float(s.nsfw_threshold_photo)
        )
        self.nsfw_threshold_video_spin.setValue(
            float(s.nsfw_threshold_video)
        )
        self.nsfw_threshold_live_spin.setValue(float(s.nsfw_threshold_live))
        self.nsfw_threshold_anime_spin.setValue(float(s.nsfw_threshold_anime))
        self.nsfw_threshold_cartoon_spin.setValue(
            float(s.nsfw_threshold_cartoon)
        )
        self.nsfw_threshold_cgi_spin.setValue(float(s.nsfw_threshold_cgi))
        self.vlm_enabled_check.setChecked(bool(s.vlm_enabled))
        self.vlm_verify_color_check.setChecked(
            bool(getattr(s, "vlm_verify_color", True))
        )
        self.vlm_verify_action_check.setChecked(
            bool(getattr(s, "vlm_verify_action", True))
        )
        self.vlm_extended_limit_spin.setValue(
            int(getattr(s, "vlm_extended_limit", 60))
        )
        self.vlm_model_edit.setText(str(s.vlm_model_path or ""))
        self.vlm_mmproj_edit.setText(str(s.vlm_mmproj_path or ""))
        self.vlm_server_edit.setText(str(s.vlm_server_path or ""))
        self.vlm_low_spin.setValue(float(s.vlm_nsfw_low))
        self.vlm_high_spin.setValue(float(s.vlm_nsfw_high))
        self.vlm_gpu_layers_spin.setValue(int(s.vlm_gpu_layers))
        self._updating = False
        self._sync_exif_weight()
        self._sync_video_controls()
        self._update_naming_preview()
        self._refresh_vlm_status_label()

    def _sync_video_controls(self) -> None:
        ready = ffmpeg_available()
        self.use_videos_check.setEnabled(ready)
        on = self.use_videos_check.isChecked() and ready
        for widget in (
            self.video_max_spin,
            self.video_threshold_slider,
        ):
            widget.setEnabled(on)
        if hasattr(self, "duplicate_distance_spin"):
            self.duplicate_distance_spin.setEnabled(
                self.dup_first_check.isChecked()
            )

    def _sync_exif_weight(self) -> None:
        self.exif_weight.setEnabled(self.exif_check.isChecked())

    def _collect_settings(self) -> Settings:
        s = self.settings
        s.min_set_size = self.min_spin.value()
        s.min_video_set_size = self.min_video_spin.value()
        s.threshold = _slider_to_threshold(
            self.threshold_slider.value(), THRESHOLD_MIN
        )
        s.weight_semantic = self.weight_semantic_spin.value() / 100.0
        s.weight_dino = self.weight_dino_spin.value() / 100.0
        s.weight_color = self.weight_color_spin.value() / 100.0
        s.weight_pose = self.weight_pose_spin.value() / 100.0
        s.name_max_len = self.name_spin.value()
        s.use_exif = self.exif_check.isChecked()
        s.exif_weight = self.exif_weight.value() / 100.0
        s.use_themes = True
        s.use_name_sets = self.use_names_check.isChecked()
        s.split_by_clothing_color = self.color_split_check.isChecked()
        s.split_by_text = self.text_split_check.isChecked()
        s.find_duplicates_first = self.dup_first_check.isChecked()
        s.duplicate_max_distance = int(
            self.duplicate_distance_spin.value()
        )
        s.use_videos = self.use_videos_check.isChecked()
        s.video_max_duration = self.video_max_spin.value()
        s.video_threshold = _slider_to_threshold(
            self.video_threshold_slider.value(), THRESHOLD_MIN
        )
        s.filter_bad_quality = self.quality_filter_check.isChecked()
        s.quality_min_side = self.quality_min_side_spin.value()
        s.quality_blur = float(self.quality_blur_spin.value())
        s.quality_dark = float(self.quality_dark_spin.value())
        s.quality_bright = float(self.quality_bright_spin.value())
        s.quality_detect_screenshots = (
            self.quality_screenshot_check.isChecked()
        )
        s.nsfw_threshold_photo = float(self.nsfw_threshold_photo_spin.value())
        s.nsfw_threshold_video = float(self.nsfw_threshold_video_spin.value())
        s.nsfw_threshold_live = float(self.nsfw_threshold_live_spin.value())
        s.nsfw_threshold_anime = float(self.nsfw_threshold_anime_spin.value())
        s.nsfw_threshold_cartoon = float(
            self.nsfw_threshold_cartoon_spin.value()
        )
        s.nsfw_threshold_cgi = float(self.nsfw_threshold_cgi_spin.value())
        s.vlm_enabled = self.vlm_enabled_check.isChecked()
        s.vlm_verify_color = self.vlm_verify_color_check.isChecked()
        s.vlm_verify_action = self.vlm_verify_action_check.isChecked()
        s.vlm_extended_limit = int(self.vlm_extended_limit_spin.value())
        s.vlm_model_path = self.vlm_model_edit.text().strip()
        s.vlm_mmproj_path = self.vlm_mmproj_edit.text().strip()
        s.vlm_server_path = self.vlm_server_edit.text().strip()
        s.vlm_nsfw_low = float(self.vlm_low_spin.value())
        s.vlm_nsfw_high = float(self.vlm_high_spin.value())
        s.vlm_gpu_layers = int(self.vlm_gpu_layers_spin.value())
        s.device = self.device_combo.currentData()
        s.clamp()
        return s

    def _settings_changed(self, *_args) -> None:
        if self._updating:
            return
        self._stop_refinement()
        self._sync_exif_weight()
        self._sync_video_controls()
        self._refresh_vlm_status_label()
        self._collect_settings()
        save_settings(self.settings)
        if self.analysis is not None:
            if self._is_busy():
                self._pending_recluster = True
            else:
                self._recluster_timer.start()
        else:
            self._set_status("Настройки сохранены")

    def _device_changed(self, *_args) -> None:
        if self._updating:
            return
        self._stop_refinement()
        self._collect_settings()
        save_settings(self.settings)
        self._set_status(
            "Устройство изменится при следующем сканировании"
        )

    def _apply_and_recluster(self) -> None:
        if self.analysis is None:
            return
        if self._is_busy():
            self._pending_recluster = True
            return
        self._force_themes_next = self._force_themes_next or self._pending_force_themes
        self._pending_force_themes = False
        log.info(
            "Пересчёт сетов: порог=%.2f, мин.фото=%d, мин.видео=%d, "
            "EXIF=%s %.0f%%",
            self.settings.threshold,
            self.settings.min_set_size,
            self.settings.min_video_set_size,
            self.settings.use_exif,
            self.settings.exif_weight * 100,
        )
        preserved = {
            str(self.analysis.photos[s.medoid].path): s.name
            for s in self.analysis.sets
            if not s.auto_name
        }
        force_themes = self._force_themes_next
        self._force_themes_next = False
        self._start_worker(
            ReclusterWorker(
                self.analysis,
                self.settings,
                self.hub,
                preserved,
                force_themes=force_themes,
            ),
            "Пересчёт сетов…",
        )

    # ---------- работа ----------

    def _sync_footer_actions(self) -> None:
        show = self.pages.currentWidget() is self.main_page
        for button in (self.btn_merge, self.btn_logs, self.btn_open,
                       self.btn_move, self.btn_undo_move):
            button.setVisible(show)

    def _set_status(self, text: str) -> None:
        self.status_label.setText(" ".join(str(text).splitlines()))
        self.status_label.setToolTip(text)
        self.btn_scan.setToolTip(text)
        self.footer_info.setCurrentWidget(self.status_label)
        if self._is_busy():
            self._status_timer.stop()
        else:
            self._status_timer.start()

    def _on_progress(self, value: int) -> None:
        self.btn_scan.setText(f"Обработка {max(0, min(100, int(value)))}%")

    def _is_busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def _set_busy(self, busy: bool) -> None:
        for widget in [
            self.btn_pick,
            self.btn_scan,
            self.btn_duplicates,
            *self._inputs,
            self.table,
            self.leftovers_list,
            self.btn_add_to_set,
            self.btn_new_set,
            self.btn_open_leftover,
            self.btn_merge,
            self.btn_undo_move,
        ]:
            widget.setEnabled(not busy)
        self.btn_training.setEnabled((not busy) and self.analysis is not None)
        self.cancel_btn.setVisible(busy)
        self.btn_scan.setText("Обработка…" if busy else "Сканировать")
        if busy:
            self._status_timer.stop()
            self.footer_info.setCurrentWidget(self.status_label)
        else:
            self.footer_info.setCurrentWidget(self.summary_label)
            self.btn_scan.setToolTip("Сканировать выбранную папку (F5)")
        if not busy:
            self.filter_text_check.setEnabled(self.settings.split_by_text)
            if not self.settings.split_by_text:
                self.filter_text_check.setChecked(False)
            self._sync_exif_weight()
            self._sync_video_controls()
            self._update_leftover_actions()
            self._update_move_button()
            self._update_merge_button()
            self._update_duplicate_button()
            self.btn_preview_prev.setEnabled(self._preview_page > 0)
            self.btn_preview_next.setEnabled((self._preview_page + 1) * PREVIEW_PAGE_SIZE < self._preview_total)

    def _pick_folder(self) -> None:
        if self._is_busy():
            return
        start = str(self.folder) if self.folder else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self, "Выберите папку с фотографиями", start
        )
        if not chosen:
            return
        self._stop_refinement()
        self.folder = Path(chosen)
        self.path_edit.setText(chosen)
        self.btn_open.setEnabled(True)
        log.info("Выбрана папка: %s", chosen)
        self.settings.last_folder = chosen
        save_settings(self.settings)
        self.analysis = None
        self.table.setRowCount(0)
        self._update_preview()
        self._refresh_leftovers()
        self._fit_panels()
        self._update_summary()
        self._update_move_button()
        self._update_merge_button()
        self.start_scan()

    def start_scan(self) -> None:
        if self._is_busy():
            return
        if self.pages.currentWidget() is not self.main_page:
            self._show_sets()
        if self.folder is None:
            self._pick_folder()
            return
        if not self.folder.is_dir():
            self._error("Папка не найдена", str(self.folder))
            return
        log.info(
            "Сканирование: %s | мин.фото=%d, мин.видео=%d, порог=%.2f, "
            "EXIF=%s %.0f%%, имя=%d",
            self.folder,
            self.settings.min_set_size,
            self.settings.min_video_set_size,
            self.settings.threshold,
            self.settings.use_exif,
            self.settings.exif_weight * 100,
            self.settings.name_max_len,
        )
        self._started_at = time.monotonic()
        preserved: dict[str, str] = {}
        if self.analysis is not None and self.analysis.folder == self.folder:
            preserved = {
                str(self.analysis.photos[s.medoid].path): s.name
                for s in self.analysis.sets
                if not s.auto_name
            }
        self.analysis = None
        self.table.setRowCount(0)
        self._update_preview()
        self._refresh_leftovers()
        self._fit_panels()
        self._update_summary()
        self._update_move_button()
        self._update_merge_button()
        self.summary_label.setText("Идёт сканирование…")
        self._start_worker(
            AnalyzeWorker(self.folder, self.settings, self.hub, preserved),
            "Сканирование папки…",
        )

    def _start_worker(self, worker, status: str) -> None:
        self._stop_refinement()
        self._started_at = time.monotonic()
        self.worker = worker
        worker.status.connect(self._set_status)
        worker.progress.connect(self._on_progress)
        worker.done.connect(self._on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self._set_status(status)
        self._set_busy(True)
        worker.start()

    def _cancel_worker(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self._set_status("Останавливаю…")
            self.worker.cancel()

    def _on_cancelled(self) -> None:
        if self.analysis is None:
            # Сканирование остановлено: показываем, сколько успело
            # сохраниться, чтобы было понятно, что можно продолжить.
            entry = read_checkpoint(self.folder) if self.folder else None
            if (
                entry
                and entry.get("stage") not in ("", "done")
                and int(entry.get("done", 0)) > 0
            ):
                self._set_status(
                    "Остановлено: "
                    + describe_checkpoint(entry)
                    + " — прогресс сохранён, можно продолжить"
                )
            else:
                self._set_status(
                    "Остановлено — прогресс сохранён, можно продолжить"
                )
            self._update_summary()
            self.summary_label.setText("Сканирование остановлено")
            self._update_move_button()
            self._update_merge_button()
            return
        self._set_status("Отменено")

    def _on_failed(self, message: str) -> None:
        self._set_status("Ошибка")
        if self.analysis is None:
            self._update_summary()
        log.error("Операция не выполнена: %s", message)
        self._error("Не удалось выполнить операцию", message)

    def _on_worker_finished(self) -> None:
        worker = self.worker
        self.worker = None
        if worker is not None:
            worker.deleteLater()
        if self._closing:
            return
        self._set_busy(False)
        if not self.status_label.text().startswith("Готово"):
            self._set_status(self.status_label.text())
        self.cancel_btn.setVisible(False)
        if (
            self._pending_recluster
            and self.analysis is not None
            and not self._is_busy()
        ):
            self._pending_recluster = False
            if self._pending_force_themes:
                self._pending_force_themes = False
                self._force_themes_next = True
            self._recluster_timer.start()

        elif self._refine_requested:
            QTimer.singleShot(0, self._start_refinement)

    def _on_done(self, result) -> None:
        if self._closing:
            return
        if isinstance(result, Analysis):
            if self._manual_edits is None or self._manual_edits.folder != normalized_path(result.folder):
                self._manual_edits = ManualEdits(result.folder)
            self._manual_edits.apply(result)
            self.analysis = result
            for group in result.sets:
                self._refresh_set_theme(group)
            self._manual_baseline = manual_layout(result)
            self._manual_undo.clear()
            self._manual_redo.clear()
            self._refine_requested = True
            self._fill_table()
            self._update_summary()
            note = ""
            if self.hub.captioner.error:
                note = " · именование через BLIP"
            self._set_status(f"Готово{note}")
            elapsed = (
                time.monotonic() - self._started_at if self._started_at else 0.0
            )
            log.info(
                "Анализ завершён: файлов=%d, сетов=%d, вне сетов=%d, "
                "ошибок=%d, %.1f c",
                result.total,
                len(result.sets),
                result.leftover_count,
                len(result.errors),
                elapsed,
            )
        elif isinstance(result, dict):
            if "restored" in result:
                self.analysis = None
                self.table.setRowCount(0)
                self._refresh_leftovers()
                self._update_preview()
                self._update_summary()
                self._set_status(f"Возвращено файлов: {result['restored']}")
                if result.get("errors"):
                    self._error("Часть файлов не возвращена", "\n".join(result["errors"][:8]))
            else:
                self._on_move_done(result)

    # ---------- таблица ----------

    def _save_manual_edits(self, record_history: bool = True) -> None:
        if self.analysis is None or self._manual_baseline is None:
            return
        try:
            if self._manual_edits is None:
                self._manual_edits = ManualEdits(self.analysis.folder)
            before_edits = copy.deepcopy(self._manual_edits.data)
            self._manual_edits.capture(self._manual_baseline, self.analysis)
            after = manual_layout(self.analysis)
            if record_history and after != self._manual_baseline:
                self._manual_undo.append((self._manual_baseline, after, before_edits,
                                          copy.deepcopy(self._manual_edits.data)))
                self._manual_undo = self._manual_undo[-50:]
                self._manual_redo.clear()
            self._manual_baseline = manual_layout(self.analysis)
        except OSError:
            log.exception("Не удалось сохранить ручные правки")
            self._set_status("Не удалось сохранить ручные правки на диск")

    def _restore_manual_history(self, entry, redo: bool) -> None:
        self._stop_refinement()
        snapshot = entry[1] if redo else entry[0]
        self._manual_edits.data = snapshot
        self._manual_edits.apply(self.analysis)
        self._manual_edits.data = copy.deepcopy(entry[3] if redo else entry[2])
        try:
            self._manual_edits.save()
        except OSError:
            log.exception("Не удалось сохранить отмену ручной правки")
        self._manual_baseline = manual_layout(self.analysis)
        self._fill_table()
        self._update_summary()

    def _undo_manual(self) -> None:
        focus = QApplication.focusWidget()
        if isinstance(focus, QLineEdit):
            focus.undo()
            return
        if self.pages.currentWidget() is not self.main_page:
            return
        if self.analysis is None or self._is_busy() or not self._manual_undo:
            return
        entry = self._manual_undo.pop()
        self._restore_manual_history(entry, False)
        self._manual_redo.append(entry)

    def _redo_manual(self) -> None:
        focus = QApplication.focusWidget()
        if isinstance(focus, QLineEdit):
            focus.redo()
            return
        if self.pages.currentWidget() is not self.main_page:
            return
        if self.analysis is None or self._is_busy() or not self._manual_redo:
            return
        entry = self._manual_redo.pop()
        self._restore_manual_history(entry, True)
        self._manual_undo.append(entry)

    def _undo_move(self) -> None:
        if self._is_busy() or self.folder is None:
            return
        journal = latest_move(self.folder)
        if journal is None:
            self._set_status("В этой папке нет перемещений для отмены")
            return
        self._start_worker(UndoMoveWorker(journal), "Возвращаю файлы…")

    def _stop_refinement(self) -> None:
        self._refine_generation += 1
        self._refine_requested = False
        if self._refine_worker is not None:
            self._refine_worker.cancel()
        self.refine_cancel.hide()
        self.refine_cancel.setToolTip("Фоновое уточнение VLM")

    def _start_refinement(self) -> None:
        if self._closing or self._is_busy() or self._refine_worker is not None:
            return
        if not self._refine_requested or self.analysis is None:
            return
        self._refine_requested = False
        if not self.settings.vlm_enabled or not self.settings.use_themes:
            return
        ok, _ = vlm_status(True, self.settings.vlm_model_path,
                           self.settings.vlm_mmproj_path, self.settings.vlm_server_path)
        if not ok:
            return
        generation = self._refine_generation
        worker = RefineWorker(self.analysis, self.settings, self.hub)
        self._refine_worker = worker
        self.refine_cancel.setToolTip("Фоновое уточнение VLM…")
        self.refine_cancel.show()
        worker.status.connect(lambda text: self.refine_cancel.setToolTip(text)
                              if generation == self._refine_generation else None)
        worker.done.connect(lambda result: self._on_refinement_done(result, generation))
        worker.failed.connect(lambda message: self._set_status("Уточнение недоступно: " + message)
                              if generation == self._refine_generation else None)
        worker.finished.connect(self._on_refinement_finished)
        worker.start()

    def _on_refinement_done(self, result: Analysis, generation: int) -> None:
        if self._closing or generation != self._refine_generation or self.analysis is None:
            return
        focus = QApplication.focusWidget()
        if (QApplication.activeModalWidget() is not None
                or QApplication.activePopupWidget() is not None
                or QApplication.mouseButtons()
                or (isinstance(focus, QLineEdit) and self.table.isAncestorOf(focus))):
            QTimer.singleShot(150, lambda: self._on_refinement_done(result, generation))
            return
        selected = self._row_set(self.table.currentRow())
        selected_key = self.analysis.photos[selected.medoid].cache_key if selected else ""
        unchecked = {
            self.analysis.photos[j].cache_key
            for i, g in enumerate(self.analysis.sets)
            if self.table.item(i, 0) is not None
            and self.table.item(i, 0).checkState() != Qt.CheckState.Checked
            for j in g.members
        }
        duplicate_item = self.table.item(len(self.analysis.sets), 0)
        duplicate_state = duplicate_item.checkState() if duplicate_item is not None else Qt.CheckState.Checked
        # Includes edits made while the snapshot ran, even after a disk error.
        if self._manual_edits is not None:
            self._manual_edits.apply(result)
        self.analysis = result
        for group in result.sets:
            self._refresh_set_theme(group)
        self._manual_baseline = manual_layout(result)
        row = next((i for i, g in enumerate(result.sets)
                    if any(result.photos[j].cache_key == selected_key for j in g.members)), 0)
        self._fill_table(select_row=row)
        self._updating = True
        for i, group in enumerate(result.sets):
            if any(result.photos[j].cache_key in unchecked for j in group.members):
                self.table.item(i, 0).setCheckState(Qt.CheckState.Unchecked)
        if result.duplicates:
            self.table.item(len(result.sets), 0).setCheckState(duplicate_state)
        self._updating = False
        self._update_move_button()
        self._update_summary()
        self._set_status("Уточнение VLM завершено")

    def _on_refinement_finished(self) -> None:
        worker = self._refine_worker
        self._refine_worker = None
        if worker is not None:
            worker.deleteLater()
        self.refine_cancel.hide()
        if self._refine_requested and not self._closing:
            QTimer.singleShot(0, self._start_refinement)

    def _thumb(self, photo, size: int):
        return thumbnail(
            photo.path,
            size,
            is_video=photo.is_video,
            duration=photo.duration,
            cache_key=photo.cache_key,
        )

    def _remember_check_item(self, item: QTableWidgetItem) -> None:
        keys = item.data(MEDIA_KEYS_ROLE) or []
        if item.checkState() == Qt.CheckState.Checked:
            self._unchecked_media.difference_update(keys)
        else:
            self._unchecked_media.update(keys)

    def _fill_table(self, select_row: int | None = None) -> None:
        self._search_text_cache.clear()
        self._uncertain_cache.clear()
        self._filter_timer.stop()
        folder = normalized_path(self.analysis.folder) if self.analysis is not None else ""
        same_folder = bool(folder and folder == self._selection_folder)
        old_row = self.table.currentRow()
        old_item = self.table.item(old_row, 0)
        focus_keys = set(old_item.data(MEDIA_KEYS_ROLE) or []) if old_item is not None else set()
        scroll = self.table.verticalScrollBar().value()
        if same_folder:
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                if item is not None:
                    self._remember_check_item(item)
        elif folder:
            self._unchecked_media.clear()
            self._selection_folder = folder
        if self.analysis is not None and not self.settings.split_by_text:
            from core.text_detect import clear_text_flags
            clear_text_flags(self.analysis.photos)
            for group in self.analysis.sets:
                group.has_text = False
        self._updating = True
        blocker = QSignalBlocker(self.table)
        self.table.setRowCount(0)
        if self.analysis is None:
            self._updating = False
            self.filter_info_label.setText("")
            self._refresh_leftovers()
            blocker.unblock()
            self._update_preview()
            self._update_move_button()
            self._update_merge_button()
            return

        sets = self.analysis.sets
        photos = self.analysis.photos
        photo_keys = [photo.cache_key for photo in photos]
        row_height = max(24, min(64, int(self._table_icon)))
        self.table.verticalHeader().setDefaultSectionSize(row_height)
        self.table.setColumnWidth(0, 40)
        duplicates = list(getattr(self.analysis, "duplicates", []) or [])
        dup_row = len(sets) if duplicates else -1
        self.table.setRowCount(len(sets) + (1 if duplicates else 0))

        for row, photo_set in enumerate(sets):
            check_item = QTableWidgetItem()
            check_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            keys = [photo_keys[index] for index in photo_set.members]
            check_item.setData(MEDIA_KEYS_ROLE, keys)
            check_item.setCheckState(Qt.CheckState.Unchecked if self._unchecked_media.intersection(keys)
                                     else Qt.CheckState.Checked)
            check_item.setData(Qt.ItemDataRole.UserRole, row)
            medoid = photos[photo_set.medoid]
            check_item.setToolTip(_media_title(medoid))
            self.table.setItem(row, 0, check_item)

            name_item = QTableWidgetItem(photo_set.name)
            if photo_set.review_required:
                name_item.setForeground(QBrush(QColor("#d9b36c")))
            name_tip = "Двойной клик — переименовать папку"
            if photo_set.review_required:
                name_tip += "\nМалый сет: проверьте состав перед раскладкой"
            if photo_set.clothing_color_label not in ("", "—"):
                name_tip += f"\nЦвет одежды: {photo_set.clothing_color_label}"
            try:
                path_parts = render_set_path(
                    self.settings.path_template,
                    photo_set,
                    photos,
                    max_len=48,
                )
                name_tip += "\nПуть при раскладке: " + "/".join(path_parts)
            except ValueError:
                pass
            name_item.setToolTip(name_tip)
            self.table.setItem(row, 1, name_item)

            theme_parts = [photo_set.theme_label or "—"]
            if photo_set.clothing_color_label not in ("", "—"):
                theme_parts.append(photo_set.clothing_color_label)
            if photo_set.nsfw:
                theme_parts.append("NSFW")
            if getattr(photo_set, "has_text", False):
                theme_parts.append("текст")
            theme_item = QTableWidgetItem(" · ".join(theme_parts))
            theme_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            theme_tip = (
                "Тема сета: люди, селфи, поза. Учитывается всегда."
            )
            if photo_set.clothing_color_label not in ("", "—"):
                theme_tip += f"\nЦвет одежды: {photo_set.clothing_color_label}"
            if getattr(photo_set, "has_text", False):
                theme_tip += "\nНа фото есть текст"
            if photo_set.nsfw:
                theme_tip += "\nNSFW-сет"
                theme_item.setForeground(QBrush(QColor("#ff9b9b")))
            elif photo_set.clothing_color_label == "смешано":
                theme_item.setForeground(QBrush(QColor("#d9b36c")))
            theme_item.setToolTip(theme_tip)
            self.table.setItem(row, 2, theme_item)

            action_text = photo_set.action_label or "—"
            action_conf = float(
                getattr(medoid, "action_confidence", 0.0) or 0.0
            )
            if medoid.action not in ("", "unknown") and action_conf > 0.0:
                action_text += f" · {int(round(action_conf * 100))}%"
            action_item = QTableWidgetItem(action_text)
            action_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            action_tip = (
                "Действие видео (танец, ходьба, разговор и т. п.). "
                "Видео с разными действиями расходятся по разным сетам."
            )
            extra_labels = []
            for action_id in getattr(medoid, "extra_actions", []) or []:
                label = get_action_catalog().label(str(action_id))
                if (
                    label not in ("", "—")
                    and label != photo_set.action_label
                    and label not in extra_labels
                ):
                    extra_labels.append(label)
            if extra_labels:
                action_tip = (
                    f"Основное действие: {photo_set.action_label}\n"
                    f"Также: {', '.join(extra_labels)}"
                )
            if medoid.action not in ("", "unknown"):
                action_tip += (
                    f"\nУверенность действия: {int(round(action_conf * 100))}%"
                )
            detail_label = getattr(medoid, "action_detail_label", "")
            if detail_label and detail_label != "—":
                action_tip += f"\nУточнение: {detail_label}"
            view_label = getattr(medoid, "view_label", "")
            if view_label and view_label != "—":
                action_tip += f"\nВид: {view_label}"
            clothing_label = getattr(medoid, "clothing_color_label", "")
            if clothing_label and clothing_label != "—":
                action_tip += f"\nЦвет одежды: {clothing_label}"
            action_item.setToolTip(action_tip)
            self.table.setItem(row, 3, action_item)

            count_item = QTableWidgetItem(str(photo_set.size))
            count_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            video_count = sum(
                1 for index in photo_set.members if photos[index].is_video
            )
            count_item.setToolTip(
                f"Файлов: {photo_set.size}"
                + (f" · видео: {video_count}" if video_count else "")
            )
            self.table.setItem(row, 4, count_item)

        if duplicates:
            row = dup_row
            check_item = QTableWidgetItem()
            check_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            keys = [photo_keys[index] for index in duplicates]
            check_item.setData(MEDIA_KEYS_ROLE, keys)
            check_item.setCheckState(Qt.CheckState.Unchecked if self._unchecked_media.intersection(keys)
                                     else Qt.CheckState.Checked)
            check_item.setData(Qt.ItemDataRole.UserRole, -1)
            check_item.setToolTip(
                "Дубликаты скрыты из сетов и «Вне сетов».\n"
                "Галочка — перенести их в папку _Дубликаты при раскладке."
            )
            self.table.setItem(row, 0, check_item)

            name_item = QTableWidgetItem("Дубликаты")
            name_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            )
            name_item.setToolTip(
                f"Скрыто дубликатов: {len(duplicates)}\n"
                "Они не показываются ни в сетах, ни в «Вне сетов».\n"
                "Откройте строку, чтобы посмотреть миниатюры; при "
                "подтверждённой раскладке переносятся в _Дубликаты."
            )
            self.table.setItem(row, 1, name_item)

            groups = list(
                getattr(self.analysis, "duplicate_groups", []) or []
            )
            kinds = {str(getattr(g, "kind", "")) for g in groups}
            if kinds == {"exact"}:
                kind_text = "точные копии"
            elif "similar" in kinds and "exact" not in kinds:
                kind_text = "похожие кадры"
            else:
                kind_text = "копии и похожие"
            theme_item = QTableWidgetItem(kind_text)
            theme_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            theme_item.setForeground(QBrush(QColor("#d9b36c")))
            theme_item.setToolTip(
                "Результат поиска дубликатов до раскладки по сетам. "
                "Лучший файл каждой группы остаётся в обычной раскладке."
            )
            self.table.setItem(row, 2, theme_item)

            action_item = QTableWidgetItem("_Дубликаты")
            action_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            action_item.setToolTip(
                "Папка, куда попадут отмеченные дубликаты при нажатии "
                "«Разложить»."
            )
            self.table.setItem(row, 3, action_item)

            count_item = QTableWidgetItem(str(len(duplicates)))
            count_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            count_item.setToolTip(
                f"Дубликатов: {len(duplicates)} · групп: {len(groups)}"
            )
            self.table.setItem(row, 4, count_item)

        self._updating = False
        self._update_move_button()
        self._update_merge_button()
        total_rows = len(sets) + (1 if duplicates else 0)
        if total_rows:
            row = 0 if select_row is None else int(select_row)
            if select_row is None and same_folder:
                row = max(0, old_row)
                for candidate in range(total_rows):
                    keys = self.table.item(candidate, 0).data(MEDIA_KEYS_ROLE) or []
                    if focus_keys.intersection(keys):
                        row = candidate
                        break
            row = max(0, min(total_rows - 1, row))
            if row == dup_row and not duplicates:
                row = max(0, len(sets) - 1)
            self.table.selectRow(row)
        blocker.unblock()
        self._apply_table_filters()
        self._update_preview()
        self._refresh_leftovers()
        self._update_merge_button()
        if select_row is None and same_folder:
            self.table.verticalScrollBar().setValue(scroll)
        self._fit_panels()

    @staticmethod
    def _normalize_search(text: str) -> str:
        return str(text or "").lower().replace("ё", "е").strip()

    def _photo_is_uncertain(self, photo) -> bool:
        if getattr(photo, "manual_labels", False):
            return False
        try:
            if float(getattr(photo, "adapter_alpha", 0.0) or 0.0) > 0.05:
                return True
            score = float(getattr(photo, "nsfw_score", 0.0) or 0.0)
            threshold = float(
                getattr(photo, "nsfw_threshold", 0.5) or 0.5
            )
            if abs(score - threshold) < 0.12:
                return True
            style = str(getattr(photo, "style", "unknown") or "unknown")
            if style == "unknown" or float(
                getattr(photo, "style_confidence", 0.0) or 0.0
            ) < 0.42:
                return True
            action = str(getattr(photo, "action", "unknown") or "unknown")
            if photo.is_video:
                if action == "unknown" or float(
                    getattr(photo, "action_confidence", 0.0) or 0.0
                ) < 0.35:
                    return True
            elif action == "unknown" and str(
                getattr(photo, "theme", "unknown") or ""
            ) != "no_people":
                return True
        except (TypeError, ValueError):
            return True
        return False

    def _set_is_uncertain(self, photo_set) -> bool:
        if self.analysis is None:
            return False
        key = id(photo_set)
        if key in self._uncertain_cache:
            return self._uncertain_cache[key]
        photos = self.analysis.photos
        result = any(
            self._photo_is_uncertain(photos[index])
            for index in photo_set.members
        )
        self._uncertain_cache[key] = result
        return result

    def _set_search_text(self, photo_set) -> str:
        key = id(photo_set)
        if key in self._search_text_cache:
            return self._search_text_cache[key]
        parts = [
            photo_set.name,
            photo_set.theme_label,
            photo_set.action_label,
            photo_set.style_label,
            photo_set.clothing_color,
            photo_set.clothing_color_label,
            "text текст" if getattr(photo_set, "has_text", False) else "",
            "nsfw" if photo_set.nsfw else "sfw",
        ]
        if self.analysis is not None:
            photos = self.analysis.photos
            catalog = get_action_catalog()
            for index in photo_set.members:
                if not (0 <= index < len(photos)):
                    continue
                photo = photos[index]
                parts.extend(
                    [
                        photo.rel,
                        photo.action_label,
                        photo.style_label,
                        photo.clothing_color_label,
                        getattr(photo, "action_detail_label", ""),
                        getattr(photo, "view_label", ""),
                    ]
                )
                for extra in getattr(photo, "extra_actions", []) or []:
                    parts.append(catalog.label(str(extra)))
        result = self._normalize_search(" ".join(str(part or "") for part in parts))
        self._search_text_cache[key] = result
        return result

    def _schedule_table_filters(self, *_args) -> None:
        self._filter_timer.start()

    def _apply_table_filters(self, *_args) -> None:
        self._filter_timer.stop()
        if not hasattr(self, "filter_edit") or not hasattr(self, "table"):
            return
        if self.analysis is None:
            self.filter_info_label.setText("")
            return
        query = self._normalize_search(self.filter_edit.text())
        tokens = query.split()
        only_nsfw = self.filter_nsfw_check.isChecked()
        only_video = self.filter_video_check.isChecked()
        only_text = self.filter_text_check.isChecked()
        only_uncertain = self.filter_uncertain_check.isChecked()
        active = bool(
            tokens or only_nsfw or only_video or only_text or only_uncertain
        )
        total_rows = self.table.rowCount()
        shown = 0
        photos = self.analysis.photos
        dup_row = (
            len(self.analysis.sets)
            if getattr(self.analysis, "duplicates", None)
            else -1
        )
        for row in range(total_rows):
            photo_set = self._row_set(row)
            hidden = False
            if row == dup_row:
                if only_nsfw or only_video or only_text or only_uncertain:
                    hidden = True
                if not hidden and tokens:
                    haystack = (
                        "дубликаты duplicate дубликат точные копии похожие "
                        "кадры _дубликаты"
                    )
                    if not all(token in haystack for token in tokens):
                        hidden = True
            elif photo_set is None:
                hidden = True
            else:
                if only_nsfw and not photo_set.nsfw:
                    hidden = True
                if not hidden and only_video and not any(
                    photos[index].is_video for index in photo_set.members
                ):
                    hidden = True
                if not hidden and only_text and not bool(
                    getattr(photo_set, "has_text", False)
                ):
                    hidden = True
                if not hidden and only_uncertain and not self._set_is_uncertain(
                    photo_set
                ):
                    hidden = True
                if not hidden and tokens:
                    haystack = self._set_search_text(photo_set)
                    if not all(token in haystack for token in tokens):
                        hidden = True
            self.table.setRowHidden(row, hidden)
            if not hidden:
                shown += 1
        if active:
            self.filter_info_label.setText(
                f"Показано сетов: {shown} из {total_rows}"
            )
        else:
            self.filter_info_label.setText("")
        if total_rows and shown == 0:
            self.table.setCurrentCell(-1, -1)
            self._update_preview()
        elif total_rows:
            row = self.table.currentRow()
            if row < 0 or self.table.isRowHidden(row):
                for candidate in range(total_rows):
                    if not self.table.isRowHidden(candidate):
                        self.table.selectRow(candidate)
                        break

    def _reset_table_filters(self) -> None:
        self.filter_edit.blockSignals(True)
        self.filter_edit.clear()
        self.filter_edit.blockSignals(False)
        for check in (
            self.filter_nsfw_check,
            self.filter_video_check,
            self.filter_text_check,
            self.filter_uncertain_check,
        ):
            check.blockSignals(True)
            check.setChecked(False)
            check.blockSignals(False)
        self._apply_table_filters()

    def _row_set(self, row: int) -> PhotoSet | None:
        if self.analysis is None or row < 0:
            return None
        if row >= len(self.analysis.sets):
            return None
        return self.analysis.sets[row]

    def _is_duplicates_row(self, row: int) -> bool:
        if self.analysis is None or row < 0:
            return False
        return bool(
            getattr(self.analysis, "duplicates", None)
        ) and int(row) == len(self.analysis.sets)

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating or self.analysis is None:
            return
        if item.column() == 0:
            self._remember_check_item(item)
            self._update_move_button()
            return
        if item.column() != 1:
            return
        photo_set = self._row_set(item.row())
        if photo_set is None:
            return
        name = slugify(item.text(), self.settings.name_max_len)
        used = {s.name for s in self.analysis.sets if s is not photo_set}
        if name in used:
            name = unique_name(name, used, self.settings.name_max_len)
        photo_set.name = name
        self._search_text_cache.clear()
        photo_set.auto_name = False
        self._save_manual_edits()
        log.info("Сет переименован: %s", name)
        self._updating = True
        item.setText(name)
        tip = "Двойной клик — переименовать папку"
        try:
            tip += "\nПуть при раскладке: " + "/".join(
                render_set_path(
                    self.settings.path_template,
                    photo_set,
                    self.analysis.photos,
                    max_len=48,
                )
            )
        except ValueError:
            pass
        item.setToolTip(tip)
        self._updating = False
        self._apply_table_filters()

    def _checked_sets(self) -> list[PhotoSet]:
        if self.analysis is None:
            return []
        result = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                photo_set = self._row_set(row)
                if photo_set is not None:
                    result.append(photo_set)
        return result

    def _on_table_header_clicked(self, column: int) -> None:
        if column != 0 or self._is_busy() or self.analysis is None:
            return
        items = [self.table.item(row, 0) for row in range(self.table.rowCount())
                 if not self.table.isRowHidden(row)]
        items = [item for item in items if item is not None]
        state = (Qt.CheckState.Checked if any(item.checkState() != Qt.CheckState.Checked for item in items)
                 else Qt.CheckState.Unchecked)
        with QSignalBlocker(self.table):
            for item in items:
                item.setCheckState(state)
                self._remember_check_item(item)
        self._update_move_button()

    def _checked_duplicates(self) -> list[int]:
        if self.analysis is None:
            return []
        duplicates = list(getattr(self.analysis, "duplicates", []) or [])
        if not duplicates:
            return []
        row = len(self.analysis.sets)
        item = self.table.item(row, 0) if row < self.table.rowCount() else None
        if item is not None and item.checkState() == Qt.CheckState.Checked:
            return duplicates
        return []

    def _update_move_button(self) -> None:
        sets = self._checked_sets()
        duplicates = self._checked_duplicates()
        total = sum(s.size for s in sets) + len(duplicates)
        if total:
            self.btn_move.setText(f"Разложить ({total})")
            self.btn_move.setEnabled(not self._is_busy())
        else:
            self.btn_move.setText("Разложить")
            self.btn_move.setEnabled(False)

    def _update_summary(self) -> None:
        self._update_training_button()
        if self.analysis is None:
            self.summary_label.setText(
                "Выберите папку и запустите сканирование"
            )
            return
        a = self.analysis
        total = len(a.photos)
        videos = sum(1 for photo in a.photos if photo.is_video)
        parts = [
            f"Сетов: {len(a.sets)}",
            f"в сетах: {a.in_sets} из {total} файлов",
            f"вне сетов: {a.leftover_count}",
        ]
        duplicates = len(getattr(a, "duplicates", []) or [])
        if duplicates:
            parts.append(f"дубликатов: {duplicates} (папка «Дубликаты»)")
        if videos:
            parts.append(f"видео: {videos}")
        filtered = len(getattr(a, "filtered", []) or [])
        if filtered:
            parts.append(f"отфильтровано: {filtered}")
        if a.errors:
            parts.append(f"ошибок чтения: {len(a.errors)}")
        self.summary_label.setText("  ·  ".join(parts))
        self.summary_label.setToolTip("  ·  ".join(parts))

    def _focus_filter_edit(self) -> None:
        if self.pages.currentWidget() is self.main_page:
            self.filter_edit.setFocus()
            self.filter_edit.selectAll()

    # ---------- превью ----------

    def _open_lightbox(self, photo_index: int | None = None) -> None:
        if self.analysis is None or self._is_busy():
            return
        if self.pages.currentWidget() is not self.main_page:
            return
        if photo_index is None:
            focus = QApplication.focusWidget()
            if isinstance(focus, (QLineEdit, QComboBox)):
                return
        row = self.table.currentRow()
        if self._is_duplicates_row(row):
            members = list(
                getattr(self.analysis, "duplicates", []) or []
            )
            if not members:
                return
            if photo_index is None:
                selected = [
                    int(tile.photo_index)
                    for tile in self._preview_tiles
                    if tile.selected
                ]
                start_index = selected[0] if selected else members[0]
            else:
                start_index = int(photo_index)
            try:
                start_pos = members.index(start_index)
            except ValueError:
                start_pos = 0
            dialog = LightboxDialog(
                self, self.analysis.photos, members, start_pos
            )
            dialog.exec()
            return
        photo_set = self._row_set(row)
        if photo_set is None or not photo_set.members:
            return
        members = [photo_set.medoid] + [
            index
            for index in photo_set.members
            if index != photo_set.medoid
        ]
        if photo_index is None:
            selected = [
                int(tile.photo_index)
                for tile in self._preview_tiles
                if tile.selected
            ]
            start_index = selected[0] if selected else members[0]
        else:
            start_index = int(photo_index)
        try:
            start_pos = members.index(start_index)
        except ValueError:
            start_pos = 0
        dialog = LightboxDialog(
            self, self.analysis.photos, members, start_pos
        )
        dialog.exec()

    def _pixmap_from_data(self, key: tuple, data: bytes) -> QPixmap:
        if not data:
            return QPixmap()
        image = QImage.fromData(data, "PNG")
        if image.isNull():
            return QPixmap()
        pixmap = QPixmap.fromImage(image)
        if len(key) > 3 and key[2]:
            pixmap = decorate_video_pixmap(pixmap, int(key[1]), float(key[3]))
        return pixmap

    def _thumb_for(self, photo, size: int) -> tuple[QPixmap, tuple]:
        """Берёт готовую миниатюру или ставит заглушку и грузит в фоне."""
        key = self._thumb_loader.key(
            photo.path, size, bool(photo.is_video), float(photo.duration or 0.0)
        )
        data = self._thumb_loader.cached(key)
        if data:
            pixmap = self._pixmap_from_data(key, data)
            if not pixmap.isNull():
                return pixmap, key
        self._thumb_loader.request(
            key,
            photo.path,
            size,
            bool(photo.is_video),
            float(photo.duration or 0.0),
            photo.cache_key,
        )
        return placeholder_pixmap(size), key

    def _on_async_thumb_ready(self, key: tuple, data: bytes) -> None:
        if self._closing or not data:
            return
        pixmap = self._pixmap_from_data(key, data)
        if pixmap.isNull():
            return
        for index, tile_key in enumerate(list(self._preview_keys)):
            if tile_key == key and index < len(self._preview_tiles):
                self._preview_tiles[index].setPixmap(pixmap)
        for photo_index in self._leftover_by_key.get(key, ()):
            item = self._leftover_items.get(photo_index)
            if item is not None:
                item.setIcon(QIcon(pixmap))

    def _clear_preview(self) -> None:
        self._cancel_hover_preview()
        self._thumb_loader.clear_pending()
        if hasattr(self, "_leftover_timer"):
            self._leftover_timer.start()
        while self.preview_layout.count():
            item = self.preview_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
        self._preview_pixmaps = []
        self._preview_tiles = []
        self._preview_keys = []
        self._last_tile = None

    def _change_preview_page(self, delta: int) -> None:
        if self._is_busy() or self.pages.currentWidget() is not self.main_page:
            return
        self._preview_page = max(0, self._preview_page + int(delta))
        self._update_preview(reset_page=False)

    def _update_preview(self, reset_page: bool = True) -> None:
        if self._updating:
            return
        self._clear_preview()
        row = self.table.currentRow()
        if self.analysis is None:
            photo_set = None
            duplicates_row = False
        else:
            photo_set = self._row_set(row)
            duplicates_row = self._is_duplicates_row(row)
        if (photo_set is None and not duplicates_row) or self.analysis is None:
            self.preview_group.setTitle("Предпросмотр сета")
            self.preview_group.setToolTip("")
            self.preview_page_label.clear()
            self.btn_preview_prev.hide()
            self.btn_preview_next.hide()
            self._preview_page = 0
            self._preview_total = 0
            self._preview_context = None
            placeholder = QLabel("Выберите сет в таблице")
            placeholder.setObjectName("hint")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            placeholder.setMinimumHeight(120)
            self.preview_layout.addWidget(placeholder)
            return
        if duplicates_row:
            indices = list(getattr(self.analysis, "duplicates", []) or [])
            self.preview_group.setTitle("Дубликаты")
            self.preview_group.setToolTip("Скрыты из сетов и «Вне сетов»")
            set_index = -1
        else:
            indices = photo_set.sample_indices(photo_set.size)
            self.preview_group.setTitle("Предпросмотр сета")
            self.preview_group.setToolTip(photo_set.name)
            set_index = row
        context = (id(self.analysis), id(photo_set) if photo_set else "duplicates")
        if reset_page or context != self._preview_context:
            self._preview_page = 0
        self._preview_context = context
        total = len(indices)
        self._preview_total = total
        last_page = max(0, (total - 1) // PREVIEW_PAGE_SIZE)
        self._preview_page = min(self._preview_page, last_page)
        start = self._preview_page * PREVIEW_PAGE_SIZE
        end = min(total, start + PREVIEW_PAGE_SIZE)
        self.preview_page_label.setText(
            f"{start + 1}–{end} из {total}" if total else "Нет файлов"
        )
        self.btn_preview_prev.setVisible(last_page > 0)
        self.btn_preview_next.setVisible(last_page > 0)
        self.btn_preview_prev.setEnabled(self._preview_page > 0)
        self.btn_preview_next.setEnabled(self._preview_page < last_page)
        for index in indices[start:end]:
            photo = self.analysis.photos[index]
            pixmap, key = self._thumb_for(photo, self._preview_tile)
            tile_size = self._preview_tile + 8
            tile = PhotoTile(self, set_index, index, pixmap, tile_size)
            tile.hover_started.connect(self._on_tile_hover_started)
            tile.hover_ended.connect(self._on_tile_hover_ended)
            tip = _media_title(photo) + _photo_details(photo)
            hover_note = (
                "\nЗадержать курсор 2 с — открыть видео"
                if photo.is_video
                else ""
            )
            if duplicates_row:
                keeper = str(getattr(photo, "duplicate_of", "") or "")
                kind = str(getattr(photo, "duplicate_kind", "") or "")
                kind_label = (
                    "точная копия" if kind == "exact" else "похожий кадр"
                )
                distance = int(getattr(photo, "duplicate_distance", 0) or 0)
                extra = (
                    f"\nДубликат файла: {keeper}"
                    if keeper
                    else "\nДубликат"
                )
                if kind == "similar" and distance:
                    extra += f" ({kind_label}, {distance} бит)"
                elif kind_label:
                    extra += f" ({kind_label})"
                extra += "\nСкрыт из сетов и «Вне сетов»; при раскладке — в _Дубликаты"
                tile.setToolTip(
                    tip
                    + extra
                    + hover_note
                    + "\nДвойной клик или Пробел — открыть крупно (стрелки — листать)"
                    + "\nПравая кнопка — открыть, почему так распознано, удалить в корзину"
                )
            else:
                tile.setToolTip(
                    tip
                    + hover_note
                    + "\nДвойной клик или Пробел — открыть крупно (стрелки — листать)"
                    + "\nПеретащите в другой сет или в «Вне сетов»"
                    + "\nПравая кнопка — меню: открыть, перенести, почему так распознано, удалить в корзину"
                )
            self.preview_layout.addWidget(tile)
            self._preview_tiles.append(tile)
            self._preview_keys.append(key)
        self.preview_scroll.verticalScrollBar().setValue(0)

    # ---------- действия ----------

    def _apply_leftover_sizes(self) -> None:
        self.leftovers_list.setIconSize(
            QSize(self._leftover_tile, self._leftover_tile)
        )
        self.leftovers_list.setGridSize(
            QSize(self._leftover_tile + 12, self._leftover_tile + 12)
        )
        if hasattr(self, "leftover_size_label"):
            self.leftover_size_label.setText(f"{self._leftover_tile} px")

    def _refresh_leftovers(self) -> None:
        self._cancel_hover_preview()
        folder = self.analysis.folder if self.analysis is not None else None
        if folder != self._leftover_folder:
            self.leftovers_list.clear()
            self._leftover_items = {}
            self._leftover_folder = folder
        self._leftover_keys = {}
        self._leftover_by_key = {}
        self._apply_leftover_sizes()
        self.leftovers_group.show()
        if self.analysis is None:
            self.leftovers_group.setTitle("Вне сетов")
            self.btn_add_to_set.setEnabled(False)
            self.btn_new_set.setEnabled(False)
            return
        count = len(self.analysis.leftovers)
        title = f"Вне сетов: {count}"
        if not count:
            title += " · перетащите сюда фото из предпросмотра сета"
        self.leftovers_group.setTitle(title)
        wanted = set(self.analysis.leftovers)
        for index in list(self._leftover_items):
            if index not in wanted:
                item = self._leftover_items.pop(index)
                self.leftovers_list.takeItem(self.leftovers_list.row(item))
        placeholder = QIcon(placeholder_pixmap(self._leftover_tile))
        for row, index in enumerate(self.analysis.leftovers):
            item = self._leftover_items.get(index)
            if item is None:
                item = QListWidgetItem(placeholder, "")
                item.setData(Qt.ItemDataRole.UserRole, index)
                self.leftovers_list.insertItem(row, item)
                self._leftover_items[index] = item
            elif self.leftovers_list.row(item) != row:
                self.leftovers_list.takeItem(self.leftovers_list.row(item))
                self.leftovers_list.insertItem(row, item)
            item.setSizeHint(QSize(self._leftover_tile + 12, self._leftover_tile + 12))
        self.btn_add_to_set.setEnabled(bool(self.analysis.sets))
        self.btn_new_set.setEnabled(count > 0)
        self._update_leftover_actions()
        self._leftover_timer.start()

    def _load_visible_leftovers(self) -> None:
        if self._closing or self.analysis is None or not self._leftover_items:
            return
        grid = self.leftovers_list.gridSize()
        columns = max(1, self.leftovers_list.viewport().width() // max(1, grid.width()))
        top = self.leftovers_list.verticalScrollBar().value() // max(1, grid.height())
        rows = self.leftovers_list.viewport().height() // max(1, grid.height()) + 5
        start = max(0, (top - 2) * columns)
        stop = min(self.leftovers_list.count(), (top + rows) * columns)
        for row in range(start, stop):
            item = self.leftovers_list.item(row)
            if item is None:
                continue
            index = int(item.data(Qt.ItemDataRole.UserRole))
            photo = self.analysis.photos[index]
            pixmap, key = self._thumb_for(photo, self._leftover_tile)
            item.setIcon(QIcon(pixmap))
            item.setToolTip(_media_title(photo) + _photo_details(photo)
                            + "\nДвойной клик — в выбранный сет · Правая кнопка — меню")
            self._leftover_keys[row] = key
            self._leftover_by_key.setdefault(key, set()).add(index)

    def _selected_set_index(self) -> int | None:
        if self.analysis is None:
            return None
        row = self.table.currentRow()
        item = self.table.item(row, 1)
        if (0 <= row < len(self.analysis.sets) and not self.table.isRowHidden(row)
                and item is not None and item.isSelected()):
            return row
        return None

    def _update_leftover_actions(self) -> None:
        selected = bool(self.leftovers_list.selectedItems()) and not self._is_busy()
        self.btn_add_to_set.setEnabled(selected and self._selected_set_index() is not None)
        self.btn_new_set.setEnabled(selected)
        self.btn_open_leftover.setEnabled(
            selected
        )

    def _open_selected_leftover(self) -> None:
        items = self.leftovers_list.selectedItems()
        if not items or self.analysis is None:
            return
        try:
            index = int(items[0].data(Qt.ItemDataRole.UserRole))
        except (TypeError, ValueError):
            return
        self._open_media(index)

    def _open_media(self, index: int) -> None:
        if self.analysis is None or not (0 <= index < len(self.analysis.photos)):
            return
        path = self.analysis.photos[index].path
        try:
            os.startfile(str(path))
        except OSError as exc:
            self._error("Не удалось открыть файл", str(exc))

    # ---------- просмотр видео при наведении ----------

    def _start_hover_preview(self, photo_index: int, source: str) -> None:
        if self.analysis is None:
            return
        if not (0 <= photo_index < len(self.analysis.photos)):
            return
        if not self.analysis.photos[photo_index].is_video:
            return
        if (
            self._hover_media_index == photo_index
            and self._hover_source == source
            and self._hover_timer.isActive()
        ):
            return
        self._hover_timer.stop()
        self._hover_media_index = int(photo_index)
        self._hover_source = source
        self._hover_timer.start()

    def _cancel_hover_preview(
        self, photo_index: int | None = None, source: str | None = None
    ) -> None:
        if not hasattr(self, "_hover_timer"):
            return
        if photo_index is not None and self._hover_media_index != photo_index:
            return
        if source is not None and self._hover_source != source:
            return
        self._hover_timer.stop()
        self._hover_media_index = None
        self._hover_source = None

    def _on_tile_hover_started(self, tile) -> None:
        self._start_hover_preview(int(tile.photo_index), "set")

    def _on_tile_hover_ended(self, tile) -> None:
        self._cancel_hover_preview(int(tile.photo_index), "set")

    def _on_leftover_hovered(self, item) -> None:
        try:
            index = int(item.data(Qt.ItemDataRole.UserRole))
        except (TypeError, ValueError):
            return
        self._start_hover_preview(index, "leftover")

    def _on_leftover_hover_left(self) -> None:
        self._cancel_hover_preview(source="leftover")

    def _hover_preview_timeout(self) -> None:
        index = self._hover_media_index
        source = self._hover_source
        self._hover_media_index = None
        self._hover_source = None
        if index is None or source is None:
            return
        if self.analysis is None or self._is_busy():
            return
        if QApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return
        if not (0 <= index < len(self.analysis.photos)):
            return
        photo = self.analysis.photos[index]
        if not photo.is_video:
            return
        # Курсор всё ещё должен находиться над областью предпросмотра или
        # списка «Вне сетов» (защита от ложного срабатывания после скрытия).
        widget = QApplication.widgetAt(QCursor.pos())
        inside = False
        while widget is not None:
            if (
                widget is self.preview_inner
                or widget is self.leftovers_list.viewport()
            ):
                inside = True
                break
            widget = widget.parentWidget()
        if not inside:
            return
        self._open_media(index)
        self._set_status(f"Просмотр видео: {photo.path.name}")

    def _tile_clicked(self, tile: PhotoTile, modifiers) -> None:
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        if ctrl:
            tile.apply_selected(not tile.selected)
        elif (
            shift
            and self._last_tile is not None
            and self._last_tile in self._preview_tiles
        ):
            first = self._preview_tiles.index(self._last_tile)
            last = self._preview_tiles.index(tile)
            low, high = sorted((first, last))
            for index, item in enumerate(self._preview_tiles):
                item.apply_selected(low <= index <= high)
        elif not tile.selected:
            for item in self._preview_tiles:
                item.apply_selected(item is tile)
        self._last_tile = tile

    def _start_photo_drag(self, tile: PhotoTile) -> None:
        if int(tile.set_index) < 0:
            return
        chosen = [item for item in self._preview_tiles if item.selected]
        if tile not in chosen:
            chosen = [tile]
        payload = {
            "source": int(tile.set_index),
            "photos": [int(item.photo_index) for item in chosen],
        }
        mime = QMimeData()
        mime.setData(
            PHOTO_MIME, json.dumps(payload).encode("utf-8")
        )
        drag = QDrag(tile)
        drag.setMimeData(mime)
        pixmap = tile.pixmap()
        if pixmap is not None and not pixmap.isNull():
            drag.setPixmap(pixmap)
        drag.exec(Qt.DropAction.MoveAction)

    def _select_only_tile(self, tile: PhotoTile) -> None:
        for item in self._preview_tiles:
            item.apply_selected(item is tile)
        self._last_tile = tile

    def _tile_context_menu(self, tile: PhotoTile, global_pos) -> None:
        if self.analysis is None:
            return
        chosen = [
            int(item.photo_index)
            for item in self._preview_tiles
            if item.selected
        ]
        if int(tile.photo_index) not in chosen:
            chosen = [int(tile.photo_index)]
        is_duplicate = int(tile.set_index) < 0
        self._photo_context_menu(
            chosen,
            global_pos,
            source_row=None if is_duplicate else int(tile.set_index),
            source="duplicate" if is_duplicate else "set",
        )

    def _leftover_context_menu(self, pos) -> None:
        if self.analysis is None:
            return
        item = self.leftovers_list.itemAt(pos)
        if item is None:
            return
        if not item.isSelected():
            self.leftovers_list.clearSelection()
            self.leftovers_list.setCurrentItem(item)
            item.setSelected(True)
        chosen: list[int] = []
        for selected in self.leftovers_list.selectedItems():
            try:
                chosen.append(
                    int(selected.data(Qt.ItemDataRole.UserRole))
                )
            except (TypeError, ValueError):
                continue
        self._photo_context_menu(
            sorted(set(chosen)),
            self.leftovers_list.viewport().mapToGlobal(pos),
            source_row=None,
            source="leftover",
        )

    def _table_context_menu(self, pos) -> None:
        if self.analysis is None or self._is_busy():
            return
        row = self.table.rowAt(int(pos.y()))
        if self._is_duplicates_row(row):
            self.table.selectRow(row)
            duplicates = list(
                getattr(self.analysis, "duplicates", []) or []
            )
            menu = QMenu(self)
            preview_action = menu.addAction("Открыть крупный просмотр")
            preview_action.setEnabled(bool(duplicates))
            copy_action = menu.addAction("Копировать имя папки (_Дубликаты)")
            chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
            if chosen is preview_action and duplicates:
                self._open_lightbox(int(duplicates[0]))
            elif chosen is copy_action:
                QApplication.clipboard().setText("_Дубликаты")
                self._set_status("Имя папки скопировано")
            return
        photo_set = self._row_set(row)
        if photo_set is None:
            return
        self.table.selectRow(row)
        menu = QMenu(self)
        rename_action = menu.addAction("Переименовать сет")
        preview_action = menu.addAction("Открыть крупный просмотр")
        explain_action = menu.addAction("Почему так распознано?")
        copy_action = menu.addAction("Копировать имя папки")
        chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen is rename_action:
            item = self.table.item(row, 1)
            if item is not None:
                self.table.editItem(item)
        elif chosen is preview_action:
            self._open_lightbox(int(photo_set.medoid))
        elif chosen is explain_action:
            self._show_recognition_details([int(photo_set.medoid)])
        elif chosen is copy_action:
            QApplication.clipboard().setText(photo_set.name)
            self._set_status("Имя папки скопировано")

    def _photo_context_menu(
        self,
        indices: list[int],
        global_pos,
        *,
        source_row: int | None = None,
        source: str = "set",
    ) -> None:
        if self.analysis is None:
            return
        valid = sorted(
            {
                int(index)
                for index in indices
                if 0 <= int(index) < len(self.analysis.photos)
            }
        )
        if not valid:
            return
        photos = self.analysis.photos
        menu = QMenu(self)
        open_action = menu.addAction("Открыть во внешнем")
        folder_action = menu.addAction("Открыть папку файла")
        copy_action = menu.addAction("Копировать путь")
        menu.addSeparator()
        target_map = {}
        sets = self.analysis.sets
        if source != "duplicate":
            move_menu = menu.addMenu("Переместить в сет")
            for target_idx, target_set in enumerate(sets):
                if source_row is not None and target_idx == int(source_row):
                    continue
                action = move_menu.addAction(target_set.name)
                target_map[action] = target_idx
            if not target_map:
                move_menu.setEnabled(False)
        remove_action = None
        if source_row is not None:
            remove_action = menu.addAction("Убрать из сета (в «Вне сетов»)")
        menu.addSeparator()
        explain_action = menu.addAction("Почему так распознано?")
        menu.addSeparator()
        try:
            trash_icon = self.style().standardIcon(
                QStyle.StandardPixmap.SP_TrashIcon
            )
        except Exception:
            trash_icon = None
        label = (
            f"Удалить в корзину ({len(valid)})"
            if len(valid) > 1
            else "Удалить в корзину"
        )
        delete_action = (
            menu.addAction(trash_icon, label)
            if trash_icon
            else menu.addAction(label)
        )
        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen in target_map:
            target_idx = int(target_map[chosen])
            if source_row is not None:
                self._on_photos_dropped(int(source_row), target_idx, valid)
            elif 0 <= target_idx < len(sets):
                self._assign_to_set(valid, sets[target_idx])
                self._set_status(
                    f"Перемещено в «{sets[target_idx].name}»: {len(valid)} фото"
                )
        elif chosen is remove_action and source_row is not None:
            self._on_photos_dropped_to_leftovers(int(source_row), valid)
        elif chosen is open_action:
            self._open_media(valid[0])
        elif chosen is folder_action:
            try:
                os.startfile(str(photos[valid[0]].path.parent))
            except OSError as exc:
                self._error("Не удалось открыть папку", str(exc))
        elif chosen is copy_action:
            QApplication.clipboard().setText(
                "\n".join(str(photos[index].path) for index in valid)
            )
            self._set_status("Путь скопирован")
        elif chosen is explain_action:
            self._show_recognition_details(valid)
        elif chosen is delete_action:
            self._delete_indices_to_recycle(valid)

    @staticmethod
    def _top_probs_text(
        probs, ids, labels, limit: int = 3
    ) -> str:
        if probs is None:
            return "—"
        try:
            import numpy as _np

            arr = _np.asarray(probs, dtype=_np.float32).reshape(-1)
        except Exception:
            return "—"
        if arr.size == 0:
            return "—"
        order = _np.argsort(arr)[::-1][:limit]
        parts = []
        for pos in order:
            idx = int(pos)
            if idx < 0 or idx >= len(ids):
                continue
            code = str(ids[idx])
            label = labels.get(code, code) if isinstance(labels, dict) else code
            parts.append(f"{label} {float(arr[idx]):.2f}")
        return " · ".join(parts) if parts else "—"

    def _recognition_html(self, index: int) -> str:
        if self.analysis is None:
            return ""
        photo = self.analysis.photos[index]
        from core.action import get_action_catalog

        catalog = get_action_catalog()
        style_ids = ("live", "anime", "cartoon", "cgi")
        from core.style import STYLE_LABELS

        rows = [
            f"<h3>{html.escape(photo.rel)}</h3>",
            f"<div style='color:#9aa3b4'>Путь: {html.escape(str(photo.path))}</div>",
            "<ul>",
        ]
        style_text = (
            f"{html.escape(photo.style_label)} · уверенность "
            f"{int(round(float(photo.style_confidence or 0.0) * 100))}%"
        )
        rows.append(f"<li><b>Стиль:</b> {style_text}")
        final_style = self._top_probs_text(
            photo.style_probs, style_ids, STYLE_LABELS
        )
        base_style = self._top_probs_text(
            photo.style_base_probs, style_ids, STYLE_LABELS
        )
        rows.append(
            f"<br><span style='color:#9aa3b4'>Итог: {html.escape(final_style)}"
            + (
                f" | база: {html.escape(base_style)}"
                if photo.style_base_probs is not None
                else ""
            )
            + "</span></li>"
        )
        action_text = (
            f"{html.escape(photo.action_label)} · уверенность "
            f"{int(round(float(photo.action_confidence or 0.0) * 100))}%"
        )
        rows.append(f"<li><b>Действие:</b> {action_text} (ветка {html.escape(str(photo.action_branch))})")
        action_ids = list(catalog.ids) + ["unknown"]
        action_labels = dict(catalog.labels)
        action_labels["unknown"] = "—"
        final_action = self._top_probs_text(
            photo.action_probs, action_ids, action_labels
        )
        if photo.action_probs is not None:
            rows.append(
                f"<br><span style='color:#9aa3b4'>Итог: {html.escape(final_action)}</span>"
            )
        if getattr(photo, "extra_actions", None):
            extras = ", ".join(
                html.escape(catalog.label(str(item)))
                for item in photo.extra_actions
            )
            rows.append(f"<br><span style='color:#9aa3b4'>Также: {extras}</span>")
        rows.append("</li>")
        rows.append(
            f"<li><b>Уточнение:</b> {html.escape(getattr(photo, 'action_detail_label', '—') or '—')} "
            f"· <b>Вид:</b> {html.escape(getattr(photo, 'view_label', '—') or '—')}</li>"
        )
        rows.append(
            f"<li><b>Цвет одежды:</b> {html.escape(getattr(photo, 'clothing_color_label', '—') or '—')} "
            f"(верх: {html.escape(getattr(photo, 'clothing_upper', '') or '—')}, "
            f"низ: {html.escape(getattr(photo, 'clothing_lower', '') or '—')}, "
            f"уверенность {int(round(float(getattr(photo, 'clothing_confidence', 0.0) or 0.0) * 100))}%)</li>"
        )
        rows.append(
            f"<li><b>Текст на фото:</b> "
            f"{'есть' if getattr(photo, 'has_text', False) else 'нет'}"
            f" · строк: {int(getattr(photo, 'text_lines', 0) or 0)}"
            f" · оценка: {float(getattr(photo, 'text_score', 0.0) or 0.0):.2f}</li>"
        )
        threshold = float(getattr(photo, "nsfw_threshold", 0.5) or 0.5)
        nsfw_parts = [f"итог {float(photo.nsfw_score):.3f} при пороге {threshold:.2f}"]
        nsfw_parts.append(f"Falconsai {float(getattr(photo, 'nsfw_model_score', 0.0) or 0.0):.3f}")
        zero = getattr(photo, "nsfw_zeroshot_score", None)
        if zero is not None:
            nsfw_parts.append(f"zero-shot {float(zero):.3f}")
        vlm_score = getattr(photo, "nsfw_vlm_score", None)
        if vlm_score is not None:
            nsfw_parts.append(
                f"VLM {float(vlm_score):.3f} (уверенность "
                f"{int(round(float(getattr(photo, 'nsfw_vlm_confidence', 0.0) or 0.0) * 100))}%)"
            )
        alpha = float(getattr(photo, "adapter_alpha", 0.0) or 0.0)
        rows.append(
            f"<li><b>NSFW:</b> {'да' if photo.nsfw else 'нет'} · "
            + " · ".join(html.escape(part) for part in nsfw_parts)
            + f" · вес обучения {alpha:.2f}</li>"
        )
        reason = str(getattr(photo, "nsfw_vlm_reason", "") or "")
        if reason:
            rows.append(
                f"<li><b>Пояснение VLM:</b> {html.escape(reason)}</li>"
            )
        if alpha > 0.0:
            rows.append(
                "<li><b>Обучение:</b> применено — примеры из обучения повлияли на решение</li>"
            )
        else:
            rows.append(
                "<li><b>Обучение:</b> не применено — похожесть на примеры ниже порога</li>"
            )
        rows.append("</ul>")
        return "".join(rows)

    def _show_recognition_details(self, indices: list[int]) -> None:
        if self.analysis is None:
            return
        valid = [
            int(index)
            for index in indices
            if 0 <= int(index) < len(self.analysis.photos)
        ][:5]
        if not valid:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Почему так распознано?")
        dialog.resize(760, 620)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        browser = QTextBrowser()
        browser.setStyleSheet(
            "QTextBrowser{background:#1b1e25;color:#e8ebf2;"
            "border:1px solid #2b303a;border-radius:8px;padding:8px;}"
        )
        browser.setHtml(
            "<hr>".join(self._recognition_html(index) for index in valid)
        )
        layout.addWidget(browser, 1)
        close_btn = QPushButton("Закрыть")
        close_btn.clicked.connect(dialog.accept)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close_btn)
        layout.addLayout(row)
        dialog.exec()

    def _delete_indices_to_recycle(self, indices: list[int]) -> None:
        if self.analysis is None or self._is_busy():
            return
        photos = self.analysis.photos
        valid = sorted(
            {
                int(index)
                for index in indices
                if 0 <= int(index) < len(photos)
            }
        )
        paths: list[Path] = []
        by_path: dict[str, int] = {}
        for index in valid:
            path = Path(photos[index].path)
            if not path.exists():
                continue
            paths.append(path)
            by_path[str(path).lower()] = index
        if not paths:
            self._set_status("Выбранные файлы не найдены на диске")
            return
        answer = QMessageBox.question(
            self,
            "Удалить в корзину",
            f"Переместить выбранные файлы ({len(paths)}) в корзину Windows?\n\n"
            "Файлы можно восстановить из корзины.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        recycled, errors = recycle_files(paths)
        removed = {
            by_path[str(path).lower()]
            for path in recycled
            if str(path).lower() in by_path
        }
        if removed:
            self._remove_deleted_from_analysis(removed)
            log.info("Удалено в корзину: %d файлов", len(removed))
        text = f"Удалено в корзину: {len(removed)}"
        if errors:
            text += f" · ошибок: {len(errors)}"
            QMessageBox.warning(
                self,
                "Корзина",
                "\n".join(errors[:8])
                + ("\n…" if len(errors) > 8 else ""),
            )
        elif not removed:
            QMessageBox.warning(
                self, "Корзина", "Не удалось переместить файлы в корзину."
            )
        self._set_status(text)

    def _remove_deleted_from_analysis(self, removed: set[int]) -> None:
        if self.analysis is None or not removed:
            return
        self._stop_refinement()
        current_row = self.table.currentRow()
        sets = self.analysis.sets
        new_sets = []
        for photo_set in sets:
            photo_set.members = [
                index for index in photo_set.members if index not in removed
            ]
            if not photo_set.members:
                continue
            if photo_set.medoid not in photo_set.members:
                photo_set.medoid = photo_set.members[0]
            self._refresh_set_theme(photo_set)
            new_sets.append(photo_set)
        sets[:] = new_sets
        self.analysis.leftovers = [
            index
            for index in self.analysis.leftovers
            if index not in removed
        ]
        self.analysis.filtered = [
            index
            for index in getattr(self.analysis, "filtered", [])
            if index not in removed
        ]
        removed_paths = {
            str(self.analysis.photos[index].path)
            for index in removed
            if 0 <= index < len(self.analysis.photos)
        }
        self.analysis.duplicates = [
            index
            for index in getattr(self.analysis, "duplicates", [])
            if index not in removed
        ]
        cleaned_groups = []
        for group in getattr(self.analysis, "duplicate_groups", []) or []:
            group.items = [
                item
                for item in group.items
                if str(item.path) not in removed_paths
            ]
            if len(group.items) >= 2:
                cleaned_groups.append(group)
        self.analysis.duplicate_groups = cleaned_groups
        if (
            current_row >= len(sets)
            and getattr(self.analysis, "duplicates", None)
        ):
            select_row = len(sets)
        elif sets:
            select_row = max(0, min(max(0, current_row), len(sets) - 1))
        else:
            select_row = None
        self._save_manual_edits()
        self._fill_table(select_row=select_row)
        self._update_summary()

    def _on_photos_dropped_to_leftovers(
        self, source_row: int, indices: list[int]
    ) -> None:
        if self.analysis is None or self._is_busy():
            return
        sets = self.analysis.sets
        if not (0 <= int(source_row) < len(sets)):
            return
        source = sets[int(source_row)]
        moved = [index for index in indices if index in source.members]
        if not moved:
            return
        for index in moved:
            source.members.remove(index)
        if not source.members:
            sets.remove(source)
            select_row = (
                min(int(source_row), len(sets) - 1) if sets else None
            )
        else:
            if source.medoid not in source.members:
                source.medoid = source.members[0]
            self._refresh_set_theme(source)
            select_row = int(source_row)
        leftovers = set(self.analysis.leftovers)
        leftovers.update(moved)
        self.analysis.leftovers = sorted(leftovers)
        self._save_manual_edits()
        self._fill_table(select_row=select_row)
        self._update_summary()
        self._set_status(
            f"Перемещено в «Вне сетов»: {len(moved)} фото"
        )
        log.info(
            "Перемещено в «Вне сетов»: %d фото (из «%s»)",
            len(moved),
            source.name,
        )

    def _on_photos_dropped(
        self, source_row: int, target_row: int, indices: list[int]
    ) -> None:
        if self.analysis is None:
            return
        sets = self.analysis.sets
        if not (0 <= source_row < len(sets) and 0 <= target_row < len(sets)):
            return
        if source_row == target_row:
            return
        source = sets[source_row]
        target = sets[target_row]
        moved = [index for index in indices if index in source.members]
        if not moved:
            return
        for index in moved:
            source.members.remove(index)
        target.members.extend(moved)
        target.members.sort()
        if not source.members:
            sets.remove(source)
        elif source.medoid not in source.members:
            source.medoid = source.members[0]
        if target.medoid not in target.members:
            target.medoid = target.members[0]
        self._refresh_set_theme(source)
        self._refresh_set_theme(target)
        self._save_manual_edits()
        self._fill_table()
        try:
            self.table.selectRow(sets.index(target))
        except ValueError:
            pass
        self._update_summary()
        self._set_status(
            f"Перенесено в «{target.name}»: {len(moved)} фото"
        )
        log.info(
            "Перетащено в сет «%s»: %d фото (из «%s»)",
            target.name,
            len(moved),
            source.name,
        )

    def _selected_rows(self) -> list[int]:
        model = self.table.selectionModel()
        if model is None:
            return []
        return sorted({index.row() for index in model.selectedRows()})

    def _update_merge_button(self) -> None:
        self.btn_merge.setEnabled(
            self.analysis is not None
            and len(self._selected_rows()) >= 2
            and not self._is_busy()
        )

    def _merge_selected_sets(self) -> None:
        if self.analysis is None:
            return
        rows = self._selected_rows()
        if len(rows) < 2:
            self._set_status(
                "Выделите два и более сета (Ctrl/Shift)"
            )
            return
        sets = self.analysis.sets
        target = sets[rows[0]]
        merged = []
        for row in rows[1:]:
            photo_set = sets[row]
            if photo_set is target:
                continue
            target.members.extend(photo_set.members)
            merged.append(photo_set)
        target.members.sort()
        if target.medoid not in target.members:
            target.medoid = target.members[0]
        self._refresh_set_theme(target)
        for photo_set in merged:
            sets.remove(photo_set)
        self._save_manual_edits()
        self._fill_table()
        try:
            self.table.selectRow(sets.index(target))
        except ValueError:
            pass
        self._update_summary()
        self._set_status(
            f"Объединено в «{target.name}»: {target.size} фото"
        )
        log.info(
            "Слито сетов: %d, итог «%s» — %d фото",
            len(merged) + 1,
            target.name,
            target.size,
        )

    def _zoom_table(self, delta: int) -> None:
        step = 4 if delta > 0 else -4
        self._table_icon = max(24, min(64, self._table_icon + step))
        self.table.verticalHeader().setDefaultSectionSize(self._table_icon)
        self._set_status(
            f"Высота строк таблицы: {self._table_icon} px"
        )

    def _zoom_set_preview(self, delta: int) -> None:
        step = 8 if delta > 0 else -8
        self._preview_tile = max(48, min(160, self._preview_tile + step))
        self.settings.preview_tile_size = int(self._preview_tile)
        if hasattr(self, "preview_size_label"):
            self.preview_size_label.setText(f"{self._preview_tile} px")
        self._update_preview(reset_page=False)
        self._set_status(
            f"Предпросмотр сета: {self._preview_tile} px"
        )

    def _zoom_leftovers(self, delta: int) -> None:
        step = 8 if delta > 0 else -8
        self._leftover_tile = max(44, min(140, self._leftover_tile + step))
        self.settings.leftover_tile_size = int(self._leftover_tile)
        self._refresh_leftovers()
        self._fit_panels(force=True)
        self._set_status(
            f"Предпросмотр вне сета: {self._leftover_tile} px"
        )

    def _fit_panels(self, force: bool = False) -> None:
        if not hasattr(self, "splitter"):
            return
        if self._user_split and not force:
            return
        sizes = self.splitter.sizes()
        if len(sizes) < 2:
            return
        total = max(sum(sizes), 1)
        leftover_height = (
            self._leftover_tile + 70
            if not self.leftovers_group.isHidden()
            else 0
        )
        sizes[1] = leftover_height
        sizes[0] = max(160, total - leftover_height)
        self.splitter.setSizes(sizes)

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        self._user_split = True
        self._panel_save_timer.start()

    def _restore_panel_layout(self) -> None:
        for field, splitter in (("sets_splitter_state", self.top_splitter),
                                ("leftovers_splitter_state", self.splitter)):
            encoded = getattr(self.settings, field, "")
            if not encoded:
                continue
            try:
                restored = splitter.restoreState(QByteArray.fromBase64(encoded.encode("ascii")))
                if restored and splitter is self.splitter:
                    self._user_split = True
            except (ValueError, UnicodeError):
                log.warning("Не удалось восстановить расположение панели %s", field)

    def _collect_panel_layout(self) -> None:
        self.settings.sets_splitter_state = bytes(self.top_splitter.saveState().toBase64()).decode("ascii")
        self.settings.leftovers_splitter_state = bytes(self.splitter.saveState().toBase64()).decode("ascii")

    def _save_panel_layout(self) -> None:
        self._collect_panel_layout()
        try:
            save_settings(self.settings)
        except OSError:
            log.exception("Не удалось сохранить расположение панелей")
            self._set_status("Не удалось сохранить настройки окна")

    def _reset_panel_layout(self) -> None:
        self._user_split = False
        self.top_splitter.setSizes([720, 360])
        self._fit_panels(force=True)
        self._save_panel_layout()
        self._set_status("Расположение панелей сброшено")

    def _refresh_set_theme(self, photo_set: PhotoSet) -> None:
        if self.analysis is None:
            return
        photos = self.analysis.photos
        labels = {
            photos[index].theme_label
            for index in photo_set.members
            if photos[index].theme_label not in ("", "—")
        }
        if len(labels) == 1:
            photo_set.theme_label = next(iter(labels))
        elif labels:
            photo_set.theme_label = "смешано"
        else:
            photo_set.theme_label = "—"

        style_labels = {
            photos[index].style_label
            for index in photo_set.members
            if photos[index].style_label not in ("", "—")
        }
        if len(style_labels) == 1:
            photo_set.style_label = next(iter(style_labels))
        elif style_labels:
            photo_set.style_label = "смешано"
        else:
            photo_set.style_label = "—"

        action_labels = {
            photos[index].action_label
            for index in photo_set.members
            if photos[index].action_label not in ("", "—")
        }
        if len(action_labels) == 1:
            photo_set.action_label = next(iter(action_labels))
        elif action_labels:
            photo_set.action_label = "смешано"
        else:
            photo_set.action_label = "—"

        photo_set.nsfw = any(
            bool(getattr(photos[index], "nsfw", False))
            for index in photo_set.members
        )
        photo_set.nsfw_score = max(
            (
                float(getattr(photos[index], "nsfw_score", 0.0))
                for index in photo_set.members
            ),
            default=0.0,
        )
        if 0 <= photo_set.medoid < len(photos):
            medoid_photo = photos[photo_set.medoid]
            detail = getattr(medoid_photo, "action_detail", "") or ""
            photo_set.detail = "" if detail == "unknown" else detail
            photo_set.detail_label = (
                getattr(medoid_photo, "action_detail_label", "") or "—"
            )
            view = getattr(medoid_photo, "view", "") or ""
            photo_set.view = "" if view == "unknown" else view
            photo_set.view_label = (
                getattr(medoid_photo, "view_label", "") or "—"
            )
        set_color_fields_from_photos(photo_set, photos)
        photo_set.has_text = any(
            bool(getattr(photos[index], "has_text", False))
            for index in photo_set.members
        )

    def _selected_leftover_indices(self) -> list[int]:
        return [
            int(item.data(Qt.ItemDataRole.UserRole))
            for item in self.leftovers_list.selectedItems()
        ]

    def _assign_to_set(
        self,
        indices: list[int],
        photo_set: PhotoSet,
        preferred_leftover_row: int | None = None,
    ) -> None:
        if self.analysis is None or not indices:
            return
        if preferred_leftover_row is None:
            selected_rows = sorted({
                self.leftovers_list.row(item)
                for item in self.leftovers_list.selectedItems()
                if self.leftovers_list.row(item) >= 0
            })
            if selected_rows:
                preferred_leftover_row = selected_rows[0]
        scroll_value = self.leftovers_list.verticalScrollBar().value()
        for index in indices:
            if index not in photo_set.members:
                photo_set.members.append(index)
        photo_set.members.sort()
        if photo_set.medoid not in photo_set.members:
            photo_set.medoid = photo_set.members[0]
        selected = set(indices)
        self.analysis.leftovers = [
            index
            for index in self.analysis.leftovers
            if index not in selected
        ]
        try:
            row = next(
                idx
                for idx, item in enumerate(self.analysis.sets)
                if item is photo_set
            )
        except StopIteration:
            row = 0
        self._save_manual_edits()
        self._fill_table(select_row=row)
        if preferred_leftover_row is not None:
            count = self.leftovers_list.count()
            if count > 0:
                new_row = max(
                    0, min(int(preferred_leftover_row), count - 1)
                )
                item = self.leftovers_list.item(new_row)
                if item is not None:
                    self.leftovers_list.setCurrentItem(item)
                    item.setSelected(True)
                    bar = self.leftovers_list.verticalScrollBar()
                    try:
                        bar.setValue(
                            min(max(0, int(scroll_value)), bar.maximum())
                        )
                    except Exception:
                        pass
                    self.leftovers_list.scrollToItem(
                        item, QAbstractItemView.ScrollHint.EnsureVisible
                    )
                self._update_leftover_actions()
        self._update_summary()
        log.info(
            "В сет «%s» добавлено вручную: %d фото",
            photo_set.name,
            len(indices),
        )

    def _assign_leftovers(self) -> None:
        indices = self._selected_leftover_indices()
        if not indices:
            self._set_status("Выберите фото вне сета")
            return
        target_row = self._selected_set_index()
        if target_row is None or self.analysis is None:
            self._set_status("Выберите сет для добавления")
            return
        photo_set = self.analysis.sets[target_row]
        self._assign_to_set(indices, photo_set)
        self._set_status(
            f"Добавлено в «{photo_set.name}»: {len(indices)} фото"
        )

    def _assign_one_leftover(self, item: QListWidgetItem) -> None:
        if self.analysis is None:
            return
        target_row = self._selected_set_index()
        if target_row is None:
            self._set_status("Выберите сет для добавления")
            return
        photo_index = int(item.data(Qt.ItemDataRole.UserRole))
        row = self.leftovers_list.row(item)
        chosen_row = row if row >= 0 else None
        photo_set = self.analysis.sets[target_row]
        self._assign_to_set(
            [photo_index],
            photo_set,
            preferred_leftover_row=chosen_row,
        )
        self._set_status(
            f"Фото добавлено в «{photo_set.name}»"
        )

    def _create_set_from_leftovers(self) -> None:
        indices = self._selected_leftover_indices()
        if not indices or self.analysis is None:
            self._set_status("Выберите фото вне сета")
            return
        first = self.analysis.photos[indices[0]]
        defaults = {
            "selfie_group": "selfie",
            "selfie": "selfie",
            "group": "group",
            "trio": "trio",
            "duo": "duo",
            "solo": "solo",
        }
        default = ""
        if first.action and first.action != "unknown":
            default = first.action
        if not default:
            default = STYLE_NAME_HINTS.get(first.style)
        if not default:
            default = defaults.get(first.theme)
        if not default and first.pose in (
            "back", "side", "lying", "upside_down"
        ):
            default = {
                "back": "back_view",
                "side": "side_view",
                "lying": "lying",
                "upside_down": "upside_down",
            }[first.pose]
        if not default:
            default = "set"
        members = sorted(indices)
        nsfw = any(
            bool(getattr(self.analysis.photos[index], "nsfw", False))
            for index in members
        )
        nsfw_score = max(
            (
                float(getattr(self.analysis.photos[index], "nsfw_score", 0.0))
                for index in members
            ),
            default=0.0,
        )
        if nsfw:
            default = f"nsfw_{default}"

        name, ok = QInputDialog.getText(
            self,
            "Новый сет",
            "Название папки:",
            text=default,
        )
        if not ok or not name.strip():
            return

        used = {s.name for s in self.analysis.sets}
        name = unique_name(
            slugify(name, self.settings.name_max_len),
            used,
            self.settings.name_max_len,
        )
        photo_set = PhotoSet(
            members=members,
            medoid=members[0],
            name=name,
            auto_name=False,
            theme=first.theme,
            theme_label=first.theme_label,
            style=first.style,
            style_label=first.style_label,
            action=first.action,
            action_label=first.action_label,
            nsfw=nsfw,
            nsfw_score=nsfw_score,
        )
        self.analysis.sets.append(photo_set)
        selected = set(indices)
        self.analysis.leftovers = [
            index
            for index in self.analysis.leftovers
            if index not in selected
        ]
        self._save_manual_edits()
        self._fill_table()
        self.table.selectRow(len(self.analysis.sets) - 1)
        self._update_summary()
        log.info(
            "Создан сет «%s» вручную: %d фото", name, len(indices)
        )
        self._set_status(f"Создан сет «{name}»")

    def _open_folder(self) -> None:
        if self.folder and self.folder.is_dir():
            os.startfile(str(self.folder))  # noqa: S606

    def _open_logs(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        os.startfile(str(CONFIG_DIR))  # noqa: S606

    def _move_selected(self) -> None:
        if self.analysis is None or self._is_busy():
            return
        chosen = self._checked_sets()
        duplicates = self._checked_duplicates()
        if not chosen and not duplicates:
            self._set_status("Нет выбранных сетов")
            return
        total = sum(s.size for s in chosen) + len(duplicates)
        template = self.settings.path_template or "{name}"
        plan = plan_set_moves(self.analysis, chosen, template, duplicates)
        file_preview = "\n".join(
            f"{Path(e['source']).name} → {Path(e['destination']).relative_to(self.analysis.folder.resolve())}"
            for e in plan[:8])
        if len(plan) > 8:
            file_preview += f"\n… ещё {len(plan) - 8} файлов"
        previews: list[str] = []
        for photo_set in chosen[:5]:
            try:
                previews.append(
                    "/".join(
                        render_set_path(
                            template,
                            photo_set,
                            self.analysis.photos,
                            max_len=48,
                        )
                    )
                )
            except ValueError:
                previews.append(photo_set.name)
        if len(chosen) > 5:
            names = ", ".join(previews) + "…"
        else:
            names = ", ".join(previews)
        if duplicates:
            dup_note = (
                f"\nДубликаты ({len(duplicates)}) → папка _Дубликаты"
            )
            names = f"{names}, _Дубликаты" if names else "_Дубликаты"
        else:
            dup_note = ""
        template_note = (
            f"\nШаблон пути: {template}" if template != "{name}" else ""
        )
        folders_count = len(chosen) + (1 if duplicates else 0)
        answer = QMessageBox.question(
            self,
            "Перемещение фото",
            f"Разложить файлов: {total} в папок: {folders_count}?\n\n"
            f"{names}{template_note}{dup_note}\n\n{file_preview}\n\n"
            "Файлы будут перемещены внутри выбранной папки. "
            "Вернуть файлы можно кнопкой «Отменить раскладку».",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._start_worker(
            MoveWorker(
                self.analysis,
                chosen,
                path_template=template,
                duplicates=duplicates,
                plan=plan,
            ),
            "Перемещение фото…",
        )

    def _on_move_done(self, report: dict) -> None:
        moved = report.get("moved", 0)
        if moved:
            self.analysis = None
            self.table.setRowCount(0)
            self._update_preview()
            self._refresh_leftovers()
            self._fit_panels()
            self._update_move_button()
            self._update_training_button()
            self.summary_label.setText(
                f"Перемещено {moved} фото. "
                "Нажмите «Сканировать», чтобы обработать оставшиеся."
            )
        errors = report.get("errors", [])
        text = f"Перемещено: {moved}"
        if report.get("duplicates_moved"):
            text += f"\nИз них дубликатов в _Дубликаты: {report['duplicates_moved']}"
        if report.get("folders"):
            text += f"\nСоздано папок: {len(report['folders'])}"
        if errors:
            text += "\n\nОшибки:\n" + "\n".join(errors[:8])
            if len(errors) > 8:
                text += f"\n… и ещё {len(errors) - 8}"
        QMessageBox.information(self, "Готово", text)
        log.info(
            "Перемещение: %d фото, папок=%d, ошибок=%d",
            moved,
            len(report.get("folders", [])),
            len(errors),
        )
        self._set_status("Перемещение завершено")

    def _error(self, title: str, message: str) -> None:
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(title)
        box.setText(message)
        box.exec()

    # ---------- закрытие ----------

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._closing = True
        self._filter_timer.stop()
        self._panel_save_timer.stop()
        self._leftover_timer.stop()
        self._hover_timer.stop()
        self._recluster_timer.stop()
        self._thumb_loader.clear_pending()
        self._stop_refinement()
        self._save_manual_edits()
        if self._refine_worker is not None:
            self._refine_worker.cancel()
            self._refine_worker.wait(3000)
            self._refine_worker.blockSignals(True)
        if hasattr(self, "training_page"):
            self.training_page.stop()
        worker = self.worker
        if worker is not None and worker.isRunning():
            log.info("Закрытие во время работы: отмена операции")
            worker.cancel()
            if not worker.wait(3000):
                log.warning(
                    "Поток не завершился за 3 с — процесс будет закрыт принудительно"
                )
            worker.blockSignals(True)
        self.settings.preview_tile_size = int(self._preview_tile)
        self.settings.leftover_tile_size = int(self._leftover_tile)
        self._collect_panel_layout()
        try:
            self.settings.window_geometry = bytes(
                self.saveGeometry().toBase64()
            ).decode("ascii")
        except Exception:
            log.exception("Не удалось сохранить положение окна")
        save_settings(self.settings)
        try:
            close_vlm()
        except Exception:
            log.exception("Не удалось остановить VLM-сервер")
        log.info("Выход")
        # Модели намеренно не выгружаем: процесс завершается через
        # TerminateProcess, а выгрузка CUDA/torch на Windows может зависнуть.
        event.accept()
