from __future__ import annotations

import logging
import copy
import threading
from pathlib import Path

import numpy as np

from PySide6.QtCore import QThread, Signal

from core.config import Settings
from core.duplicates import find_duplicates
from core.models import Analysis, PhotoSet
from core.mover import move_sets, move_files_to_folder
from core.move_history import undo_moves
from core.pipeline import Cancelled, ModelHub, Reporter, analyze, recluster
from core.quality import QualityThresholds, scan_quality

log = logging.getLogger(__name__)


class _BaseWorker(QThread):
    status = Signal(str)
    progress = Signal(int)
    done = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self):
        super().__init__()
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def should_cancel(self) -> bool:
        return self._cancel.is_set()

    def _report(self) -> Reporter:
        return Reporter(self.status.emit, self.progress.emit, self.should_cancel)


class AnalyzeWorker(_BaseWorker):
    def __init__(self, folder: Path, settings: Settings, hub: ModelHub,
                 preserved: dict[str, str] | None = None):
        super().__init__()
        self.folder = folder
        self.settings = settings
        self.hub = hub
        self.preserved = preserved

    def run(self) -> None:
        try:
            log.info("Анализ: старт %s", self.folder)
            result = analyze(
                self.folder, self.settings, self.hub, self._report(),
                self.preserved,
            )
            log.info("Анализ: готово, сетов=%d", len(result.sets))
            self.done.emit(result)
        except (Cancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001 - показываем пользователю
            log.exception("Ошибка анализа")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class ReclusterWorker(_BaseWorker):
    def __init__(self, analysis: Analysis, settings: Settings, hub: ModelHub,
                 preserved: dict[str, str] | None = None,
                 force_themes: bool = False):
        super().__init__()
        self.analysis = analysis
        self.settings = settings
        self.hub = hub
        self.preserved = preserved
        self.force_themes = force_themes

    def run(self) -> None:
        try:
            log.info("Пересчёт: старт, порог=%.2f", self.settings.threshold)
            result = recluster(
                self.analysis, self.settings, self.hub, self._report(),
                self.preserved, force_themes=self.force_themes,
            )
            log.info("Пересчёт: готово, сетов=%d", len(result.sets))
            self.done.emit(result)
        except (Cancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка пересчёта")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class RefineWorker(_BaseWorker):
    """Owns a snapshot; the UI remains free to edit the live layout."""

    def __init__(self, analysis: Analysis, settings: Settings, hub: ModelHub):
        super().__init__()
        # Share immutable feature storage; copy mutable labels and membership.
        # A large video folder must not duplicate every frame vector for VLM.
        memo = {}
        for photo in analysis.photos:
            for value in vars(photo).values():
                if isinstance(value, np.ndarray):
                    view = value.view()
                    view.flags.writeable = False
                    memo[id(value)] = view
        self.analysis = copy.deepcopy(analysis, memo)
        self.settings = copy.deepcopy(settings)
        self.hub = hub

    def run(self) -> None:
        try:
            excluded = set(self.analysis.duplicates)
            photos = [p for i, p in enumerate(self.analysis.photos) if i not in excluded]
            changed = self.hub.refine_vlm(photos, self.settings, self._report())
            if self.should_cancel():
                raise Cancelled()
            if not changed:
                return
            result = recluster(self.analysis, self.settings, self.hub, self._report())
            if self.should_cancel():
                raise Cancelled()
            self.done.emit(result)
        except (Cancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:
            log.exception("Ошибка фонового уточнения")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class MoveWorker(_BaseWorker):
    def __init__(self, analysis: Analysis, sets: list[PhotoSet],
                 path_template: str = "{name}", duplicates: list[int] | None = None,
                 plan: list[dict] | None = None):
        super().__init__()
        self.analysis = analysis
        self.sets = sets
        self.path_template = path_template
        self.duplicates = list(duplicates or [])
        self.plan = plan

    def run(self) -> None:
        try:
            log.info(
                "Перемещение: старт, сетов=%d, дубликатов=%d",
                len(self.sets),
                len(self.duplicates),
            )
            report = move_sets(
                self.analysis,
                self.sets,
                progress=lambda c, t: self.progress.emit(
                    int(100 * c / t) if t else 100
                ),
                should_cancel=self.should_cancel,
                path_template=self.path_template,
                duplicates=self.duplicates,
                plan=self.plan,
            )
            log.info("Перемещение: готово, %d файлов", report.get("moved", 0))
            self.done.emit(report)
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка перемещения")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class MoveFilesWorker(_BaseWorker):
    def __init__(self, paths: list[Path], target: Path):
        super().__init__()
        self.paths, self.target = paths, target

    def run(self) -> None:
        try:
            self.done.emit(move_files_to_folder(self.paths, self.target,
                progress=lambda c, t: self.progress.emit(int(100 * c / t) if t else 100),
                should_cancel=self.should_cancel))
        except Exception as exc:
            log.exception("Ошибка перемещения файлов")
            self.failed.emit(str(exc))


class UndoMoveWorker(_BaseWorker):
    def __init__(self, journal: Path):
        super().__init__()
        self.journal = journal

    def run(self) -> None:
        try:
            self.done.emit(undo_moves(self.journal,
                progress=lambda c, t: self.progress.emit(int(100 * c / t) if t else 100),
                should_cancel=self.should_cancel))
        except Exception as exc:
            log.exception("Ошибка отмены перемещения")
            self.failed.emit(str(exc))


class DuplicateScanWorker(_BaseWorker):
    def __init__(self, folder: Path, max_distance: int = 6):
        super().__init__()
        self.folder = folder
        self.max_distance = int(max_distance)

    def run(self) -> None:
        try:
            log.info("Поиск дубликатов: старт %s", self.folder)
            groups, errors = find_duplicates(
                self.folder,
                self.max_distance,
                progress=lambda c, t: self.progress.emit(
                    int(100 * c / t) if t else 100
                ),
                status=self.status.emit,
                should_cancel=self.should_cancel,
            )
            log.info("Поиск дубликатов: групп=%d", len(groups))
            self.done.emit({"groups": groups, "errors": errors})
        except (Cancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка поиска дубликатов")
            self.failed.emit(str(exc) or exc.__class__.__name__)


class QualityScanWorker(_BaseWorker):
    def __init__(self, folder: Path, thresholds: QualityThresholds):
        super().__init__()
        self.folder = folder
        self.thresholds = thresholds

    def run(self) -> None:
        try:
            log.info("Проверка качества: старт %s", self.folder)
            flagged, errors = scan_quality(
                self.folder,
                self.thresholds,
                progress=lambda c, t: self.progress.emit(
                    int(100 * c / t) if t else 100
                ),
                should_cancel=self.should_cancel,
            )
            log.info("Проверка качества: найдено=%d", len(flagged))
            self.done.emit({"items": flagged, "errors": errors})
        except (Cancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            log.exception("Ошибка проверки качества")
            self.failed.emit(str(exc) or exc.__class__.__name__)
