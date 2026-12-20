from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from .config import CONFIG_DIR
from .models import Analysis, PhotoSet
from .naming import slugify
from .templates import path_to_parts, render_set_path
from .move_history import MoveJournal

log = logging.getLogger(__name__)

MOVE_LOG = CONFIG_DIR / "move_log.txt"


def _unique_path(folder: Path, parts: list[str]) -> Path:
    safe_parts = [part for part in parts if part] or ["set"]
    candidate = folder.joinpath(*safe_parts)
    if not candidate.exists():
        return candidate
    stem = candidate.name
    for i in range(2, 1000):
        alt = candidate.with_name(f"{stem}_{i}")
        if not alt.exists():
            return alt
    return candidate.with_name(f"{stem}_{datetime.now():%H%M%S}")


def _append_move_log(lines: list[str]) -> None:
    if not lines:
        return
    try:
        MOVE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with MOVE_LOG.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    except OSError:
        pass


def _unique_file(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(2, 10000):
        alt = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not alt.exists():
            return alt
    return path.with_name(f"{path.stem}_{datetime.now():%H%M%S%f}{path.suffix}")


def plan_set_moves(analysis: Analysis, sets: list[PhotoSet],
                   path_template: str = "{name}", duplicates=None) -> list[dict]:
    """Freeze exact destination paths for preview and execution."""
    plan, seen, reserved = [], set(), set()
    folder = analysis.folder

    def add(index, target, name, duplicate=False):
        photo = analysis.photos[index]
        source = photo.path.resolve()
        if source in seen:
            return
        seen.add(source)
        destination = _unique_file(target / source.name)
        number = 2
        while destination in reserved:
            destination = target / f"{source.stem} ({number}){source.suffix}"
            number += 1
        reserved.add(destination)
        plan.append({"source": str(source), "destination": str(destination),
                     "set": name, "duplicate": duplicate,
                     "size": photo.size, "mtime_ns": photo.mtime_ns or round(photo.mtime * 1e9)})

    folders = set()
    for group in sets:
        try:
            parts = render_set_path(path_template or "{name}", group, analysis.photos, max_len=48)
        except ValueError:
            parts = [slugify(group.name, 48)]
        target = _unique_path(folder, parts).resolve()
        base, number = target, 2
        while target in folders or target.exists():
            target = base.with_name(f"{base.name}_{number}")
            number += 1
        folders.add(target)
        for index in group.members:
            add(index, target, group.name)
    for index in sorted(set(duplicates or [])):
        if 0 <= index < len(analysis.photos):
            add(index, (folder / "_Дубликаты").resolve(), "Дубликаты", True)
    return plan


def move_sets(analysis: Analysis, sets: list[PhotoSet], progress=None,
              should_cancel=None, path_template: str = "{name}", duplicates=None,
              plan: list[dict] | None = None) -> dict:
    plan = plan if plan is not None else plan_set_moves(analysis, sets, path_template, duplicates)
    journal = MoveJournal(analysis.folder)
    moved, duplicates_moved = 0, 0
    errors, log_lines = [], []
    folders, handled = set(), set()
    for done, entry in enumerate(plan, 1):
        if should_cancel and should_cancel():
            errors.append("Перемещение остановлено пользователем")
            break
        source, destination = Path(entry["source"]), Path(entry["destination"])
        try:
            stat = source.stat()
            if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
                raise ValueError("файл изменён после анализа; выполните сканирование заново")
            destination.parent.mkdir(parents=True, exist_ok=True)
            journal.move(source, destination)
            moved += 1
            duplicates_moved += int(entry["duplicate"])
            folders.add(path_to_parts(analysis.folder, destination.parent))
            handled.add(entry["set"])
            log_lines.append(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{source}\t->\t{destination}")
        except (OSError, ValueError) as exc:
            errors.append(f"{source.name}: {exc}")
        if progress:
            progress(done, len(plan))
    _append_move_log(log_lines)
    return {"moved": moved, "errors": errors, "folders": sorted(folders),
            "sets": sorted(handled), "duplicates_moved": duplicates_moved,
            "journal": str(journal.path)}


def move_files_to_folder(
    paths: list[Path],
    target_folder: Path,
    progress=None,
    should_cancel=None,
    journal: MoveJournal | None = None,
) -> dict:
    """Переместить выбранные файлы в одну папку (дубликаты/некачественные)."""
    moved = 0
    errors: list[str] = []
    log_lines: list[str] = []
    total = len(paths)
    journal = journal or MoveJournal(Path(paths[0]).parent if paths else target_folder.parent)
    try:
        target_folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return {
            "moved": 0,
            "errors": [f"Не удалось создать папку «{target_folder}»: {exc}"],
            "folder": str(target_folder),
        }
    for index, source in enumerate(paths):
        if should_cancel and should_cancel():
            errors.append("Операция остановлена пользователем")
            break
        source = Path(source)
        if not source.exists():
            errors.append(f"{source.name}: файл не найден")
        else:
            destination = _unique_file(target_folder / source.name)
            try:
                journal.move(source, destination)
                moved += 1
                log_lines.append(
                    f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{source}\t->\t{destination}"
                )
            except OSError as exc:
                errors.append(f"{source.name}: {exc}")
        if progress:
            progress(index + 1, total)
    _append_move_log(log_lines)
    return {"moved": moved, "errors": errors, "folder": str(target_folder), "journal": str(journal.path)}
