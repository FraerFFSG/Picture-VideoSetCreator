"""Durable per-file move journal and conservative rollback."""
from __future__ import annotations

import json
import logging
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from .config import CONFIG_DIR

HISTORY_DIR = CONFIG_DIR / "moves"


class MoveJournal:
    def __init__(self, root: Path):
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        self.path = HISTORY_DIR / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{uuid.uuid4().hex[:8]}.jsonl"
        self.append({"event": "begin", "root": str(root.resolve())})
        self.count = 0

    def append(self, data: dict) -> None:
        with self.path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b"\n":
                    handle.write(b"\n")
            handle.write((json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())

    def move(self, source: Path, destination: Path) -> None:
        if destination.exists():
            raise FileExistsError(f"Путь уже занят: {destination}")
        stat = source.stat()
        self.count += 1
        entry = {"event": "plan", "id": self.count,
                 "source": str(source.resolve()), "destination": str(destination.resolve()),
                 "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        # A durable plan exists even after a crash between rename and 'done'.
        self.append(entry)
        shutil.move(str(source), str(destination))
        try:
            self.append({"event": "done", "id": self.count})
        except OSError:
            logging.getLogger(__name__).exception("Перемещение записано как plan; будет восстановлено по путям")


def _read(path: Path):
    header = None
    entries, undone = {}, set()
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue  # An interrupted final write must not lose earlier entries.
            if record.get("event") == "begin":
                header = record
            elif record.get("event") == "plan":
                entries[record["id"]] = record
            elif record.get("event") == "undone":
                undone.add(record["id"])
    return header, [e for key, e in entries.items() if key not in undone]


def latest_move(root: Path | None = None) -> Path | None:
    if not HISTORY_DIR.exists():
        return None
    for path in sorted(HISTORY_DIR.glob("*.jsonl"), reverse=True):
        try:
            header, entries = _read(path)
            if header and entries and (root is None or Path(header["root"]) == root.resolve()):
                return path
        except (OSError, KeyError, TypeError):
            continue
    return None


def undo_moves(path: Path, progress=None, should_cancel=None) -> dict:
    header, entries = _read(path)
    if not header:
        raise ValueError("Некорректный журнал перемещения")
    journal = object.__new__(MoveJournal)
    journal.path = path
    restored, errors = 0, []
    for done, entry in enumerate(reversed(entries), 1):
        if should_cancel and should_cancel():
            break
        source, destination = Path(entry["source"]), Path(entry["destination"])
        try:
            if source.exists():
                if not destination.exists():
                    # Move never happened, or a previous rollback finished just before a crash.
                    journal.append({"event": "undone", "id": entry["id"]})
                    continue
                raise FileExistsError(f"Исходный путь уже занят: {source}")
            stat = destination.stat()
            if stat.st_size != entry["size"] or stat.st_mtime_ns != entry["mtime_ns"]:
                raise ValueError(f"Файл после перемещения изменён: {destination}")
            source.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(destination), str(source))
            restored += 1
            journal.append({"event": "undone", "id": entry["id"]})
        except (OSError, ValueError) as exc:
            errors.append(str(exc))
        if progress:
            progress(done, len(entries))
    return {"restored": restored, "errors": errors, "journal": str(path)}
