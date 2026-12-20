from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import CACHE_DIR

CHECKPOINT_PATH = CACHE_DIR / "scan_state.json"

STAGE_LABELS = {
    "embed": "эмбеддинги",
    "theme": "стиль, действия и люди",
    "cluster": "поиск сетов",
    "caption": "названия сетов",
}


def _folder_key(folder: Path) -> str:
    try:
        return os.path.normcase(str(Path(folder).resolve()))
    except OSError:
        return os.path.normcase(str(folder))


def _read_all() -> dict:
    try:
        data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except (OSError, ValueError):
        pass
    return {}


def _write_all(data: dict) -> None:
    try:
        CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CHECKPOINT_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(CHECKPOINT_PATH)
    except OSError:
        pass


class ScanCheckpoint:
    """Промежуточный статус сканирования папки (Config/cache/scan_state.json).

    Нужен для информации о том, где остановилось сканирование, и для
    возобновления: сами результаты по партиям лежат в кэшах эмбеддингов,
    тем, действий, подписей и кадров.
    """

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.key = _folder_key(folder)

    def get(self) -> dict | None:
        entry = _read_all().get(self.key)
        return dict(entry) if isinstance(entry, dict) else None

    def update(
        self,
        stage: str,
        done: int,
        total: int,
        **extra,
    ) -> None:
        data = _read_all()
        entry = {
            "folder": str(self.folder),
            "stage": stage,
            "done": int(max(0, done)),
            "total": int(max(0, total)),
            "updated": time.time(),
        }
        entry.update(extra)
        data[self.key] = entry
        _write_all(data)

    def finish(self) -> None:
        data = _read_all()
        if self.key in data:
            data.pop(self.key, None)
            _write_all(data)


def read_checkpoint(folder: Path) -> dict | None:
    return ScanCheckpoint(folder).get()


def describe_checkpoint(entry: dict | None) -> str:
    """Короткое описание сохранённого прогресса для строки статуса."""
    if not entry:
        return ""
    stage = str(entry.get("stage", ""))
    label = STAGE_LABELS.get(stage, stage or "сканирование")
    done = int(entry.get("done", 0))
    total = int(entry.get("total", 0))
    if total > 0:
        return f"{label}: {done} / {total}"
    return label
