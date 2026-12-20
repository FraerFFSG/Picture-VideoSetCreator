from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


class SqliteJsonStore:
    """Компактный ключ→JSON-объект кэш в SQLite.

    В отличие от перезаписи всего JSON-файла на каждое сохранение, здесь
    пишутся только изменённые записи (батчем в одной транзакции). Это
    заметно быстрее и безопаснее на больших папках с десятками тысяч файлов.
    Старый JSON-кэш при первом открытии переносится в базу и переименовывается
    в ``*.migrated``, чтобы не читать его повторно.
    """

    def __init__(
        self,
        path: Path,
        legacy_json: Path | None = None,
        *,
        table: str = "kv",
    ):
        self.path = Path(path)
        self.legacy_json = Path(legacy_json) if legacy_json else None
        self.table = "".join(
            ch for ch in str(table or "kv") if ch.isalnum() or ch == "_"
        ) or "kv"
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._pending: dict[str, str] = {}
        self._ensure_schema()
        if self.legacy_json is not None and self.legacy_json.exists():
            self._migrate_legacy(self.legacy_json)

    def _ensure_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {self.table} ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL, updated REAL NOT NULL)"
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.path), timeout=30.0, check_same_thread=False
            )
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute("PRAGMA temp_store=MEMORY")
                conn.execute("PRAGMA wal_autocheckpoint=256")
                conn.execute("PRAGMA journal_size_limit=8388608")
            except sqlite3.DatabaseError:
                log.exception("Не удалось настроить SQLite-кэш %s", self.path)
            self._conn = conn
        return self._conn

    def _migrate_legacy(self, legacy: Path) -> None:
        try:
            raw = json.loads(legacy.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return
        if not isinstance(raw, dict) or not raw:
            return
        rows: list[tuple[str, str, float]] = []
        now = time.time()
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            try:
                encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            except (TypeError, ValueError):
                continue
            rows.append((str(key), encoded, now))
        if not rows:
            return
        try:
            with self._lock:
                conn = self._connect()
                conn.executemany(
                    f"INSERT OR IGNORE INTO {self.table}(key, value, updated) "
                    "VALUES (?, ?, ?)",
                    rows,
                )
                conn.commit()
                try:
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.DatabaseError:
                    pass
            try:
                legacy.rename(legacy.with_name(legacy.name + ".migrated"))
            except OSError:
                pass
            log.info(
                "Кэш %s перенесён в SQLite %s (%d записей)",
                legacy.name,
                self.path.name,
                len(rows),
            )
        except sqlite3.DatabaseError:
            log.exception("Не удалось перенести JSON-кэш %s в SQLite", legacy)

    def get(self, key: str) -> dict | None:
        key = str(key)
        with self._lock:
            pending = self._pending.get(key)
            if pending is not None:
                try:
                    value = json.loads(pending)
                    return dict(value) if isinstance(value, dict) else None
                except (ValueError, TypeError):
                    return None
            try:
                conn = self._connect()
                row = conn.execute(
                    f"SELECT value FROM {self.table} WHERE key = ?", (key,)
                ).fetchone()
            except sqlite3.DatabaseError:
                log.exception("Ошибка чтения SQLite-кэша %s", self.path)
                return None
            if row is None:
                return None
            try:
                value = json.loads(row[0])
                return dict(value) if isinstance(value, dict) else None
            except (ValueError, TypeError):
                return None

    def put(self, key: str, value: dict) -> None:
        encoded = json.dumps(
            dict(value), ensure_ascii=False, separators=(",", ":")
        )
        with self._lock:
            self._pending[str(key)] = encoded

    def delete(self, key: str) -> None:
        key = str(key)
        with self._lock:
            self._pending.pop(key, None)
            try:
                conn = self._connect()
                conn.execute(
                    f"DELETE FROM {self.table} WHERE key = ?", (key,)
                )
                conn.commit()
            except sqlite3.DatabaseError:
                log.exception("Ошибка удаления из SQLite-кэша %s", self.path)

    def save(self) -> None:
        with self._lock:
            if not self._pending:
                return
            rows = [
                (key, value, time.time())
                for key, value in self._pending.items()
            ]
            try:
                conn = self._connect()
                conn.executemany(
                    f"INSERT INTO {self.table}(key, value, updated) "
                    "VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                    "value = excluded.value, updated = excluded.updated",
                    rows,
                )
                conn.commit()
                try:
                    conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.DatabaseError:
                    pass
            except sqlite3.DatabaseError:
                log.exception("Не удалось сохранить SQLite-кэш %s", self.path)
                return
            self._pending.clear()

    def count(self) -> int:
        with self._lock:
            try:
                conn = self._connect()
                row = conn.execute(
                    f"SELECT COUNT(*) FROM {self.table}"
                ).fetchone()
                return int(row[0]) if row else 0
            except sqlite3.DatabaseError:
                return 0

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()
            try:
                conn = self._connect()
                conn.execute(f"DELETE FROM {self.table}")
                conn.commit()
            except sqlite3.DatabaseError:
                log.exception("Не удалось очистить SQLite-кэш %s", self.path)

    def close(self) -> None:
        with self._lock:
            if self._conn is None:
                return
            try:
                self._conn.commit()
            except sqlite3.DatabaseError:
                pass
            try:
                self._conn.close()
            except sqlite3.DatabaseError:
                pass
            self._conn = None

    def __del__(self):  # pragma: no cover - best effort cleanup
        try:
            self.close()
        except Exception:
            pass
