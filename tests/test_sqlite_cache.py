from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.sqlite_cache import SqliteJsonStore  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_sqlite_store_roundtrip_and_migration() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        legacy = folder / "cache_v1.json"
        db = folder / "cache_v1.db"
        legacy.write_text(
            json.dumps(
                {"a": {"x": 1, "text": "привет"}, "b": {"flag": True}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        store = SqliteJsonStore(db, legacy)
        check(store.get("a") == {"x": 1, "text": "привет"}, "legacy value a")
        check(store.get("b") == {"flag": True}, "legacy value b")
        check(legacy.with_name(legacy.name + ".migrated").exists(), "legacy renamed")
        check(not legacy.exists(), "legacy original gone after migration")
        store.put("c", {"n": [1, 2, 3]})
        store.put("a", {"x": 2})
        store.save()
        store.close()
        again = SqliteJsonStore(db, legacy)
        check(again.get("a") == {"x": 2}, "updated value persisted")
        check(again.get("b") == {"flag": True}, "old value persisted")
        check(again.get("c") == {"n": [1, 2, 3]}, "new value persisted")
        again.delete("b")
        check(again.get("b") is None, "deleted value")
        again.close()
        # Повторное открытие без legacy не падает и сохраняет данные.
        third = SqliteJsonStore(db, legacy)
        check(third.get("a") == {"x": 2}, "value after reopen")
        third.close()


def main() -> int:
    test_sqlite_store_roundtrip_and_migration()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: sqlite cache tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
