"""Rebuild adapters while preserving the previous adapter and all user labels."""
from __future__ import annotations

import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

from core.training import TrainingStore, _read_adapter_file


def main() -> int:
    store = TrainingStore()
    records, _ = store.load()
    if not records:
        print("Нет сохранённых примеров: адаптер не изменён")
        return 1
    if store.adapter_path.exists():
        directory = store.dir / "backups"
        directory.mkdir(parents=True, exist_ok=True)
        backup = directory / f"adapter_before_quality_{datetime.now():%Y%m%d_%H%M%S_%f}.npz"
        shutil.copy2(store.adapter_path, backup)
        print(f"Backup: {backup}")
    store.train()
    adapter = _read_adapter_file(store.adapter_path)
    if adapter is None:
        raise RuntimeError("Не удалось прочитать сохранённый адаптер")
    print(f"Examples: {len(records)}, dimension: {adapter.dim}")
    if adapter.action is not None:
        if adapter.action.ensemble is not None:
            print(f"Action model: calibrated ridge ensemble ({len(adapter.action.ensemble.weights)} members)")
        else:
            print(f"Action neighbor weight: {adapter.action.neighbor_weight}")
    print("Saved labels and training history were not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
