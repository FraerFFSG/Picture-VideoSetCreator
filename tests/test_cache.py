from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.config import CACHE_DIR  # noqa: E402
from core.embed import EmbeddingCache  # noqa: E402
from core.models import Photo  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def make_photo(name: str) -> Photo:
    return Photo(
        path=Path(name), rel=name, mtime=1.0, size=10
    )


def digest(folder: Path, tag: str) -> str:
    return hashlib.md5(f"{folder.resolve()}|{tag}".encode("utf-8")).hexdigest()[:12]


def cleanup(folder: Path, tag: str) -> None:
    d = digest(folder, tag)
    for suffix in (".bin", ".json", ".npz", ".json.tmp"):
        try:
            (CACHE_DIR / f"emb_{d}{suffix}").unlink()
        except OSError:
            pass


def test_append_cache_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        tag = "test_append_cache"
        try:
            cache = EmbeddingCache(folder, tag)
            p1, p2, p3 = make_photo("a.jpg"), make_photo("b.jpg"), make_photo("c.mp4")
            v1 = np.arange(1280, dtype=np.float32)
            v1 = v1 / np.linalg.norm(v1)
            v2 = np.ones(1280, dtype=np.float32)
            v2 = v2 / np.linalg.norm(v2)
            v3 = np.zeros(1280, dtype=np.float32)
            v3[0] = 1.0
            cache.put(p1, v1)
            cache.save()
            check(cache.bin_path.exists(), "bin cache file created")
            check(not cache.npz_path.exists(), "npz not used for new cache")

            # Второй экземпляр читает сохранённое и дописывает ещё один вектор.
            cache2 = EmbeddingCache(folder, tag)
            check(np.allclose(cache2.get(p1), v1), "cached vector loaded")
            cache2.put(p2, v2)
            cache2.save()
            cache2.put(p3, v3)
            cache2.save()

            cache3 = EmbeddingCache(folder, tag)
            check(np.allclose(cache3.get(p1), v1), "first vector after append")
            check(np.allclose(cache3.get(p2), v2), "second vector after append")
            check(np.allclose(cache3.get(p3), v3), "third vector after append")
            check(len(cache3.vectors) == 3, "vector count")
        finally:
            cleanup(folder, tag)


def test_legacy_npz_migration() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = Path(temp_dir)
        tag = "test_legacy_cache"
        d = digest(folder, tag)
        try:
            p1 = make_photo("old.jpg")
            v1 = np.ones(512, dtype=np.float32) / np.sqrt(512)
            cache = EmbeddingCache(folder, tag)
            import json

            np.savez_compressed(
                CACHE_DIR / f"emb_{d}.npz", v=np.stack([v1])
            )
            (CACHE_DIR / f"emb_{d}.json").write_text(
                json.dumps({"keys": {p1.cache_key: 0}}), encoding="utf-8"
            )
            legacy = EmbeddingCache(folder, tag)
            check(np.allclose(legacy.get(p1), v1), "legacy npz loaded")
            v2 = np.zeros(512, dtype=np.float32)
            v2[1] = 1.0
            legacy.put(make_photo("new.jpg"), v2)
            legacy.save()
            check(legacy.bin_path.exists(), "legacy migrated to bin")
            again = EmbeddingCache(folder, tag)
            check(np.allclose(again.get(p1), v1), "migrated first vector")
            check(again.dim == 512, "migrated dim")
        finally:
            cleanup(folder, tag)


def main() -> int:
    test_append_cache_roundtrip()
    test_legacy_npz_migration()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: cache tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
