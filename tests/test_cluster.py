from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.cluster import find_sets  # noqa: E402
from core.models import Photo  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def _group(center: np.ndarray, count: int, rng, noise: float = 0.01):
    vectors = center + rng.normal(0.0, noise, (count, center.shape[0]))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def _photos(count: int, taken: list[datetime | None] | None = None) -> list[Photo]:
    result = []
    for i in range(count):
        result.append(
            Photo(
                path=Path(f"p{i}.jpg"),
                rel=f"p{i}.jpg",
                mtime=0.0,
                size=0,
                taken_at=(taken[i] if taken and i < len(taken) else None),
            )
        )
    return result


def test_basic_clustering() -> None:
    rng = np.random.default_rng(42)
    dim = 16
    centers = [
        np.eye(dim)[0],
        np.eye(dim)[1],
        np.eye(dim)[2],
    ]
    vectors = np.vstack([_group(c, 4, rng) for c in centers])
    vectors = np.vstack([vectors, np.eye(dim)[3]])
    photos = _photos(len(vectors))

    sets, medoids, leftovers = find_sets(vectors, photos, 0.2, 3, False, 0.0)
    check(len(sets) == 3, f"expected 3 sets, got {len(sets)}")
    check(all(len(s) == 4 for s in sets), "each set of 4")
    check(len(leftovers) == 1, "one leftover")
    check(all(0 <= m < len(photos) for m in medoids), "medoids valid")

    sets2, _, leftovers2 = find_sets(vectors, photos, 0.2, 5, False, 0.0)
    check(len(sets2) == 0, "min size 5 leaves nothing")
    check(len(leftovers2) == len(vectors), "all leftovers at min 5")


def test_exif_boost() -> None:
    rng = np.random.default_rng(7)
    dim = 16
    center_a = np.zeros(dim)
    center_a[0] = 1.0
    center_b = np.zeros(dim)
    center_b[0] = 0.78
    center_b[1] = np.sqrt(1 - 0.78 ** 2)

    vectors = np.vstack(
        [_group(center_a, 4, rng, 0.004), _group(center_b, 4, rng, 0.004)]
    )
    base_time = datetime(2026, 5, 1, 12, 0, 0)
    times = [base_time + timedelta(minutes=i) for i in range(4)] * 2
    photos = _photos(len(vectors), times)

    without, _, _ = find_sets(vectors, photos, 0.18, 3, False, 0.0)
    check(len(without) == 2, f"without EXIF expected 2 sets, got {len(without)}")

    with_exif, _, _ = find_sets(vectors, photos, 0.18, 3, True, 0.3)
    check(len(with_exif) == 1, f"with EXIF expected 1 set, got {len(with_exif)}")


def main() -> int:
    test_basic_clustering()
    test_exif_boost()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: cluster tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
