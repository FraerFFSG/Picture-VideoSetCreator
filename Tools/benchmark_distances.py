"""Compare allocation peaks and timings against the former square calculation."""
from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App"))

import numpy as np
from scipy.spatial.distance import squareform
from core.cluster import weighted_distance_matrix
from core.distances import condensed_distances
from core.models import Photo


def measure(function):
    tracemalloc.start()
    started = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - started
    peak = tracemalloc.get_traced_memory()[1] / 1024 ** 2
    tracemalloc.stop()
    return result, {"seconds": round(elapsed, 3), "peak_allocations_MiB": round(peak, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=2000)
    args = parser.parse_args()
    if not 2 <= args.count <= 10000:
        parser.error("count must be between 2 and 10000")
    rng = np.random.default_rng(21)
    vectors = rng.normal(size=(args.count, 128)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    photos = [Photo(Path(f"{i}.jpg"), f"{i}.jpg", 0., 0, clip_embedding=vectors[i, :64],
                    clothing_color="red" if i % 2 else "blue", pose="front" if i % 3 else "back")
              for i in range(args.count)]
    weights = {"semantic": .45, "dino": .35, "color": .12, "pose": .08}
    old, baseline = measure(lambda: squareform(weighted_distance_matrix(vectors, photos).astype(np.float64), checks=False))
    new, optimized = measure(lambda: condensed_distances(vectors, photos, weights))
    np.testing.assert_allclose(old, new, atol=2e-6)
    print(json.dumps({"files": args.count, "dimensions": 128, "old": baseline,
                      "new": optimized, "equivalent": True}, indent=2))


if __name__ == "__main__":
    main()
