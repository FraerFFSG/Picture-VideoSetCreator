from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.nsfw as nsfw  # noqa: E402
from core.models import Photo  # noqa: E402
from core.config import Settings  # noqa: E402
from core.nsfw import (  # noqa: E402
    ExplicitNsfwScorer,
    aggregate_frame_scores,
    nsfw_threshold_for,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


class FakeEmbedder:
    cache_tag = "fake"
    dim = 4
    similarity_scale = 12.0

    def text_embeddings(self, labels):
        rows = []
        for label in labels:
            lowered = str(label).lower()
            if any(word in lowered for word in ("porn", "naked", "nude", "genital", "sex", "topless", "explicit")):
                rows.append([1.0, 0.0, 0.0, 0.0])
            else:
                rows.append([0.0, 1.0, 0.0, 0.0])
        return np.asarray(rows, dtype=np.float32)


def test_aggregation() -> None:
    score, hits = aggregate_frame_scores([0.9, 0.1, 0.1, 0.1])
    check(abs(score - (0.9 + 0.1 + 0.1) / 3.0) < 1e-6, f"top3 mean: {score}")
    check(score < 0.5 and hits == 1, "single frame does not flip whole clip")
    score2, hits2 = aggregate_frame_scores([0.9, 0.8, 0.7, 0.1])
    check(abs(score2 - 0.8) < 1e-6 and hits2 == 3, f"multi-frame:{score2}")
    score3, _ = aggregate_frame_scores([0.2])
    check(abs(score3 - 0.2) < 1e-6, "single frame score")


def test_zeroshot_scorer() -> None:
    orig_path = nsfw.ZEROSHOT_CACHE
    try:
        with tempfile.TemporaryDirectory() as tmp:
            nsfw.ZEROSHOT_CACHE = Path(tmp) / "zeroshot.npz"
            scorer = ExplicitNsfwScorer(FakeEmbedder())
            explicit = Photo(
                path=Path("x.jpg"), rel="x.jpg", mtime=1.0, size=1
            )
            explicit.clip_embedding = np.array(
                [1.0, 0.0, 0.0, 0.0], dtype=np.float32
            )
            safe = Photo(path=Path("y.jpg"), rel="y.jpg", mtime=2.0, size=1)
            safe.clip_embedding = np.array(
                [0.0, 1.0, 0.0, 0.0], dtype=np.float32
            )
            score_explicit = scorer.score_photo(explicit)
            score_safe = scorer.score_photo(safe)
            check(
                score_explicit is not None and score_explicit > 0.9,
                f"explicit score: {score_explicit}",
            )
            check(
                score_safe is not None and score_safe < 0.1,
                f"safe score: {score_safe}",
            )
            check(nsfw.ZEROSHOT_CACHE.exists(), "zeroshot cache saved")
    finally:
        nsfw.ZEROSHOT_CACHE = orig_path


def test_thresholds() -> None:
    settings = Settings(
        nsfw_threshold_photo=0.40,
        nsfw_threshold_video=0.55,
        nsfw_threshold_anime=0.60,
        nsfw_threshold_live=0.45,
    )
    photo = Photo(path=Path("p.jpg"), rel="p.jpg", mtime=1.0, size=1)
    check(nsfw_threshold_for(photo, settings) == 0.40, "photo threshold fallback")
    photo.style = "live"
    check(nsfw_threshold_for(photo, settings) == 0.45, "live threshold")
    photo.style = "anime"
    check(nsfw_threshold_for(photo, settings) == 0.60, "anime threshold")
    photo.style = "unknown"
    video = Photo(
        path=Path("v.mp4"), rel="v.mp4", mtime=1.0, size=1, kind="video"
    )
    check(nsfw_threshold_for(video, settings) == 0.55, "video threshold fallback")
    check(nsfw_threshold_for(photo, None) == 0.5, "default threshold")


def main() -> int:
    test_aggregation()
    test_zeroshot_scorer()
    test_thresholds()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: nsfw tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
