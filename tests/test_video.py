from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.cluster import adjust_video_distances, find_sets  # noqa: E402
from core.models import Photo  # noqa: E402
from core.video import (  # noqa: E402
    _normalize_rotation,
    auto_frame_count,
    format_duration,
    motion_label,
    parse_iso6709,
    select_stable_frames,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def solid(color, count: int) -> list[Image.Image]:
    return [Image.new("RGB", (32, 32), color) for _ in range(count)]


def test_metadata() -> None:
    check(parse_iso6709("+55.7500+037.6100/") == (55.75, 37.61), "ISO6709")
    check(parse_iso6709("-33.1-070.2/") == (-33.1, -70.2), "ISO6709 negative")
    check(parse_iso6709("") is None, "ISO6709 empty")
    check(parse_iso6709("+200.0+037.0/") is None, "ISO6709 invalid")
    check(_normalize_rotation(90) == 90, "rotation 90")
    check(_normalize_rotation(-90) == 270, "rotation -90")
    check(_normalize_rotation(45) == 0, "rotation 45")
    check(format_duration(3.2) == "0:03", "duration short")
    check(format_duration(3725) == "1:02:05", "duration long")


def test_motion_and_cuts() -> None:
    still = solid((40, 120, 200), 5)
    check(motion_label(still) == "статичное", "static motion")

    moving = []
    for index in range(5):
        color = (255, 255, 255) if index % 2 else (0, 0, 0)
        moving.append(Image.new("RGB", (32, 32), color))
    check(motion_label(moving) == "активное", "active motion")

    frames = solid((200, 30, 30), 7) + solid((30, 30, 200), 4)
    selected = select_stable_frames(frames, 4)
    check(len(selected) == 4, "stable frame count")
    check(
        all(frame.getpixel((0, 0))[0] > 150 for frame in selected),
        "dominant scene chosen",
    )


def test_video_distances() -> None:
    dim = 8
    angles = [0.0, 0.6, 0.7]
    vectors = []
    for angle in angles:
        vector = np.zeros(dim, dtype=np.float32)
        vector[0] = np.cos(angle)
        vector[1] = np.sin(angle)
        vectors.append(vector)
    embeddings = np.stack(vectors * 1)
    photos = [
        Photo(path=Path(f"v{i}.mp4"), rel=f"v{i}.mp4", mtime=0.0, size=0, kind="video")
        for i in range(3)
    ]

    strict, _, left_strict = find_sets(
        embeddings, photos, 0.15, 3, False, 0.0, video_threshold=0.15
    )
    check(len(strict) == 0, "videos not grouped with strict threshold")
    check(len(left_strict) == 3, "all videos leftover")

    wide, _, _ = find_sets(
        embeddings, photos, 0.15, 3, False, 0.0, video_threshold=0.40
    )
    check(len(wide) == 1 and len(wide[0]) == 3, "videos grouped with wide threshold")

    dist = np.ones((2, 2), dtype=np.float32)
    np.fill_diagonal(dist, 0.0)
    mixed_photos = [
        Photo(path=Path("v.mp4"), rel="v.mp4", mtime=0.0, size=0, kind="video"),
        Photo(path=Path("p.jpg"), rel="p.jpg", mtime=0.0, size=0),
    ]
    mixed_emb = np.stack([vectors[0], vectors[2]])
    adjusted = adjust_video_distances(
        dist.copy(),
        mixed_emb,
        mixed_photos,
        0.2,
        video_threshold=0.2,
        mixed_penalty=0.03,
        frame_vectors={0: np.stack([vectors[2]])},
    )
    check(
        abs(float(adjusted[0, 1]) - 0.03) < 1e-5,
        "mixed distance uses nearest frame plus penalty",
    )


def test_auto_frame_count() -> None:
    expected = {
        0: 8,
        3: 8,
        9.9: 8,
        10: 9,
        30: 11,
        60: 14,
        120: 20,
        160: 24,
        200: 24,
    }
    for duration, frames in expected.items():
        got = auto_frame_count(duration)
        check(got == frames, f"auto frames for {duration}s: {got} != {frames}")


def test_unified_frame_cache() -> None:
    import tempfile

    import core.video as video

    orig_dir = video.FRAMES_CACHE_DIR
    orig_meta = video._PERSIST_META
    orig_probe = video.probe
    orig_extract = video._extract
    calls: list[int] = []

    def fake_probe(path, should_cancel=None):
        return video.VideoInfo(duration=25.0)

    def fake_extract(path, key, count, duration=None, should_cancel=None):
        calls.append(int(count))
        return [Image.new("RGB", (32, 32), (count, count, count)) for _ in range(int(count))]

    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            folder = Path(temp_dir)
            video.FRAMES_CACHE_DIR = folder / "frames"
            video._PERSIST_META = folder / "video_meta.json"
            video.probe = fake_probe
            video._extract = fake_extract
            path = folder / "clip.mp4"
            path.write_bytes(b"fake-video")
            key = "test_unified_frames_key"
            # Первый вызов с 3 кадрами всё равно извлекает полный набор (10).
            first = video.load_frames(path, key, 3)
            check(len(first) == 10, f"canonical frame count: {len(first)}")
            check(calls == [10], f"first extraction count: {calls}")
            # Последующие этапы с другим числом кадров не запускают ffmpeg.
            second = video.load_frames(path, key, 8)
            third = video.load_frames(path, key, 3)
            check(calls == [10], f"frames reused without re-extract: {calls}")
            check(len(second) == 10 and len(third) == 10, "same cached frames")
            # Изменение файла сбрасывает кэш.
            path.write_bytes(b"other-size-video")
            fourth = video.load_frames(path, key, 3)
            check(len(calls) == 2 and len(fourth) == 10, "cache invalidated on change")
    finally:
        video.FRAMES_CACHE_DIR = orig_dir
        video._PERSIST_META = orig_meta
        video.probe = orig_probe
        video._extract = orig_extract


def main() -> int:
    test_metadata()
    test_motion_and_cuts()
    test_video_distances()
    test_auto_frame_count()
    test_unified_frame_cache()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: video tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
