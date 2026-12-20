from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.clothing as clothing  # noqa: E402
from core.clothing import (  # noqa: E402
    ClothingColorClassifier,
    combine_clothing_colors,
)
from core.models import Photo, PhotoSet  # noqa: E402
from core.templates import build_set_tokens  # noqa: E402
from core.theme import refine_sets  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


class FakeEmbedder:
    cache_tag = "fake-color"
    dim = 16
    similarity_scale = 25.0

    def text_embeddings(self, labels):
        rows = []
        for label in labels:
            lowered = str(label).lower()
            vec = np.zeros(self.dim, dtype=np.float32)
            if "green" in lowered:
                vec[0] = 1.0
            elif "beige" in lowered:
                vec[1] = 1.0
            elif "no person" in lowered or "landscape" in lowered or "black and white" in lowered or "not visible" in lowered:
                vec[2] = 1.0
            elif "black" in lowered:
                vec[3] = 1.0
            elif "white" in lowered:
                vec[4] = 1.0
            else:
                vec[5] = 1.0
            rows.append(vec)
        return np.asarray(rows, dtype=np.float32)


def test_combine_colors() -> None:
    check(combine_clothing_colors("green", "green") == ("green", "зелёный"), "same")
    code, label = combine_clothing_colors("green", "beige")
    check(code == "green_beige", f"different code: {code}")
    check("зелёный верх" in label and "бежевый низ" in label, f"label: {label}")
    check(combine_clothing_colors("green", "") == ("green", "зелёный (верх)"), "upper only")
    check(combine_clothing_colors("", "beige") == ("beige", "бежевый (низ)"), "lower only")
    check(combine_clothing_colors("unknown", "") == ("", "—"), "unknown")
    photo = Photo(path=Path("p.jpg"), rel="p.jpg", mtime=1.0, size=1)
    photo_set = PhotoSet(
        members=[0],
        medoid=0,
        name="park",
        clothing_color="green_beige",
        clothing_color_label="зелёный верх · бежевый низ",
    )
    tokens = build_set_tokens(photo_set, [photo], base="park")
    check(tokens["color"] == "green_beige", f"color token: {tokens}")
    check(
        tokens["color_label"].startswith("zeleny"),
        f"color label token: {tokens['color_label']}",
    )


def test_classifier() -> None:
    orig_path = clothing.CLOTHING_CACHE_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            clothing.CLOTHING_CACHE_PATH = Path(tmp) / "colors.npz"
            classifier = ClothingColorClassifier(FakeEmbedder())
            green = Photo(path=Path("g.jpg"), rel="g.jpg", mtime=1.0, size=1)
            vec = np.zeros(16, dtype=np.float32)
            vec[0] = 1.0
            green.clip_embedding = vec
            result = classifier.classify(green)
            check(
                result["clothing_color"] == "green",
                f"green classified: {result}",
            )
            check("зелёный" in result["clothing_color_label"], "green label")
            check(clothing.CLOTHING_CACHE_PATH.exists(), "clothing cache saved")
            beige = Photo(path=Path("b.jpg"), rel="b.jpg", mtime=2.0, size=1)
            vec2 = np.zeros(16, dtype=np.float32)
            vec2[1] = 1.0
            beige.clip_embedding = vec2
            result2 = classifier.classify(beige)
            check(
                result2["clothing_color"] == "beige",
                f"beige classified: {result2}",
            )
    finally:
        clothing.CLOTHING_CACHE_PATH = orig_path


def _color_photo(index: int, code: str, label: str) -> Photo:
    photo = Photo(
        path=Path(f"c{index}.jpg"),
        rel=f"c{index}.jpg",
        mtime=float(index),
        size=1,
        style="live",
        style_label="живое",
        action="unknown",
        theme="selfie",
        theme_label="селфи",
        nsfw=False,
        clothing_color=code,
        clothing_color_label=label,
    )
    return photo


def test_split_sets() -> None:
    photos = [
        _color_photo(0, "green", "зелёный"),
        _color_photo(1, "green", "зелёный"),
        _color_photo(2, "green", "зелёный"),
        _color_photo(3, "beige", "бежевый"),
        _color_photo(4, "beige", "бежевый"),
        _color_photo(5, "beige", "бежевый"),
    ]
    embeddings = np.eye(6, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))],
        [0],
        [],
        photos,
        embeddings,
        min_size=2,
        use_themes=True,
        min_video_size=2,
        split_by_color=True,
    )
    check(leftovers == [], f"split leftovers: {leftovers}")
    check(len(sets) == 2, f"split sets count: {len(sets)}")
    colors = sorted(photo_set.clothing_color for photo_set in sets)
    check(colors == ["beige", "green"], f"split colors: {colors}")
    check(all(photo_set.size == 3 for photo_set in sets), "split sizes")

    mixed, leftovers2 = refine_sets(
        [list(range(6))],
        [0],
        [],
        photos,
        embeddings,
        min_size=2,
        use_themes=True,
        min_video_size=2,
        split_by_color=False,
    )
    check(len(mixed) == 1 and mixed[0].clothing_color_label == "смешано", "disabled split")
    check(leftovers2 == [], "disabled leftovers empty")

    small_photos = [
        _color_photo(10, "green", "зелёный"),
        _color_photo(11, "beige", "бежевый"),
        _color_photo(12, "beige", "бежевый"),
        _color_photo(13, "beige", "бежевый"),
    ]
    small_sets, small_left = refine_sets(
        [[0, 1, 2, 3]],
        [0],
        [],
        small_photos,
        np.eye(4, dtype=np.float32),
        min_size=3,
        use_themes=True,
        min_video_size=3,
        split_by_color=True,
    )
    check(len(small_sets) == 1 and small_sets[0].clothing_color == "beige", "small group kept set")
    check(small_left == [0], f"small color moved to leftovers: {small_left}")


def test_weighted_similarity() -> None:
    from core.cluster import find_sets, weighted_distance_matrix

    photos: list[Photo] = []
    for index, (color, pose) in enumerate(
        [
            ("green", "front"),
            ("green", "front"),
            ("beige", "back"),
            ("beige", "back"),
        ]
    ):
        photo = Photo(
            path=Path(f"w{index}.jpg"),
            rel=f"w{index}.jpg",
            mtime=float(index),
            size=1,
            style="live",
            clothing_color=color,
            pose=pose,
        )
        photo.clip_embedding = np.array([1.0, 0.0], dtype=np.float32)
        photos.append(photo)
    embeddings = np.array(
        [[1.0, 0.0, 0.0, 1.0]] * 4, dtype=np.float32
    )
    dist = weighted_distance_matrix(
        embeddings,
        photos,
        semantic_weight=0.01,
        dino_weight=0.01,
        color_weight=0.5,
        pose_weight=0.5,
    )
    check(dist[0, 1] < dist[0, 2], f"same color closer: {dist}")
    check(dist[0, 2] > 0.5, f"different color far: {dist[0, 2]}")
    sets, _, _ = find_sets(
        embeddings,
        photos,
        threshold=0.4,
        min_size=2,
        use_exif=False,
        exif_weight=0.0,
        min_video_size=2,
        similarity_weights={
            "semantic": 0.01,
            "dino": 0.01,
            "color": 0.5,
            "pose": 0.5,
        },
    )
    check(sorted(sorted(cluster) for cluster in sets) == [[0, 1], [2, 3]], f"weighted clusters: {sets}")


def main() -> int:
    test_combine_colors()
    test_classifier()
    test_split_sets()
    test_weighted_similarity()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: clothing tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
