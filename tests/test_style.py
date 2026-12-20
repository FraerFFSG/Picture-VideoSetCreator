from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.action import (  # noqa: E402
    ACTION_IDS,
    ACTION_LABELS,
    ACTION_SUFFIX,
    ActionCatalog,
    ActionClassifier,
    DEFAULT_ACTION_ITEMS,
    XClipActionClassifier,
)
from core.models import Photo  # noqa: E402
from core.style import (  # noqa: E402
    STYLE_IDS,
    STYLE_LABELS,
    STYLE_SUFFIX,
    classify_clip_vectors,
    classify_label_vectors,
    clip_vectors_for_photo,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_classify_confident() -> None:
    text = np.eye(4, dtype=np.float32)
    for index, style_id in enumerate(STYLE_IDS):
        vector = np.zeros(4, dtype=np.float32)
        vector[index] = 1.0
        style, confidence, _ = classify_clip_vectors(vector[None, :], text)
        check(style == style_id, f"expected {style_id}, got {style}")
        check(confidence > 0.9, f"confidence too low: {confidence}")


def test_classify_ambiguous_is_unknown() -> None:
    text = np.eye(4, dtype=np.float32)
    vector = np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float32)
    style, _, _ = classify_clip_vectors(vector, text)
    check(style == "unknown", f"ambiguous vector must be unknown, got {style}")


def test_classify_aggregates_frames() -> None:
    text = np.eye(4, dtype=np.float32)
    # Два кадра за «anime» и один за «live»: среднее должно дать anime.
    vectors = np.array(
        [[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    style, confidence, probs = classify_clip_vectors(vectors, text)
    check(style == "anime", f"expected anime by frame vote, got {style}")
    check(abs(float(probs.sum()) - 1.0) < 1e-5, "probs must sum to 1")
    check(confidence > 0.3, f"confidence: {confidence}")


def test_action_classifier_generic() -> None:
    text = np.eye(len(ACTION_IDS), dtype=np.float32)
    for index, action_id in enumerate(ACTION_IDS):
        vector = np.zeros(len(ACTION_IDS), dtype=np.float32)
        vector[index] = 1.0
        action, confidence, _ = classify_label_vectors(
            vector[None, :], text, ACTION_IDS, 0.35, 0.06
        )
        check(action == action_id, f"expected {action_id}, got {action}")
        check(confidence > 0.9, f"confidence too low: {confidence}")


def test_clip_vectors_for_video() -> None:
    photo = Photo(
        path=Path("v.mp4"), rel="v.mp4", mtime=0.0, size=0, kind="video"
    )
    fused = np.zeros((3, 1280), dtype=np.float32)
    fused[:, :512] = 0.25
    photo.frame_vectors = fused
    vectors = clip_vectors_for_photo(photo)
    check(vectors is not None and vectors.shape == (3, 512),
          f"video clip vectors shape: {None if vectors is None else vectors.shape}")
    photo_photo = Photo(path=Path("p.jpg"), rel="p.jpg", mtime=0.0, size=0)
    photo_photo.clip_embedding = np.ones(512, dtype=np.float32) / np.sqrt(512)
    one = clip_vectors_for_photo(photo_photo)
    check(one is not None and one.shape == (1, 512), "photo clip vector shape")


def test_maps() -> None:
    check("live" in STYLE_LABELS and "anime" in STYLE_LABELS, "style labels")
    check("cartoon" in STYLE_LABELS and "cgi" in STYLE_LABELS, "style labels 2")
    check(STYLE_SUFFIX["live"] == "", "live has no suffix")
    check(STYLE_SUFFIX["anime"] == "anime", "anime suffix")
    check("dance" in ACTION_LABELS and ACTION_LABELS["dance"] == "танец",
          "action label")
    check(ACTION_SUFFIX["unknown"] == "", "unknown action suffix")
    check(all(ACTION_LABELS.get(action) for action in ACTION_IDS),
          "all actions have Russian labels")


def test_nsfw_defaults_and_catalog_roundtrip() -> None:
    nsfw_ids = {
        item["id"] for item in DEFAULT_ACTION_ITEMS if item.get("nsfw")
    }
    check("sex" in nsfw_ids and "nude" in nsfw_ids, f"nsfw actions: {nsfw_ids}")
    check(len(nsfw_ids) == 30, f"expected 30 nsfw defaults, got {len(nsfw_ids)}")
    for action_id in ("tits_drop", "pussy", "masturbation", "lesbian", "cum"):
        check(action_id in nsfw_ids, f"nsfw action missing: {action_id}")
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "actions.json"
        catalog = ActionCatalog(path)
        check(path.exists(), "catalog file should be created")
        check(len(catalog.ids) == len(DEFAULT_ACTION_ITEMS), "default count")
        items = [
            {
                "id": "wave",
                "label": "машет рукой",
                "nsfw": False,
                "prompts": ["a person waving at the camera", "someone waving"],
            },
            {
                "id": "nude",
                "label": "обнажённое тело",
                "nsfw": True,
                "prompts": ["a naked adult posing"],
            },
        ]
        catalog.save(items)
        check(catalog.ids == ("wave", "nude"), f"ids after save: {catalog.ids}")
        check(catalog.label("wave") == "машет рукой", "label after save")
        check(catalog.nsfw["nude"] is True, "nsfw flag preserved")
        again = ActionCatalog(path)
        check(again.signature == catalog.signature, "signature must survive reload")
        check(again.ids == ("wave", "nude"), "ids must survive reload")
        check(
            again.prompts["wave"]
            == ["a person waving at the camera", "someone waving"],
            "prompts must survive reload",
        )
        for bad in (
            [{"id": "Bad ID", "label": "x", "prompts": ["p"]}],
            [{"id": "unknown", "label": "x", "prompts": ["p"]}],
            [{"id": "ok", "label": "", "prompts": ["p"]}],
            [{"id": "ok", "label": "x", "prompts": []}],
            [
                {"id": "ok", "label": "x", "prompts": ["p"]},
                {"id": "ok", "label": "y", "prompts": ["q"]},
            ],
        ):
            failed = False
            try:
                catalog.save(bad)
            except ValueError:
                failed = True
            check(failed, f"invalid actions must be rejected: {bad}")


def test_xclip_windows_and_multilabel() -> None:
    frames9 = list(range(9))
    windows = XClipActionClassifier._make_windows(frames9)
    check(len(windows) == 1 and len(windows[0]) == 8, "9 frames -> 1 window")
    frames12 = list(range(12))
    windows = XClipActionClassifier._make_windows(frames12)
    check(len(windows) == 2, f"12 frames -> 2 windows: {len(windows)}")
    check(all(len(w) == 8 for w in windows), "12 frames windows size")
    check(windows[0][0] == 0 and windows[-1][-1] == 11, "windows cover clip")
    frames24 = list(range(24))
    windows = XClipActionClassifier._make_windows(frames24)
    check(len(windows) == 3 and len(windows[0]) == 8, "24 frames -> 3 windows")
    action, confidence, extras = ActionClassifier._select_labels(
        ("dance", "walk", "talk"),
        np.array([0.5, 0.3, 0.1], dtype=np.float32),
        0.25,
        0.05,
    )
    check(action == "dance" and abs(confidence - 0.5) < 1e-6, "primary label")
    check(extras == ["walk"], f"extra labels: {extras}")
    action, _, extras = ActionClassifier._select_labels(
        ("dance", "walk"), np.array([0.5, 0.48]), 0.25, 0.05
    )
    check(action == "unknown" and extras == [], "ambiguous -> unknown")


def test_xclip_adaptive_windows() -> None:
    class DummyXClip:
        _probs_confident = staticmethod(
            XClipActionClassifier._probs_confident
        )

        def __init__(self, confident: bool):
            self.confident = confident
            self.calls: list[int] = []

        def ensure(self):
            pass

        def _load_windows(self, photo):
            return [[1], [2], [3]]

        def _features_for_windows(self, windows):
            self.calls.append(len(windows))
            return np.ones((len(windows), 1), dtype=np.float32)

        def _probs_from_features(self, features, embeddings, class_ids):
            if len(features) == 1:
                return (
                    np.array([0.9, 0.1], dtype=np.float32)
                    if self.confident
                    else np.array([0.54, 0.46], dtype=np.float32)
                )
            return np.array([0.7, 0.3], dtype=np.float32)

    confident = DummyXClip(True)

    class DummyPhoto:
        is_video = True

    probs = XClipActionClassifier.subset_probs(
        confident, DummyPhoto(), np.ones((2, 1), dtype=np.float32), ("a", "b"), True
    )
    check(confident.calls == [1], f"confident uses one window: {confident.calls}")
    check(probs is not None and abs(float(probs[0]) - 0.9) < 1e-6, "confident probs")
    uncertain = DummyXClip(False)
    probs = XClipActionClassifier.subset_probs(
        uncertain, DummyPhoto(), np.ones((2, 1), dtype=np.float32), ("a", "b"), True
    )
    check(uncertain.calls == [1, 2], f"uncertain computes rest: {uncertain.calls}")
    check(probs is not None and abs(float(probs[0]) - 0.7) < 1e-6, "full probs")
    check(
        XClipActionClassifier._probs_confident(np.array([0.56, 0.44])),
        "confidence+margin",
    )
    check(
        not XClipActionClassifier._probs_confident(np.array([0.60, 0.50])),
        "margin too small",
    )


def main() -> int:
    test_classify_confident()
    test_classify_ambiguous_is_unknown()
    test_classify_aggregates_frames()
    test_action_classifier_generic()
    test_clip_vectors_for_video()
    test_maps()
    test_nsfw_defaults_and_catalog_roundtrip()
    test_xclip_windows_and_multilabel()
    test_xclip_adaptive_windows()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: style/action tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
