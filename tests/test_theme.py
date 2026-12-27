from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.cluster import find_sets  # noqa: E402
from core.config import Settings  # noqa: E402
from core.models import Photo  # noqa: E402
from core.theme import _classify_video, refine_sets  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def make_photos(themes, poses=None, count=None, styles=None, actions=None,
                videos=None, nsfw=None):
    count = count or len(themes)
    poses = poses or ["front"] * count
    styles = styles or ["unknown"] * count
    actions = actions or ["unknown"] * count
    videos = videos or [False] * count
    nsfw = nsfw or [False] * count
    photos = []
    for i in range(count):
        photo = Photo(
            path=Path(f"p{i}.mp4" if videos[i] else f"p{i}.jpg"),
            rel=f"p{i}.mp4" if videos[i] else f"p{i}.jpg",
            mtime=0.0,
            size=0,
            kind="video" if videos[i] else "photo",
        )
        photo.theme = themes[i]
        photo.pose = poses[i]
        photo.style = styles[i]
        photo.action = actions[i]
        photo.nsfw = nsfw[i]
        photo.nsfw_score = 0.9 if nsfw[i] else 0.05
        photos.append(photo)
    return photos


def test_split_by_theme() -> None:
    photos = make_photos(["duo"] * 3 + ["solo"] * 3)
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected 2 split sets, got {len(sets)}")
    check({s.theme for s in sets} == {"duo", "solo"}, "split themes")
    check(not leftovers, "no leftovers after clean split")


def test_no_split_when_small_group() -> None:
    photos = make_photos(["duo"] * 3 + ["solo"])
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(4))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 1, f"expected 1 set, got {len(sets)}")
    check(len(sets[0].members) == 4, "small group kept inside set")


def test_leftover_people_and_pose_sets() -> None:
    photos = make_photos(
        ["selfie"] * 3 + ["solo"] * 3,
        ["front"] * 3 + ["back"] * 3,
    )
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(6)), photos, embeddings, 3, True
    )
    hints = {s.name_hint for s in sets}
    check("selfie" in hints, f"selfie set missing: {hints}")
    check("back_view" in hints, f"back_view set missing: {hints}")
    check(not leftovers, "all leftovers grouped")


def test_themes_disabled() -> None:
    photos = make_photos(["duo"] * 3 + ["solo"] * 3)
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, False
    )
    check(len(sets) == 1, "no split when themes disabled")
    check(not leftovers, "no leftovers when disabled")


def test_split_by_style() -> None:
    photos = make_photos(
        ["solo"] * 3 + ["unknown"] * 3,
        styles=["live"] * 3 + ["anime"] * 3,
    )
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected 2 style sets, got {len(sets)}")
    check({s.style for s in sets} == {"live", "anime"}, "split styles")
    check(not leftovers, "no leftovers after style split")


def test_small_style_group_goes_to_leftovers() -> None:
    photos = make_photos(
        ["solo"] * 4 + ["unknown"] * 2,
        styles=["live"] * 4 + ["anime"] * 2,
    )
    embeddings = np.eye(10, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 1, f"expected 1 live set, got {len(sets)}")
    check(sets and sets[0].style == "live", "live set must not contain anime")
    check(leftovers == [4, 5], f"anime should move to leftovers: {leftovers}")


def test_leftover_style_sets() -> None:
    themes = ["solo"] * 3 + ["unknown"] * 3 + ["unknown"] * 3
    styles = ["anime"] * 3 + ["cartoon"] * 3 + ["live"] * 3
    photos = make_photos(themes, styles=styles)
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(9)), photos, embeddings, 3, True
    )
    by_style = {s.style: s for s in sets}
    check({"anime", "cartoon"} <= set(by_style), f"style sets missing: {by_style}")
    check(
        by_style.get("anime") and by_style["anime"].name_hint == "anime",
        "anime set hint",
    )
    check(
        by_style.get("cartoon")
        and by_style["cartoon"].name_hint == "cartoon",
        "cartoon set hint",
    )
    check(
        not any(s.style == "live" for s in sets),
        "live leftovers without people theme must not create a style set",
    )


def test_leftovers_do_not_mix_styles() -> None:
    themes = ["selfie"] * 3 + ["selfie"] * 3
    styles = ["live"] * 3 + ["anime"] * 3
    photos = make_photos(themes, styles=styles)
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(6)), photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected separate live/anime sets, got {len(sets)}")
    check({s.style for s in sets} == {"live", "anime"}, "leftover styles")
    for photo_set in sets:
        check(
            all(photos[i].style == photo_set.style for i in photo_set.members),
            f"set {photo_set.name_hint} mixes styles",
        )


def test_split_by_action() -> None:
    themes = ["unknown"] * 6
    styles = ["live"] * 6
    actions = ["dance"] * 3 + ["talk"] * 3
    photos = make_photos(
        themes, styles=styles, actions=actions, videos=[True] * 6
    )
    for photo in photos:
        photo.action_confidence = 0.9
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected 2 action sets, got {len(sets)}")
    check({s.action for s in sets} == {"dance", "talk"}, "split actions")
    check(not leftovers, "no leftovers after action split")


def test_small_action_group_goes_to_leftovers() -> None:
    photos = make_photos(
        ["unknown"] * 6,
        styles=["live"] * 6,
        actions=["dance"] * 4 + ["talk"] * 2,
        videos=[True] * 6,
    )
    for photo in photos:
        photo.action_confidence = 0.9
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 1 and sets[0].action == "dance", "dance set expected")
    check(leftovers == [4, 5], f"talk videos should be leftovers: {leftovers}")


def test_uncertain_video_action_does_not_split_cluster() -> None:
    photos = make_photos(
        ["unknown"] * 6,
        styles=["live"] * 6,
        actions=["dance"] * 4 + ["talk"] * 2,
        videos=[True] * 6,
    )
    for photo in photos:
        photo.action_confidence = 0.3
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 1 and sets[0].size == 6, "uncertain actions stay together")
    check(sets[0].action == "dance" and not leftovers, "majority action names the set")

    for index in (0, 1, 2, 4, 5):
        photos[index].manual_labels = True
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(leftovers == [4, 5], f"user labels still split: {leftovers}")


def test_rare_video_color_stays_in_visual_set() -> None:
    photos = make_photos(["selfie"] * 6, styles=["live"] * 6,
                         actions=["dance"] * 6, videos=[True] * 6)
    for photo, color in zip(photos, ["red"] * 4 + ["blue", ""]):
        photo.clothing_color = color
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 1 and not leftovers, f"rare colors kept: {leftovers}")


def test_leftover_action_sets() -> None:
    photos = make_photos(
        ["no_people"] * 3 + ["unknown"] * 3,
        styles=["live"] * 6,
        actions=["walk"] * 3 + ["drive"] * 3,
        videos=[True] * 6,
    )
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(6)), photos, embeddings, 3, True
    )
    hints = {s.name_hint for s in sets}
    check(hints == {"walk", "drive"}, f"action leftover hints: {hints}")
    check(all(s.style == "live" for s in sets), "live style preserved")
    check(not leftovers, "action leftovers grouped")


def test_leftover_action_theme_hint() -> None:
    photos = make_photos(
        ["selfie"] * 3,
        styles=["live"] * 3,
        actions=["dance"] * 3,
        videos=[True] * 3,
    )
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(3)), photos, embeddings, 3, True
    )
    check(len(sets) == 1, "one action+theme set expected")
    check(sets and sets[0].name_hint == "dance_selfie",
          f"hint: {sets[0].name_hint if sets else None}")
    check(sets and sets[0].style == "live" and sets[0].action == "dance",
          "style/action fields")
    check(not leftovers, "no leftovers")


def test_animation_action_sets() -> None:
    photos = make_photos(
        ["unknown"] * 6,
        styles=["anime"] * 6,
        actions=["dance"] * 3 + ["fight"] * 3,
        videos=[True] * 6,
    )
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [], [], list(range(6)), photos, embeddings, 3, True
    )
    hints = {s.name_hint for s in sets}
    check(hints == {"anime_dance", "anime_fight"},
          f"anime action hints: {hints}")
    check(all(s.style == "anime" for s in sets), "anime style preserved")
    check(not leftovers, "anime action leftovers grouped")


def test_photo_and_video_action_do_not_mix() -> None:
    # Фото (действие unknown) и танцующее видео не должны оказаться в одном сете.
    photos = make_photos(
        ["solo"] * 6,
        styles=["live"] * 6,
        actions=["dance"] * 3 + ["unknown"] * 3,
        videos=[True] * 3 + [False] * 3,
    )
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected video-action and photo sets: {len(sets)}")
    actions = {s.action for s in sets}
    check(actions == {"dance", "unknown"}, f"actions: {actions}")


def test_min_sizes_defaults_and_video_threshold() -> None:
    settings = Settings()
    check(settings.min_set_size == 7, f"photo default: {settings.min_set_size}")
    check(
        settings.min_video_set_size == 3,
        f"video default: {settings.min_video_set_size}",
    )
    # Три видео образуют сет при видео-минимуме 3, хотя фото-минимум 7.
    videos = make_photos(
        ["unknown"] * 3,
        styles=["live"] * 3,
        videos=[True] * 3,
    )
    embeddings = np.ones((6, 6), dtype=np.float32)
    members, medoids, leftovers = find_sets(
        embeddings[:3],
        videos,
        threshold=0.2,
        min_size=7,
        use_exif=False,
        exif_weight=0.0,
        min_video_size=3,
    )
    check(len(members) == 1 and not leftovers, f"3 videos set: {members}")
    # Три фото при фото-минимуме 7 сет не образуют.
    photos = make_photos(["solo"] * 3, styles=["live"] * 3)
    members, medoids, leftovers = find_sets(
        embeddings[:3],
        photos,
        threshold=0.2,
        min_size=7,
        use_exif=False,
        exif_weight=0.0,
        min_video_size=3,
    )
    check(not members and leftovers == [0, 1, 2], "3 photos must be leftovers")
    # В refine_sets видео-порог тоже действует.
    sets, left = refine_sets(
        [list(range(3))],
        [0],
        [],
        videos,
        embeddings,
        7,
        True,
        min_video_size=3,
    )
    check(len(sets) == 1 and not left, f"refine 3 videos: {sets}, {left}")


def test_classify_video_frame_vectors() -> None:
    photo = Photo(
        path=Path("v.mp4"), rel="v.mp4", mtime=0.0, size=0, kind="video"
    )
    vectors = np.zeros((2, 1280), dtype=np.float32)
    vectors[:, 0] = 1.0
    photo.frame_vectors = vectors
    photo.clip_embedding = vectors[0, :512].copy()

    class Text:
        _selfie = np.zeros((3, 512), dtype=np.float32)
        _selfie[0, 0] = 1.0
        _pose = np.zeros((5, 512), dtype=np.float32)
        _pose[0, 0] = 1.0

    theme, selfie, pose = _classify_video(photo, 1, Text())
    check(theme == "selfie", f"video theme: {theme}")
    check(selfie is True, "video selfie flag")
    check(pose == "front", f"video pose: {pose}")


def test_split_by_nsfw() -> None:
    photos = make_photos(
        ["solo"] * 6,
        styles=["live"] * 6,
        nsfw=[False] * 3 + [True] * 3,
    )
    embeddings = np.eye(20, dtype=np.float32)
    sets, leftovers = refine_sets(
        [list(range(6))], [0], [], photos, embeddings, 3, True
    )
    check(len(sets) == 2, f"expected safe + nsfw sets, got {len(sets)}")
    flags = {s.nsfw for s in sets}
    check(flags == {False, True}, f"nsfw split flags: {flags}")
    check(not leftovers, "no leftovers after nsfw split")
    nsfw_set = next(s for s in sets if s.nsfw)
    check(
        all(photos[i].nsfw for i in nsfw_set.members),
        "nsfw set contains only nsfw files",
    )

    safe, remaining = refine_sets(
        [], [], [0, 1, 2, 3, 4, 5], photos, embeddings, 3, True
    )
    check(len(safe) == 2, f"leftover nsfw split: {len(safe)}")
    check({s.nsfw for s in safe} == {False, True}, "leftover nsfw flags")
    check(not remaining, "all leftover photos grouped")


def main() -> int:
    test_classify_video_frame_vectors()
    test_min_sizes_defaults_and_video_threshold()
    test_split_by_nsfw()
    test_split_by_theme()
    test_no_split_when_small_group()
    test_leftover_people_and_pose_sets()
    test_themes_disabled()
    test_split_by_style()
    test_small_style_group_goes_to_leftovers()
    test_leftover_style_sets()
    test_leftovers_do_not_mix_styles()
    test_split_by_action()
    test_small_action_group_goes_to_leftovers()
    test_uncertain_video_action_does_not_split_cluster()
    test_rare_video_color_stays_in_visual_set()
    test_leftover_action_sets()
    test_leftover_action_theme_hint()
    test_animation_action_sets()
    test_photo_and_video_action_do_not_mix()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: theme tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
