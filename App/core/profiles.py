from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from .config import PROFILES_PATH

log = logging.getLogger(__name__)

BUILTIN_PROFILES: list[dict] = [
    {
        "id": "builtin_photo",
        "name": "Фото",
        "builtin": True,
        "values": {
            "use_videos": False,
            "min_set_size": 7,
            "threshold": 0.20,
            "split_by_clothing_color": True,
            "filter_bad_quality": False,
        },
    },
    {
        "id": "builtin_video",
        "name": "Видео",
        "builtin": True,
        "values": {
            "use_videos": True,
            "min_video_set_size": 3,
            "video_threshold": 0.17,
            "video_max_duration": 600,
            "threshold": 0.23,
            "split_by_clothing_color": True,
        },
    },
    {
        "id": "builtin_anime",
        "name": "Аниме",
        "builtin": True,
        "values": {
            "use_videos": True,
            "threshold": 0.20,
            "nsfw_threshold_anime": 0.55,
            "nsfw_threshold_cartoon": 0.55,
            "nsfw_threshold_cgi": 0.55,
            "weight_color": 0.16,
            "weight_pose": 0.05,
            "weight_semantic": 0.44,
            "weight_dino": 0.35,
            "split_by_clothing_color": True,
        },
    },
    {
        "id": "builtin_nsfw",
        "name": "NSFW",
        "builtin": True,
        "values": {
            "min_set_size": 5,
            "min_video_set_size": 3,
            "threshold": 0.22,
            "video_threshold": 0.17,
            "nsfw_threshold_photo": 0.45,
            "nsfw_threshold_video": 0.45,
            "nsfw_threshold_live": 0.45,
            "vlm_enabled": True,
            "vlm_nsfw_low": 0.20,
            "vlm_nsfw_high": 0.80,
            "vlm_verify_color": True,
            "vlm_verify_action": True,
            "split_by_clothing_color": True,
        },
    },
    {
        "id": "builtin_archive",
        "name": "Архив",
        "builtin": True,
        "values": {
            "use_videos": True,
            "use_name_sets": True,
            "filter_bad_quality": True,
            "quality_blur": 30.0,
            "min_set_size": 7,
            "min_video_set_size": 3,
            "threshold": 0.23,
            "split_by_clothing_color": True,
        },
    },
]


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9а-яё]+", "_", str(text).lower()).strip("_")
    return slug[:40] or "profile"


def load_custom_profiles() -> list[dict]:
    if not PROFILES_PATH.exists():
        return []
    try:
        raw = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("profiles") if isinstance(raw, dict) else raw
    result: list[dict] = []
    if not isinstance(items, list):
        return result
    for item in items:
        if not isinstance(item, dict):
            continue
        profile_id = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        values = item.get("values")
        if (
            not profile_id
            or profile_id.startswith("builtin_")
            or not name
            or not isinstance(values, dict)
        ):
            continue
        result.append({
            "id": profile_id,
            "name": name,
            "builtin": False,
            "values": dict(values),
        })
    return result


def _write_custom(profiles: list[dict]) -> None:
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILES_PATH.with_suffix(".json.tmp")
    payload = {
        "profiles": [
            {
                "id": item["id"],
                "name": item["name"],
                "values": item["values"],
            }
            for item in profiles
        ]
    }
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(PROFILES_PATH)


def all_profiles() -> list[dict]:
    return [dict(item) for item in BUILTIN_PROFILES] + load_custom_profiles()


def save_custom_profile(
    name: str,
    values: dict,
    profile_id: str | None = None,
) -> dict:
    clean_name = str(name or "").strip()
    if not clean_name:
        raise ValueError("Укажите название профиля")
    if not isinstance(values, dict):
        values = {}
    profiles = load_custom_profiles()
    existing = None
    for item in profiles:
        if profile_id and item["id"] == profile_id:
            existing = item
            break
        if not profile_id and item["name"].lower() == clean_name.lower():
            existing = item
            break
    if existing is not None:
        existing["name"] = clean_name
        existing["values"] = dict(values)
        result = existing
    else:
        base = f"custom_{_slug(clean_name)}"
        candidate = base
        suffix = 2
        used = {item["id"] for item in profiles} | {
            item["id"] for item in BUILTIN_PROFILES
        }
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        result = {"id": candidate, "name": clean_name, "values": dict(values)}
        profiles.append(result)
    _write_custom(profiles)
    log.info("Профиль настроек сохранён: %s", clean_name)
    returned = dict(result)
    returned["builtin"] = False
    return returned


def delete_custom_profile(profile_id: str) -> bool:
    profiles = load_custom_profiles()
    remaining = [item for item in profiles if item["id"] != profile_id]
    if len(remaining) == len(profiles):
        return False
    _write_custom(remaining)
    log.info("Профиль настроек удалён: %s", profile_id)
    return True
