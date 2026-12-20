from __future__ import annotations

import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

import core.profiles as profiles  # noqa: E402
from core.profiles import (  # noqa: E402
    all_profiles,
    delete_custom_profile,
    save_custom_profile,
)

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_profiles() -> None:
    orig = profiles.PROFILES_PATH
    try:
        with tempfile.TemporaryDirectory() as tmp:
            profiles.PROFILES_PATH = Path(tmp) / "profiles.json"
            builtin = all_profiles()
            names = [item["name"] for item in builtin]
            for expected in ("Фото", "Видео", "Аниме", "NSFW", "Архив"):
                check(expected in names, f"builtin profile {expected}")
            check(all(item["builtin"] for item in builtin), "builtin flags")
            saved = save_custom_profile(
                "Мой профиль", {"min_set_size": 9, "threshold": 0.31}
            )
            check(saved["name"] == "Мой профиль", "custom name")
            check(not saved["builtin"], "custom flag")
            loaded = all_profiles()
            custom = [item for item in loaded if not item["builtin"]]
            check(len(custom) == 1, f"custom count: {custom}")
            check(
                custom[0]["values"]["min_set_size"] == 9,
                "custom values persisted",
            )
            updated = save_custom_profile(
                "Мой профиль 2",
                {"min_set_size": 11},
                profile_id=saved["id"],
            )
            check(updated["id"] == saved["id"], "update keeps id")
            check(
                any(
                    item["name"] == "Мой профиль 2"
                    for item in all_profiles()
                ),
                "profile updated",
            )
            check(delete_custom_profile(saved["id"]), "delete returns true")
            check(
                not any(
                    not item["builtin"] for item in all_profiles()
                ),
                "custom removed",
            )
            check(not delete_custom_profile(saved["id"]), "delete missing false")
    finally:
        profiles.PROFILES_PATH = orig


def main() -> int:
    test_profiles()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: profile tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
