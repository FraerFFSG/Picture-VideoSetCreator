from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.vlm import VlmClient, vlm_status  # noqa: E402

failures: list[str] = []


def check(condition: bool, message: str) -> None:
    if not condition:
        failures.append(message)


def test_vlm_normalize() -> None:
    client = VlmClient(enabled=False)
    result = client._normalize(
        {
            "nsfw": True,
            "explicit_level": "nude",
            "style": "anime",
            "action": "walk",
            "action_detail": "Nude Test!",
            "view": "side",
            "confidence": 85,
            "reason": "test",
        },
        ["walk", "dance"],
    )
    check(result["nsfw_score"] == 0.95, f"bool nsfw: {result}")
    check(result["style"] == "anime", "style kept")
    check(result["action"] == "walk", "valid action kept")
    check(result["action_detail"] == "nude_test", f"detail sanitized: {result}")
    check(result["confidence"] == 0.85, "percent confidence normalized")
    bad = client._normalize(
        {"nsfw": "0.25", "style": "weird", "action": "not_an_action"},
        ["walk", "dance"],
    )
    check(bad["nsfw_score"] == 0.25, f"string nsfw: {bad}")
    check(bad["style"] == "", "bad style cleared")
    check(bad["action"] == "unknown", "bad action cleared")
    colors = client._normalize(
        {"nsfw": 0.2, "upper_color": "green", "lower_color": "Beige"},
        ["walk"],
    )
    check(
        colors["clothing_upper"] == "green"
        and colors["clothing_lower"] == "beige",
        f"vlm clothing colors: {colors}",
    )
    bad_color = client._normalize({"upper_color": "neon"}, ["walk"])
    check(bad_color["clothing_upper"] == "", "bad color cleared")


def test_vlm_status_disabled() -> None:
    ok, message = vlm_status(False)
    check(not ok and "выключена" in message.lower(), f"disabled status: {message}")
    ok2, message2 = vlm_status(
        True,
        model_path=r"Z:\definitely-missing\model.gguf",
        mmproj_path=r"Z:\definitely-missing\mmproj.gguf",
    )
    check(not ok2 and "не найдена" in message2.lower(), f"missing status: {message2}")


def main() -> int:
    test_vlm_normalize()
    test_vlm_status_disabled()
    if failures:
        print("FAILED:")
        for failure in failures:
            print("  -", failure)
        return 1
    print("OK: vlm tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
