from __future__ import annotations

import re
import unicodedata
from datetime import date
from pathlib import Path

from .naming import slugify, transliterate

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")

NAME_FIELDS: tuple[str, ...] = (
    "base",
    "theme",
    "theme_label",
    "style",
    "style_label",
    "action",
    "action_label",
    "detail",
    "detail_label",
    "view",
    "view_label",
    "color",
    "color_label",
    "text",
    "nsfw",
    "count",
    "date",
)

PATH_FIELDS: tuple[str, ...] = (
    "name",
    "theme",
    "theme_label",
    "style",
    "style_label",
    "action",
    "action_label",
    "detail",
    "detail_label",
    "view",
    "view_label",
    "color",
    "color_label",
    "text",
    "nsfw",
    "count",
    "date",
)

_THEME_SHORT = {
    "selfie_group": "selfie",
    "selfie": "selfie",
    "group": "group",
    "trio": "trio",
    "duo": "duo",
    "solo": "solo",
}


def _valid_placeholders(template: str, allowed: tuple[str, ...]) -> list[str]:
    if not template:
        return []
    unknown = sorted(
        {
            match.group(1)
            for match in _PLACEHOLDER_RE.finditer(template)
            if match.group(1) not in allowed
        }
    )
    if unknown:
        raise ValueError(
            "Неизвестные подстановки: "
            + ", ".join("{" + name + "}" for name in unknown)
            + ". Доступны: "
            + ", ".join("{" + name + "}" for name in allowed)
        )
    rest = _PLACEHOLDER_RE.sub("", template)
    if "{" in rest or "}" in rest:
        raise ValueError("Проверьте фигурные скобки в шаблоне")
    return [match.group(1) for match in _PLACEHOLDER_RE.finditer(template)]


def validate_name_template(template: str) -> str:
    text = str(template or "").strip()
    if not text:
        return ""
    if "/" in text or "\\" in text:
        raise ValueError(
            "В шаблоне имени сета нельзя использовать / или \\ — "
            "для папок используйте шаблон пути"
        )
    _valid_placeholders(text, NAME_FIELDS)
    return text


def validate_path_template(template: str) -> str:
    text = str(template or "").strip()
    if not text:
        return "{name}"
    _valid_placeholders(text, PATH_FIELDS)
    return text


def _format_raw(template: str, tokens: dict[str, str]) -> str:
    return _PLACEHOLDER_RE.sub(
        lambda match: str(tokens.get(match.group(1), "") or ""), template
    )


def _slug_segment(text: str, max_len: int = 48) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    normalized = unicodedata.normalize(
        "NFKD", transliterate(value)
    ).encode("ascii", "ignore").decode("ascii").lower()
    if not re.search(r"[a-z0-9]", normalized):
        return ""
    return slugify(value, max(4, int(max_len)))


def _code(value: str | None) -> str:
    text = str(value or "").strip().lower()
    if text in ("", "unknown", "none", "—"):
        return ""
    return text


def _label_token(value: str | None) -> str:
    text = str(value or "").strip()
    if text in ("", "—", "unknown"):
        return ""
    return _slug_segment(text, 40)


def build_set_tokens(
    photo_set,
    photos: list,
    *,
    base: str = "",
    today: date | None = None,
) -> dict[str, str]:
    medoid = getattr(photo_set, "medoid", -1)
    photo = photos[medoid] if 0 <= medoid < len(photos) else None
    theme = _code(getattr(photo_set, "theme", ""))
    theme_short = _THEME_SHORT.get(theme, "")
    style = _code(getattr(photo_set, "style", ""))
    action = _code(getattr(photo_set, "action", ""))
    detail = _code(getattr(photo_set, "detail", ""))
    if not detail and photo is not None:
        detail = _code(getattr(photo, "action_detail", ""))
    view = _code(getattr(photo_set, "view", ""))
    if not view and photo is not None:
        view = _code(getattr(photo, "view", ""))
    detail_label = str(getattr(photo_set, "detail_label", "") or "")
    if detail_label in ("", "—") and photo is not None:
        detail_label = str(getattr(photo, "action_detail_label", "") or "")
    view_label = str(getattr(photo_set, "view_label", "") or "")
    if view_label in ("", "—") and photo is not None:
        view_label = str(getattr(photo, "view_label", "") or "")
    return {
        "base": base,
        "name": str(getattr(photo_set, "name", "") or ""),
        "theme": theme_short or theme,
        "theme_label": _label_token(getattr(photo_set, "theme_label", "")),
        "style": style,
        "style_label": _label_token(getattr(photo_set, "style_label", "")),
        "action": action,
        "action_label": _label_token(getattr(photo_set, "action_label", "")),
        "detail": detail,
        "detail_label": _label_token(detail_label),
        "view": view,
        "view_label": _label_token(view_label),
        "color": str(getattr(photo_set, "clothing_color", "") or ""),
        "color_label": _label_token(
            getattr(photo_set, "clothing_color_label", "")
        ),
        "text": "text" if bool(getattr(photo_set, "has_text", False)) else "",
        "nsfw": "nsfw" if bool(getattr(photo_set, "nsfw", False)) else "",
        "count": str(int(getattr(photo_set, "size", 0) or 0)),
        "date": (today or date.today()).isoformat(),
    }


def render_name_template(
    template: str, tokens: dict[str, str], max_len: int
) -> str:
    clean = validate_name_template(template)
    if not clean:
        return ""
    raw = _format_raw(clean, tokens).strip()
    if not raw:
        return ""
    return slugify(raw, max(4, int(max_len)))


def split_path_segments(template: str) -> list[str]:
    valid = validate_path_template(template)
    return [part for part in re.split(r"[\\/]+", valid) if part.strip()]


def render_path_segments(
    template: str, tokens: dict[str, str], max_len: int = 48
) -> list[str]:
    segments: list[str] = []
    for raw_segment in split_path_segments(template):
        text = _format_raw(raw_segment, tokens)
        segment = _slug_segment(text, max_len)
        if segment:
            segments.append(segment)
    if not segments:
        fallback = _slug_segment(tokens.get("name", "") or "set", max_len)
        segments = [fallback or "set"]
    return segments


def render_set_path(
    template: str,
    photo_set,
    photos: list,
    max_len: int = 48,
    *,
    today: date | None = None,
) -> list[str]:
    tokens = build_set_tokens(photo_set, photos, today=today)
    return render_path_segments(template, tokens, max_len=max_len)


def render_preview(
    template: str, tokens: dict[str, str], *, is_path: bool, max_len: int = 48
) -> str:
    if is_path:
        return "/".join(render_path_segments(template, tokens, max_len=max_len))
    return render_name_template(template, tokens, max_len=max_len)


def path_to_parts(folder: Path, path: Path) -> str:
    try:
        return str(path.relative_to(folder)).replace("\\", "/")
    except ValueError:
        return path.name
