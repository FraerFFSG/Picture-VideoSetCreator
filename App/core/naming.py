from __future__ import annotations

import re
import unicodedata

# Слова окружения в порядке приоритета: чем раньше, тем важнее для названия сета.
SCENE_LABELS: list[str] = [
    "studio", "park", "beach", "forest", "garden", "field", "street",
    "cafe", "restaurant", "office", "kitchen", "bedroom", "bathroom",
    "balcony", "rooftop", "bridge", "river", "lake", "sea", "ocean",
    "mountain", "desert", "snow", "road", "alley", "city", "village",
    "church", "museum", "library", "gym", "pool", "hotel", "station",
    "airport", "market", "shop", "mall", "stage", "room", "loft",
    "terrace", "yard", "courtyard", "pier", "dock", "harbor", "square",
    "wall", "stairs", "bench", "window", "door", "table", "sofa",
    "tree", "grass", "flowers", "sand", "water", "sky", "wood",
    "path", "fence", "stones", "steps", "garage", "warehouse",
    "theater", "cinema", "club", "classroom", "parking", "subway",
    "train", "boat", "yacht", "plane", "bus", "car", "vintage",
    "sunset", "sunrise", "night", "evening", "indoor", "outdoor",
    "white", "black", "red", "blue", "green", "grey", "gray",
    "wooden", "brick", "concrete", "marble", "neon", "golden",
]

_SCENE_INDEX = {word: i for i, word in enumerate(SCENE_LABELS)}

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "in", "on", "at",
    "of", "to", "from", "with", "by", "for", "and", "or", "is", "are",
    "was", "were", "be", "being", "been", "has", "have", "had", "do",
    "does", "did", "not", "no", "very", "too", "also", "as", "it", "its",
    "his", "her", "their", "my", "your", "our", "there", "here", "image",
    "photo", "photograph", "picture", "shot", "view", "scene", "background",
    "foreground", "front", "behind", "near", "next", "over", "under",
    "above", "below", "close", "full", "body", "portrait", "standing",
    "sitting", "lying", "walking", "looking", "holding", "wearing",
    "dressed", "person", "woman", "man", "girl", "boy", "people", "crowd",
    "young", "old", "some", "several", "two", "three", "one", "many",
    "large", "small", "big", "little", "bright", "dark", "light", "color",
    "colors", "colour", "visible", "appears", "seems", "while", "during",
    "which", "who", "where", "when", "into", "onto", "through", "around",
    "across", "along", "between", "against", "inside", "outside", "up",
    "down", "out", "off", "than", "then", "just", "only", "other",
    "another", "same", "different", "part", "side", "area", "place",
}

_CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}

_RESERVED = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}

_WORD_RE = re.compile(r"[a-zA-Z]+")


def transliterate(text: str) -> str:
    out = []
    for ch in text.lower():
        if ch in _CYRILLIC:
            out.append(_CYRILLIC[ch])
        else:
            out.append(ch)
    return "".join(out)


def slugify(text: str, max_len: int = 15) -> str:
    text = transliterate(text)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text:
        text = "set"
    if len(text) > max_len:
        cut = text[:max_len]
        if "_" in cut:
            head = cut.rsplit("_", 1)[0]
            cut = head if len(head) >= 4 else cut
        text = cut.rstrip("_")
    if text in _RESERVED:
        text = f"{text}_set"[:max_len]
    return text or "set"


def caption_keywords(caption: str) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(caption or "")]
    seen: set[str] = set()
    found: list[str] = []
    for word in words:
        if word in seen or word in STOPWORDS or len(word) < 3:
            continue
        canonical = word
        if canonical not in _SCENE_INDEX:
            for suffix in ("s", "es"):
                if canonical.endswith(suffix) and canonical[: -len(suffix)] in _SCENE_INDEX:
                    canonical = canonical[: -len(suffix)]
                    break
        if canonical in _SCENE_INDEX and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
    found.sort(key=lambda w: _SCENE_INDEX[w])
    return found


_MODIFIERS = {
    "sunset", "sunrise", "night", "evening", "indoor", "outdoor",
    "white", "black", "red", "blue", "green", "grey", "gray",
    "wooden", "brick", "concrete", "marble", "neon", "golden", "vintage",
}


def build_name(keywords: list[str], max_len: int = 15) -> str | None:
    """Собирает имя из места и уточнения: park_bench, studio_white."""
    if not keywords:
        return None

    modifiers = [w for w in keywords if w in _MODIFIERS]
    places = [w for w in keywords if w not in _MODIFIERS]

    candidates: list[str] = []
    if places:
        if len(places) > 1:
            candidates.append(f"{places[0]}_{places[1]}")
        if modifiers:
            candidates.append(f"{places[0]}_{modifiers[0]}")
        candidates.append(places[0])
    if modifiers:
        if len(modifiers) > 1:
            candidates.append("_".join(modifiers[:2]))
        candidates.append(modifiers[0])

    for candidate in candidates:
        if len(candidate) <= max_len:
            return candidate
    return slugify(candidates[0], max_len)[:max_len]


def unique_name(base: str, used: set[str], max_len: int = 15) -> str:
    if base not in used:
        used.add(base)
        return base
    for i in range(2, 100):
        suffix = f"_{i}"
        stem = base[: max(1, max_len - len(suffix))].rstrip("_")
        candidate = f"{stem}{suffix}"
        if candidate not in used:
            used.add(candidate)
            return candidate
    fallback = f"set_{len(used)}"
    used.add(fallback)
    return fallback
