from __future__ import annotations

import logging
from collections import Counter

import numpy as np

from .config import CACHE_DIR

log = logging.getLogger(__name__)

COLOR_CLASSES: tuple[tuple[str, str], ...] = (
    ("black", "чёрный"),
    ("white", "белый"),
    ("gray", "серый"),
    ("beige", "бежевый"),
    ("brown", "коричневый"),
    ("red", "красный"),
    ("pink", "розовый"),
    ("orange", "оранжевый"),
    ("yellow", "жёлтый"),
    ("green", "зелёный"),
    ("blue", "синий"),
    ("purple", "фиолетовый"),
    ("denim", "джинсовый"),
    ("multicolor", "разноцветный"),
)
COLOR_IDS: tuple[str, ...] = tuple(code for code, _ in COLOR_CLASSES) + (
    "unknown",
)
COLOR_LABELS: dict[str, str] = {
    **{code: label for code, label in COLOR_CLASSES},
    "unknown": "—",
}
_COLOR_WORDS = {
    "black": "black",
    "white": "white",
    "gray": "gray",
    "beige": "beige or cream",
    "brown": "brown",
    "red": "red",
    "pink": "pink",
    "orange": "orange",
    "yellow": "yellow",
    "green": "green",
    "blue": "blue",
    "purple": "purple",
    "denim": "blue denim",
    "multicolor": "colorful patterned",
}

UPPER_TEMPLATES = (
    "a photo of a person wearing a {color} top or shirt",
    "a person in a {color} blouse, t-shirt or crop top",
    "a person wearing a {color} sweater, hoodie or jacket",
    "a person in a {color} dress",
)
LOWER_TEMPLATES = (
    "a photo of a person wearing {color} pants or shorts",
    "a person in a {color} skirt or trousers",
    "a person wearing {color} jeans or leggings",
    "a person in {color} shorts",
)
UNKNOWN_PROMPTS = (
    "bare skin without any clothing or fabric",
    "a close up of a face, hair or bare body",
    "a photo with no person or no visible clothing",
    "a black and white photograph",
    "a person whose clothing color is not visible",
    "a landscape or object without people",
)

CLOTHING_CACHE_PATH = CACHE_DIR / "clothing_colors_v1.npz"
CLOTHING_CACHE_VERSION = 7
MIN_COLOR_CONFIDENCE = 0.24
MIN_COLOR_MARGIN = 0.035


# Share of garment pixels one colour needs before it names the garment.
PIXEL_COLOR_SHARE = 0.60
# A clearly dominant colour outweighs a pattern hint.
PATTERN_MAX_SHARE = 0.75


def resolve_pixel_color(shares, code: str, confidence: float, patterned: bool) -> tuple[str, float]:
    """Цвет вещи по её пикселям; SigLIP решает только узор, джинсу и спорные случаи."""
    if not shares:
        return ("" if code == "unknown" else code), float(confidence)
    ranked = sorted(shares.items(), key=lambda item: -float(item[1]))
    top, share = ranked[0][0], float(ranked[0][1])
    if (patterned or code == "multicolor") and share < PATTERN_MAX_SHARE:
        return "multicolor", max(0.6, float(confidence) if code == "multicolor" else 0.0)
    if share >= PIXEL_COLOR_SHARE:
        if code == "denim" and top in ("blue", "gray"):
            return "denim", share
        return top, share
    if code in [name for name, _ in ranked[:2]]:
        return code, min(float(confidence), 0.5)
    return "", 0.0


def combine_clothing_colors(upper: str, lower: str) -> tuple[str, str]:
    """Объединить цвет верха и низа в код сета и подпись для интерфейса."""
    upper = str(upper or "").strip().lower()
    lower = str(lower or "").strip().lower()
    if upper and upper not in COLOR_LABELS:
        upper = ""
    if lower and lower not in COLOR_LABELS:
        lower = ""
    if upper == "unknown":
        upper = ""
    if lower == "unknown":
        lower = ""
    upper_label = COLOR_LABELS.get(upper, "—") if upper else ""
    lower_label = COLOR_LABELS.get(lower, "—") if lower else ""
    if upper and lower:
        code = upper if upper == lower else f"{upper}_{lower}"
        if upper == lower:
            return code, upper_label
        return code, f"{upper_label} верх · {lower_label} низ"
    if upper:
        return upper, f"{upper_label} (верх)"
    if lower:
        return lower, f"{lower_label} (низ)"
    return "", "—"


def color_label_for_code(code: str) -> str:
    code = str(code or "")
    if not code:
        return "—"
    if code in COLOR_LABELS:
        return COLOR_LABELS[code]
    parts = code.split("_")
    if len(parts) == 2 and all(part in COLOR_LABELS for part in parts):
        return (
            f"{COLOR_LABELS[parts[0]]} верх · "
            f"{COLOR_LABELS[parts[1]]} низ"
        )
    return code


def _build_prompts(templates) -> tuple[list[str], list[int]]:
    prompts: list[str] = []
    owners: list[int] = []
    for class_index, (code, _label) in enumerate(COLOR_CLASSES):
        word = _COLOR_WORDS.get(code, code)
        for template in templates:
            prompts.append(template.format(color=word))
            owners.append(class_index)
    for prompt in UNKNOWN_PROMPTS:
        prompts.append(prompt)
        owners.append(len(COLOR_CLASSES))
    return prompts, owners


class ClothingColorClassifier:
    """Zero-shot цвет одежды (верх/низ) через SigLIP/CLIP эмбеддинги."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.upper: np.ndarray | None = None
        self.lower: np.ndarray | None = None
        self.signature = ""
        self.scale = float(getattr(embedder, "similarity_scale", 100.0))

    def ensure(self) -> None:
        if self.upper is not None and self.lower is not None:
            return
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        signature = f"clothing-v{CLOTHING_CACHE_VERSION}|{model_tag}"
        dim = int(getattr(self.embedder, "dim", 512))
        expected = (len(COLOR_IDS), dim)
        try:
            with np.load(CLOTHING_CACHE_PATH, allow_pickle=False) as data:
                upper = np.asarray(data["upper"], dtype=np.float32)
                lower = np.asarray(data["lower"], dtype=np.float32)
                stored = str(np.asarray(data["sig"]).item())
            if (
                upper.shape == expected
                and lower.shape == expected
                and stored == signature
            ):
                self.upper = upper
                self.lower = lower
                self.signature = signature
                return
        except (OSError, ValueError, KeyError):
            pass
        upper_prompts, upper_owners = _build_prompts(UPPER_TEMPLATES)
        lower_prompts, lower_owners = _build_prompts(LOWER_TEMPLATES)
        raw = np.asarray(
            self.embedder.text_embeddings(upper_prompts + lower_prompts),
            dtype=np.float32,
        )
        split = len(upper_prompts)
        upper_raw = raw[:split]
        lower_raw = raw[split:]

        def centroids(vectors, owners):
            out = np.zeros(expected, dtype=np.float32)
            owner_arr = np.asarray(owners, dtype=int)
            for class_index in range(len(COLOR_IDS)):
                part = vectors[owner_arr == class_index]
                if not len(part):
                    continue
                mean = part.mean(axis=0)
                norm = float(np.linalg.norm(mean)) or 1.0
                out[class_index] = (mean / norm).astype(np.float32)
            return out

        self.upper = centroids(upper_raw, upper_owners)
        self.lower = centroids(lower_raw, lower_owners)
        self.signature = signature
        try:
            CLOTHING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                CLOTHING_CACHE_PATH,
                upper=self.upper,
                lower=self.lower,
                sig=np.array(signature),
            )
        except OSError:
            log.exception("Не удалось сохранить кэш цветов одежды")
        log.info("Классификатор цвета одежды готов (%s)", signature)

    def classify(
        self, photo, *, theme: str | None = None, people_count: int | None = None
    ) -> dict:
        empty = {
            "clothing_upper": "",
            "clothing_lower": "",
            "clothing_color": "",
            "clothing_color_label": "—",
            "clothing_confidence": 0.0,
        }
        theme_value = (
            str(getattr(photo, "theme", "") or "")
            if theme is None
            else str(theme or "")
        )
        style_value = str(getattr(photo, "style", "") or "")
        if theme_value == "no_people" and photo.content_embedding is None:
            return empty
        if (
            people_count is not None
            and photo.content_embedding is None
            and int(people_count) <= 0
            and style_value not in ("anime", "cartoon", "cgi")
        ):
            return empty
        try:
            self.ensure()
            if self.upper is None or self.lower is None:
                return empty
            from .style import classify_label_vectors, clip_vectors_for_photo

            vectors = clip_vectors_for_photo(photo)
            if vectors is None or vectors.size == 0:
                return empty
            upper_code, upper_conf, _upper_probs = classify_label_vectors(
                photo.upper_embedding.reshape(1,-1) if photo.upper_embedding is not None else vectors,
                self.upper,
                COLOR_IDS,
                MIN_COLOR_CONFIDENCE,
                MIN_COLOR_MARGIN,
                scale=self.scale,
            )
            lower_code, lower_conf, _lower_probs = classify_label_vectors(
                photo.lower_embedding.reshape(1,-1) if photo.lower_embedding is not None else vectors,
                self.lower,
                COLOR_IDS,
                MIN_COLOR_CONFIDENCE,
                MIN_COLOR_MARGIN,
                scale=self.scale,
            )
            upper = "" if upper_code == "unknown" else upper_code
            lower = "" if lower_code == "unknown" else lower_code
            patterns = getattr(photo, "patterned_regions", [])
            pixels = getattr(photo, "garment_colors", [])
            if len(pixels) == 2:
                flags = list(patterns) + [False, False]
                upper, upper_conf = resolve_pixel_color(pixels[0], upper_code, upper_conf, flags[0])
                lower, lower_conf = resolve_pixel_color(pixels[1], lower_code, lower_conf, flags[1])
            elif len(patterns)>=2:
                if patterns[0]:upper="multicolor";upper_conf=max(upper_conf,.6)
                if patterns[1]:lower="multicolor";lower_conf=max(lower_conf,.6)
            if len(patterns)>=3 and patterns[2]:
                multi=COLOR_IDS.index("multicolor")
                if _upper_probs[multi] >= .35 * max(_upper_probs):upper="multicolor"
                if _lower_probs[multi] >= .35 * max(_lower_probs):lower="multicolor"
            masks=getattr(photo,'garment_confidences',[])
            if len(masks)==2:
                upper_conf*=masks[0];lower_conf*=masks[1]
                if masks[0]<.55:upper="";upper_conf=0.
                if masks[1]<.55:lower="";lower_conf=0.
            code, label = combine_clothing_colors(upper, lower)
            return {
                "clothing_upper": upper,
                "clothing_lower": lower,
                "clothing_color": code,
                "clothing_upper_confidence": round(float(upper_conf),4),
                "clothing_lower_confidence": round(float(lower_conf),4),
                "clothing_color_label": label,
                "clothing_confidence": round(
                    float(max(upper_conf, lower_conf)), 4
                ),
            }
        except Exception:
            log.exception("Не удалось определить цвет одежды для %s", photo.path.name)
            return empty


def set_color_fields_from_photos(photo_set, photos) -> None:
    """Проставить сету общий цвет одежды или «смешано»."""
    codes = Counter(
        str(getattr(photos[index], "clothing_color", "") or "")
        for index in photo_set.members
        if str(getattr(photos[index], "clothing_color", "") or "")
    )
    if not codes:
        photo_set.clothing_color = ""
        photo_set.clothing_color_label = "—"
        return
    if len(codes) == 1:
        code = next(iter(codes))
        photo_set.clothing_color = code
        labels = Counter(
            str(getattr(photos[index], "clothing_color_label", "") or "")
            for index in photo_set.members
            if str(getattr(photos[index], "clothing_color", "") or "") == code
        )
        label = labels.most_common(1)[0][0] if labels else ""
        photo_set.clothing_color_label = label or color_label_for_code(code)
        return
    photo_set.clothing_color = ""
    photo_set.clothing_color_label = "смешано"
