from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .action import get_action_catalog
from .cluster import compute_medoid
from .models import Photo, PhotoSet
from .name_words import DEFAULT_STOPWORDS, get_name_words
from .style import STYLE_LABELS, STYLE_SUFFIX

# Значения по умолчанию для совместимости; рабочий список берётся из
# редактируемого каталога Config/name_words.json (Настройки → «Имена файлов»).
STOPWORDS = set(DEFAULT_STOPWORDS)

_VOWELS = set("aeiouyаеёиоуыэюя")
_WORD_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)
_CAMEL_RE = re.compile(r"(?<=[a-zа-яё])(?=[A-ZА-ЯЁ])")
_TOKEN_MIN = 3
_TOKEN_MAX = 24


def _looks_like_word(token: str, stopwords) -> bool:
    if not (_TOKEN_MIN <= len(token) <= _TOKEN_MAX):
        return False
    if token in stopwords or token.isdigit():
        return False
    vowels = sum(1 for ch in token if ch in _VOWELS)
    if vowels == 0:
        return False
    # Наборы гласных/согласных из случайных строк вроде «ueo» или «xqzs».
    if len(token) <= 3 and vowels == len(token):
        return False
    if vowels / len(token) > 0.8:
        return False
    # Длинные случайные последовательности согласных.
    run = 0
    for ch in token:
        if ch in _VOWELS:
            run = 0
        else:
            run += 1
            if run >= 5:
                return False
    return True


def _looks_random_stem(stem: str) -> bool:
    """Длинная строка из букв и цифр с частым чередованием — не название."""
    compact = re.sub(r"[\W_]+", "", stem.lower())
    if len(compact) < 12:
        return False
    digits = sum(1 for ch in compact if ch.isdigit())
    letters = sum(1 for ch in compact if ch.isalpha())
    if digits < 4 or letters < 6:
        return False
    transitions = sum(
        1
        for left, right in zip(compact, compact[1:])
        if left.isdigit() != right.isdigit()
    )
    return transitions >= 4 and digits / len(compact) >= 0.15


def _required_min_size(
    indices: list[int],
    photos: list[Photo],
    min_photo: int,
    min_video: int | None,
) -> int:
    """Порог для группы: видеогруппы — свой минимум, фото — свой."""
    video_min = min_photo if min_video is None else int(min_video)
    if indices and any(photos[index].is_video for index in indices):
        return video_min
    return int(min_photo)


def filename_tokens(
    filename: str, stopwords: set[str] | frozenset[str] | None = None
) -> set[str]:
    """Значимые слова из имени файла (без расширения, регистра и номеров).

    Примеры:
      dance1.mp4, DANCE_02.mov      -> {"dance"}
      clip (author).mp4             -> {"author"}
      IMG_0952.jpg                  -> {}
      0gnh67ueo46qxs4eddpq4.mp4     -> {}
    """
    if stopwords is None:
        stopwords = get_name_words().words
    stem = Path(filename).stem
    stem = unicodedata.normalize("NFKC", stem)
    if _looks_random_stem(stem):
        return set()
    stem = _CAMEL_RE.sub(" ", stem)
    tokens: set[str] = set()
    for piece in _WORD_RE.findall(stem):
        if piece.isdigit():
            continue
        token = piece.lower().replace("ё", "е")
        if _looks_like_word(token, stopwords):
            tokens.add(token)
    return tokens


def find_name_groups(
    photos: list[Photo],
    min_size: int,
    min_video_size: int | None = None,
) -> list[tuple[str, list[int]]]:
    """Ищет повторяющиеся слова в именах файлов и делит файлы на группы.

    Более специфичные слова (реже встречаются) получают приоритет: например,
    если слово-автор есть у всех 20 файлов, а «dance» — у 10 из них, сначала
    выделится группа dance, а оставшиеся файлы автора — во вторую группу.
    Каждый файл попадает не более чем в одну группу.
    """
    stopwords = get_name_words().words
    token_files: dict[str, list[int]] = defaultdict(list)
    for index, photo in enumerate(photos):
        for token in filename_tokens(photo.path.name, stopwords):
            token_files[token].append(index)

    candidates = [
        (token, indices)
        for token, indices in token_files.items()
        if len(indices)
        >= _required_min_size(indices, photos, min_size, min_video_size)
    ]
    candidates.sort(key=lambda item: (len(item[1]), -len(item[0]), item[0]))

    assigned: set[int] = set()
    groups: list[tuple[str, list[int]]] = []
    for token, indices in candidates:
        remaining = [index for index in indices if index not in assigned]
        if len(remaining) >= _required_min_size(
            remaining, photos, min_size, min_video_size
        ):
            groups.append((token, remaining))
            assigned.update(remaining)
    return groups


def name_sets_for_photos(
    photos: list[Photo],
    embeddings,
    min_size: int,
    min_video_size: int | None = None,
) -> tuple[list[PhotoSet], set[int]]:
    """Строит сеты по повторяющимся словам в именах файлов.

    Внутри именной группы стиль остаётся жёсткой границей: живое и аниме
    не смешиваются. Слишком маленькие после разделения группы возвращаются
    в обычную кластеризацию по фону.
    """
    catalog = get_action_catalog()
    groups = find_name_groups(photos, min_size, min_video_size)
    result: list[PhotoSet] = []
    assigned: set[int] = set()

    for token, indices in groups:
        by_key: dict[tuple[str, bool], list[int]] = {}
        for index in indices:
            style = photos[index].style or "unknown"
            nsfw = bool(getattr(photos[index], "nsfw", False))
            by_key.setdefault((style, nsfw), []).append(index)

        for (style, nsfw), group in sorted(
            by_key.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            if len(group) < _required_min_size(
                group, photos, min_size, min_video_size
            ):
                continue
            group.sort()
            hint = token
            suffix = STYLE_SUFFIX.get(style, "")
            if style not in ("live", "unknown") and suffix:
                hint = f"{token}_{suffix}"

            actions = Counter(
                photos[index].action or "unknown"
                for index in group
                if photos[index].is_video
                and (photos[index].action or "unknown") != "unknown"
            )
            action = actions.most_common(1)[0][0] if len(actions) == 1 else "unknown"
            nsfw_score = max(
                float(getattr(photos[index], "nsfw_score", 0.0))
                for index in group
            )
            result.append(
                PhotoSet(
                    members=group,
                    medoid=compute_medoid(group, embeddings),
                    theme="unknown",
                    theme_label="—",
                    style=style,
                    style_label=STYLE_LABELS.get(style, "—"),
                    action=action,
                    action_label=catalog.label(action),
                    nsfw=nsfw,
                    nsfw_score=nsfw_score,
                    name_hint=hint,
                )
            )
            assigned.update(group)
    return result, assigned
