from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

from .config import NAME_WORDS_PATH

log = logging.getLogger(__name__)

# Начальный список исключаемых слов для поиска по именам файлов.
# Слова можно менять в интерфейсе: Настройки → «Имена файлов».
_ARTICLES_EN = ["a", "an", "the"]

_PRONOUNS_EN = [
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "yourselves", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "we", "us", "our", "ours",
    "ourselves", "they", "them", "their", "theirs", "themselves", "this",
    "that", "these", "those", "who", "whom", "whose", "which", "what",
    "someone", "somebody", "something", "anyone", "anybody", "anything",
    "everyone", "everybody", "everything", "nobody", "nothing", "one",
]

_FUNCTION_EN = [
    "and", "or", "but", "if", "in", "on", "at", "to", "of", "for", "with",
    "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "am", "do", "does", "did", "have", "has", "had", "not", "no", "so",
    "up", "out", "off", "over", "under", "again", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "only", "own", "same",
    "than", "too", "very", "can", "will", "just", "should", "now", "into",
    "about", "after", "before", "between", "through", "during", "above",
    "below", "against", "around", "because", "while", "until", "without",
    "within", "also", "ever", "never", "still", "even",
]

_PRONOUNS_RU = [
    "я", "меня", "мне", "мной", "мы", "нас", "нам", "нами", "ты", "тебя",
    "тебе", "тобой", "вы", "вас", "вам", "вами", "он", "его", "ему", "им",
    "нем", "она", "ее", "ей", "ней", "оно", "они", "их", "них", "ими",
    "себя", "себе", "собой", "мой", "моя", "мое", "мои", "твой", "твоя",
    "твое", "твои", "наш", "наша", "наше", "наши", "ваш", "ваша", "ваше",
    "ваши", "свой", "своя", "свое", "свои", "этот", "эта", "это", "эти",
    "тот", "та", "то", "те", "такой", "такая", "такое", "такие", "который",
    "которая", "которое", "которые", "кто", "что", "кого", "чего", "кому",
    "чему", "кем", "чем", "где", "куда", "откуда", "когда", "как", "почему",
    "зачем", "сколько", "весь", "вся", "все", "всех", "сам", "сама", "само",
    "сами",
]

_FUNCTION_RU = [
    "и", "а", "но", "да", "или", "либо", "ни", "не", "же", "бы", "ли",
    "ведь", "вот", "вон", "только", "даже", "также", "тоже", "уже", "еще",
    "почти", "именно", "просто", "прямо", "совсем", "очень", "можно",
    "нельзя", "надо", "нужно", "был", "была", "было", "были", "быть",
    "есть", "буду", "будешь", "будет", "будем", "будете", "будут", "в",
    "во", "на", "над", "под", "за", "к", "ко", "с", "со", "от", "о", "об",
    "обо", "по", "до", "из", "изо", "у", "около", "для", "без", "через",
    "между", "перед", "после", "при", "про", "вдоль", "вокруг", "возле",
    "кроме", "среди", "ради", "сквозь", "согласно", "благодаря", "если",
    "чтобы", "чтоб", "будто", "потому", "поэтому", "зачем", "разве", "хоть",
    "пусть", "если", "чем", "тем", "тут", "там", "туда", "сюда", "здесь",
]

# Типовые технические/служебные слова в именах файлов (IMG, final, part…).
_TECHNICAL_EN = [
    "img", "image", "images", "photo", "photos", "pic", "pics", "picture",
    "pictures", "video", "videos", "vid", "vids", "mov", "movie", "movies",
    "clip", "clips", "file", "files", "dsc", "dscf", "dscn", "dcim", "pxl",
    "imag", "imagen", "camera", "cam", "roll", "screen", "screenshot",
    "screenshots", "screencast", "recording", "record", "rec", "untitled",
    "document", "default", "output", "render", "gallery", "whatsapp",
    "telegram", "instagram", "facebook", "tiktok", "youtube", "snapchat",
    "mmexport", "wx", "tmp", "temp", "test", "sample", "new", "copy",
    "final", "edit", "edited", "export", "exported", "download",
    "downloaded", "part", "parts", "set", "sets", "series", "episode",
    "season", "vol", "volume", "num", "number", "first", "second", "last",
    "best", "full", "raw", "original", "orig", "backup", "version", "ver",
    "revision", "rev", "preview",
]

_TECHNICAL_RU = [
    "фото", "фотография", "фотографии", "видео", "видос", "ролик", "клип",
    "запись", "снимок", "снимки", "изображение", "картинка", "картинки",
    "рисунок", "файл", "файлы", "новое", "новый", "новая", "копия",
    "итог", "итоговое", "финал", "финальное", "экспорт", "скачано",
    "скачанное", "загрузка", "сохранено", "документ", "камера", "скриншот",
    "скрин", "экран", "часть", "части", "сет", "сеты", "серия", "серии",
    "выпуск", "сезон", "том", "номер", "оригинал", "версия", "черновик",
    "тест", "пример", "временное", "без", "для", "или",
]

_CATEGORY_GROUPS = [
    ("артикль", _ARTICLES_EN),
    ("местоимение", _PRONOUNS_EN),
    ("местоимение", _PRONOUNS_RU),
    ("предлог/союз/частица", _FUNCTION_EN),
    ("предлог/союз/частица", _FUNCTION_RU),
    ("служебное слово", _TECHNICAL_EN),
    ("служебное слово", _TECHNICAL_RU),
]


def _normalize_word(value: str) -> str:
    return str(value).strip().lower().replace("ё", "е")


def _build_defaults() -> list[dict]:
    seen: set[str] = set()
    items: list[dict] = []
    for category, words in _CATEGORY_GROUPS:
        for raw in words:
            word = _normalize_word(raw)
            if not word or word in seen:
                continue
            seen.add(word)
            items.append({"word": word, "category": category})
    return items


DEFAULT_NAME_WORDS: list[dict] = _build_defaults()
DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    item["word"] for item in DEFAULT_NAME_WORDS
)


def default_name_words() -> list[dict]:
    return copy.deepcopy(DEFAULT_NAME_WORDS)


def validate_name_words(items) -> list[dict]:
    """Проверяет и нормализует список исключаемых слов. Бросает ValueError."""
    if not isinstance(items, list):
        raise ValueError("Список слов должен быть таблицей.")
    cleaned: list[dict] = []
    seen: set[str] = set()
    for row, raw in enumerate(items, 1):
        if not isinstance(raw, dict):
            raw = {"word": raw, "category": ""}
        word = _normalize_word(raw.get("word", ""))
        if not word:
            raise ValueError(f"Строка {row}: укажите слово.")
        if any(ch.isspace() for ch in word):
            raise ValueError(
                f"Строка {row}: «{word}» — слово должно быть без пробелов "
                "(каждое слово отдельной строкой)."
            )
        if len(word) > 40:
            raise ValueError(f"Строка {row}: слово «{word}» слишком длинное.")
        if word in seen:
            raise ValueError(f"Строка {row}: слово «{word}» повторяется.")
        seen.add(word)
        category = str(raw.get("category", "")).strip() or "своё"
        cleaned.append({"word": word, "category": category})
    return cleaned


class NameWordsCatalog:
    """Редактируемый список исключаемых слов (Config/name_words.json)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else NAME_WORDS_PATH
        self.items: list[dict] = []
        self.words: frozenset[str] = frozenset()
        self._load()

    def _load(self) -> None:
        source = "defaults"
        items: list[dict] | None = None
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data = data.get("words")
                items = validate_name_words(data)
                source = "file"
            except (OSError, ValueError) as exc:
                log.warning(
                    "Не удалось прочитать %s (%s) — используются слова по умолчанию",
                    self.path,
                    exc,
                )
        if items is None:
            items = default_name_words()
            if not self.path.exists():
                try:
                    self._write(items)
                    source = "created"
                except OSError:
                    log.exception("Не удалось создать %s", self.path)
        self._set_items(items)
        log.info(
            "Слова в именах файлов: %d исключений (источник: %s)",
            len(self.words),
            source,
        )

    def _write(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps({"words": items}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def _set_items(self, items: list[dict]) -> None:
        self.items = copy.deepcopy(items)
        self.words = frozenset(item["word"] for item in self.items)

    def save(self, items: list[dict]) -> list[dict]:
        cleaned = validate_name_words(items)
        self._write(cleaned)
        self._set_items(cleaned)
        log.info("Список исключаемых слов сохранён: %d", len(self.words))
        return cleaned


_CATALOG: NameWordsCatalog | None = None


def get_name_words() -> NameWordsCatalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = NameWordsCatalog()
    return _CATALOG


def reload_name_words() -> NameWordsCatalog:
    global _CATALOG
    _CATALOG = NameWordsCatalog()
    return _CATALOG
