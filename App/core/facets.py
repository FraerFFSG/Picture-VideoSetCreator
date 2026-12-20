from __future__ import annotations

import copy
import json
import logging
import re
from pathlib import Path

from .config import FACETS_PATH

log = logging.getLogger(__name__)

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,23}$")

DEFAULT_DETAILS: dict[str, list[dict]] = {
    "sex": [
        {"id": "missionary", "label": "миссионерская", "nsfw": False},
        {"id": "cowgirl", "label": "сверху", "nsfw": False},
        {"id": "reverse_cowgirl", "label": "сверху спиной", "nsfw": False},
        {"id": "doggy", "label": "сзади (раком)", "nsfw": False},
        {"id": "spooning", "label": "на боку", "nsfw": False},
        {"id": "standing", "label": "стоя", "nsfw": False},
        {"id": "seated", "label": "сидя", "nsfw": False},
        {"id": "69", "label": "69", "nsfw": False},
    ],
    "dildo": [
        {"id": "vaginal", "label": "вагинально", "nsfw": False},
        {"id": "anal", "label": "анально", "nsfw": False},
        {"id": "oral", "label": "в рот", "nsfw": False},
    ],
    "masturbation": [
        {"id": "fingers", "label": "пальцами", "nsfw": False},
        {"id": "toy", "label": "игрушкой", "nsfw": False},
        {"id": "clitoral", "label": "клиторально", "nsfw": False},
        {"id": "vaginal", "label": "вагинально", "nsfw": False},
        {"id": "anal", "label": "анально", "nsfw": False},
    ],
    "oral": [
        {"id": "blowjob", "label": "минет", "nsfw": False},
        {"id": "cunnilingus", "label": "куннилингус", "nsfw": False},
        {"id": "69", "label": "69", "nsfw": False},
    ],
    "walk": [
        {"id": "casual", "label": "обычная", "nsfw": False},
        {"id": "nude", "label": "обнажённая (NSFW)", "nsfw": True},
    ],
}

DEFAULT_VIEWS: list[dict] = [
    {"id": "front", "label": "спереди"},
    {"id": "side", "label": "сбоку"},
    {"id": "back", "label": "сзади"},
    {"id": "top", "label": "сверху"},
    {"id": "bottom", "label": "снизу"},
    {"id": "pov", "label": "от первого лица (POV)"},
    {"id": "closeup", "label": "крупный план"},
    {"id": "fullbody", "label": "общий план"},
]


def default_facets() -> dict:
    return {
        "details": copy.deepcopy(DEFAULT_DETAILS),
        "views": copy.deepcopy(DEFAULT_VIEWS),
    }


def _normalize_detail(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("Неверный формат уточнения")
    action_id = str(raw.get("id", "")).strip()
    if not _ID_RE.match(action_id):
        raise ValueError(
            f"ID уточнения «{action_id}» должен состоять из латинских букв, "
            "цифр и подчёркиваний, до 24 символов"
        )
    label = str(raw.get("label", "")).strip()
    if not label:
        raise ValueError(f"Уточнение «{action_id}»: пустая подпись")
    return {
        "id": action_id,
        "label": label,
        "nsfw": bool(raw.get("nsfw", False)),
    }


def validate_facets(data) -> dict:
    if not isinstance(data, dict):
        raise ValueError("Файл facets.json должен содержать объект")
    raw_details = data.get("details")
    if not isinstance(raw_details, dict):
        raise ValueError("В facets.json нет объекта details")
    details: dict[str, list[dict]] = {}
    for action_id, items in raw_details.items():
        action_key = str(action_id).strip()
        if not isinstance(items, list):
            raise ValueError(f"Уточнения действия «{action_key}» должны быть списком")
        seen: set[str] = set()
        cleaned: list[dict] = []
        for raw in items:
            item = _normalize_detail(raw)
            if item["id"] in seen:
                raise ValueError(
                    f"Действие «{action_key}»: уточнение «{item['id']}» повторяется"
                )
            seen.add(item["id"])
            cleaned.append(item)
        details[action_key] = cleaned

    raw_views = data.get("views")
    if not isinstance(raw_views, list):
        raise ValueError("В facets.json нет списка views")
    views: list[dict] = []
    seen_views: set[str] = set()
    for raw in raw_views:
        item = _normalize_detail(raw)
        if item["id"] in seen_views:
            raise ValueError(f"Вид «{item['id']}» повторяется")
        seen_views.add(item["id"])
        views.append({"id": item["id"], "label": item["label"]})
    return {"details": details, "views": views}


class FacetCatalog:
    """Редактируемые условные списки уточнений и ракурсов (Config/facets.json)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else FACETS_PATH
        self.details: dict[str, list[dict]] = {}
        self.views: list[dict] = []
        self._load()

    def _load(self) -> None:
        data = None
        if self.path.exists():
            try:
                data = validate_facets(
                    json.loads(self.path.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError) as exc:
                log.warning(
                    "Не удалось прочитать %s (%s) — используются значения по умолчанию",
                    self.path,
                    exc,
                )
        if data is None:
            data = default_facets()
            if not self.path.exists():
                try:
                    self._write(data)
                except OSError:
                    log.exception("Не удалось создать %s", self.path)
        self.details = copy.deepcopy(data["details"])
        self.views = copy.deepcopy(data["views"])
        log.info(
            "Уточнения обучения: действий с уточнениями=%d, видов=%d (источник: %s)",
            len(self.details),
            len(self.views),
            self.path.name,
        )

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def save(self) -> None:
        self._write({"details": self.details, "views": self.views})

    def replace_all(
        self, details: dict[str, list[dict]], views: list[dict]
    ) -> None:
        """Заменить оба списка целиком (редактор в настройках)."""
        cleaned = validate_facets({"details": details, "views": views})
        self._write(cleaned)
        self.details = copy.deepcopy(cleaned["details"])
        self.views = copy.deepcopy(cleaned["views"])
        log.info(
            "Списки уточнений и видов сохранены: действий=%d, уточнений=%d, видов=%d",
            len(self.details),
            sum(len(items) for items in self.details.values()),
            len(self.views),
        )

    def details_for(self, action_id: str) -> list[dict]:
        return list(self.details.get(str(action_id or ""), []))

    def detail_info(self, action_id: str, detail_id: str) -> dict | None:
        for item in self.details_for(action_id):
            if item["id"] == detail_id:
                return item
        # Одинаковые ID (nude, anal и т. п.) могут встречаться у разных
        # действий — ищем подпись по всем действиям.
        for items in self.details.values():
            for item in items:
                if item["id"] == detail_id:
                    return item
        return None

    def detail_label(self, action_id: str, detail_id: str) -> str:
        if not detail_id or detail_id == "unknown":
            return "—"
        info = self.detail_info(action_id, detail_id)
        return info["label"] if info else detail_id

    def detail_is_nsfw(self, action_id: str, detail_id: str) -> bool:
        info = self.detail_info(action_id, detail_id)
        return bool(info.get("nsfw", False)) if info else False

    def add_detail(
        self,
        action_id: str,
        detail_id: str,
        label: str,
        nsfw: bool = False,
    ) -> dict:
        action_id = str(action_id).strip()
        detail_id = str(detail_id).strip().lower()
        if not action_id or action_id == "unknown":
            raise ValueError("Сначала выберите действие, к которому добавляется уточнение.")
        item = _normalize_detail(
            {"id": detail_id, "label": label, "nsfw": nsfw}
        )
        items = self.details.setdefault(action_id, [])
        if any(existing["id"] == item["id"] for existing in items):
            raise ValueError(
                f"У действия «{action_id}» уже есть уточнение «{item['id']}»."
            )
        items.append(item)
        self.save()
        log.info(
            "Добавлено уточнение %s/%s (nsfw=%s)",
            action_id,
            item["id"],
            item["nsfw"],
        )
        return item

    def view_label(self, view_id: str) -> str:
        if not view_id or view_id == "unknown":
            return "—"
        for item in self.views:
            if item["id"] == view_id:
                return item["label"]
        return view_id

    def add_view(self, view_id: str, label: str) -> dict:
        view_id = str(view_id).strip().lower()
        item = _normalize_detail({"id": view_id, "label": label})
        if any(existing["id"] == item["id"] for existing in self.views):
            raise ValueError(f"Вид «{item['id']}» уже есть в списке.")
        self.views.append({"id": item["id"], "label": item["label"]})
        self.save()
        log.info("Добавлен вид %s", item["id"])
        return item


_CATALOG: FacetCatalog | None = None


def get_facets() -> FacetCatalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = FacetCatalog()
    return _CATALOG


def reload_facets() -> FacetCatalog:
    global _CATALOG
    _CATALOG = FacetCatalog()
    return _CATALOG
