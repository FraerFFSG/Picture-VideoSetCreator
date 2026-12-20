from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np

from .config import ACTIONS_PATH, CACHE_DIR, local_model_dir
from .embed import (
    CLIP_DIM,
    CLIP_LOCAL_NAME,
    CLIP_MODEL_ID,
    _pick_device,
)
from .nsfw_actions import NSFW_ACTION_ITEMS
from .style import classify_label_vectors, clip_vectors_for_photo
from . import video as video_lib

log = logging.getLogger(__name__)

# Действия по умолчанию. Список можно менять в интерфейсе (Настройки →
# «Действия видео»); изменения сохраняются в Config/actions.json.
DEFAULT_ACTION_ITEMS: list[dict] = [
    {
        "id": "dance",
        "label": "танец",
        "nsfw": False,
        "prompts": [
            "a video of people dancing",
            "a person dancing on the dance floor",
            "a dance performance with rhythmic movement",
        ],
    },
    {
        "id": "walk",
        "label": "ходьба",
        "nsfw": False,
        "prompts": [
            "a person walking down the street",
            "people walking outdoors",
            "a walking tour video",
        ],
    },
    {
        "id": "talk",
        "label": "разговор",
        "nsfw": False,
        "prompts": [
            "a person talking to the camera",
            "two people having a conversation",
            "an interview on video",
        ],
    },
    {
        "id": "pose",
        "label": "позирование",
        "nsfw": False,
        "prompts": [
            "a person posing for the camera",
            "a model posing in a photoshoot",
            "a person standing still and posing",
        ],
    },
    {
        "id": "eat",
        "label": "еда",
        "nsfw": False,
        "prompts": [
            "a person eating food",
            "people eating a meal at a table",
            "someone tasting food",
        ],
    },
    {
        "id": "drink",
        "label": "напитки",
        "nsfw": False,
        "prompts": [
            "a person drinking from a glass or cup",
            "people drinking and making a toast",
            "someone sipping a drink",
        ],
    },
    {
        "id": "kiss",
        "label": "поцелуй",
        "nsfw": False,
        "prompts": [
            "two people kissing",
            "a couple kissing romantically",
            "people sharing a kiss",
        ],
    },
    {
        "id": "hug",
        "label": "объятия",
        "nsfw": False,
        "prompts": [
            "two people hugging",
            "friends embracing each other",
            "a warm hug between people",
        ],
    },
    {
        "id": "fight",
        "label": "драка/борьба",
        "nsfw": False,
        "prompts": [
            "people fighting each other",
            "two people wrestling or brawling",
            "a martial arts fight",
        ],
    },
    {
        "id": "run",
        "label": "бег",
        "nsfw": False,
        "prompts": [
            "a person running or jogging",
            "people running on a track or street",
            "a runner sprinting",
        ],
    },
    {
        "id": "workout",
        "label": "тренировка",
        "nsfw": False,
        "prompts": [
            "a person exercising in a gym",
            "a fitness workout with weights",
            "someone doing yoga or stretching",
        ],
    },
    {
        "id": "sport",
        "label": "спорт",
        "nsfw": False,
        "prompts": [
            "people playing a ball sport",
            "a soccer or basketball game",
            "athletes competing in a sport",
        ],
    },
    {
        "id": "swim",
        "label": "плавание",
        "nsfw": False,
        "prompts": [
            "a person swimming in a pool",
            "someone swimming in the sea",
            "a swimmer in the water",
        ],
    },
    {
        "id": "drive",
        "label": "поездка",
        "nsfw": False,
        "prompts": [
            "a person driving a car",
            "someone riding a motorcycle or bike",
            "a view from a moving vehicle on a road",
        ],
    },
    {
        "id": "cook",
        "label": "готовка",
        "nsfw": False,
        "prompts": [
            "a person cooking in the kitchen",
            "someone preparing food",
            "a cooking video with ingredients",
        ],
    },
    {
        "id": "sing",
        "label": "пение/музыка",
        "nsfw": False,
        "prompts": [
            "a person singing into a microphone",
            "a musician playing an instrument",
            "a concert performance on stage",
        ],
    },
    {
        "id": "game",
        "label": "игра",
        "nsfw": False,
        "prompts": [
            "a person playing a video game with a controller",
            "a gaming session in front of a screen",
            "people playing a board game at a table",
        ],
    },
    {
        "id": "work",
        "label": "работа",
        "nsfw": False,
        "prompts": [
            "a person working at a computer",
            "someone studying or writing at a desk",
            "an office work scene",
        ],
    },
    {
        "id": "sleep",
        "label": "сон/отдых",
        "nsfw": False,
        "prompts": [
            "a person sleeping in bed",
            "someone lying down and resting",
            "a person waking up in bed",
        ],
    },
    {
        "id": "party",
        "label": "вечеринка",
        "nsfw": False,
        "prompts": [
            "a party with friends and music",
            "people celebrating with drinks and dancing",
            "a birthday celebration with a crowd",
        ],
    },
]

# 30 NSFW-категорий (18+) добавляются из отдельного файла nsfw_actions.py.
DEFAULT_ACTION_ITEMS.extend(NSFW_ACTION_ITEMS)

# Совместимость со старым кодом и тестами: значения по умолчанию.
ACTION_IDS: tuple[str, ...] = tuple(item["id"] for item in DEFAULT_ACTION_ITEMS)
ACTION_LABELS: dict[str, str] = {
    item["id"]: item["label"] for item in DEFAULT_ACTION_ITEMS
}
ACTION_LABELS["unknown"] = "—"
ACTION_PROMPTS: dict[str, list[str]] = {
    item["id"]: list(item["prompts"]) for item in DEFAULT_ACTION_ITEMS
}
ACTION_SUFFIX: dict[str, str] = {action: action for action in ACTION_IDS}
ACTION_SUFFIX["unknown"] = ""

ACTION_CACHE_VERSION = 2
# Версия логики классификации действий. Меняйте при смене модели/гибрида,
# чтобы старые записи кэша действий видео пересчитались автоматически.
ACTION_PIPELINE_VERSION = 9
MIN_ACTION_CONFIDENCE = 0.35
MIN_ACTION_MARGIN = 0.06
# NSFW-действия определяются по кадрам (SigLIP + CLIP) среди NSFW-классов.
MIN_NSFW_ACTION_CONFIDENCE = 0.12
MIN_NSFW_ACTION_MARGIN = 0.02
# Мультиметки: сколько действий показывать и насколько уверенной должна быть
# дополнительная метка относительно основной.
MAX_ACTION_TAGS = 3
EXTRA_ACTION_MIN_PROB = 0.08
EXTRA_ACTION_RELATIVE = 0.50
# Вклад старого CLIP в NSFW-действия: он точнее различает откровенные
# формулировки, SigLIP — общий контекст.
NSFW_CLIP_BLEND = 0.65

# Более сильная видеомодель для действий: X-CLIP (zero-shot видео-текст).
# Если её весов нет в Models\xclip-base-patch32, используется прежний CLIP.
XCLIP_ID = "microsoft/xclip-base-patch32"
XCLIP_LOCAL_NAME = "xclip-base-patch32"
XCLIP_NUM_FRAMES = 8
MIN_XCLIP_ACTION_CONFIDENCE = 0.25
MIN_XCLIP_ACTION_MARGIN = 0.04
# Адаптивный X-CLIP: если первого 8-кадрового окна достаточно для уверенного
# ответа, остальные окна длинного видео не считаются.
XCLIP_ADAPTIVE_CONFIDENCE = 0.55
XCLIP_ADAPTIVE_MARGIN = 0.12
# Гибрид: обычные действия лучше видит X-CLIP, а NSFW-понятия (на которых
# X-CLIP не обучался) — покадровый CLIP. Вес CLIP для NSFW-классов.
HYBRID_NSFW_CLIP_WEIGHT = 0.72

_ACTION_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,14}$")
_ACTION_TEXT_CACHE = CACHE_DIR / "action_text_v1.npz"
_XCLIP_ACTION_TEXT_CACHE = CACHE_DIR / "action_xclip_text_v1.npz"
_NSFW_CLIP_TEXT_CACHE = CACHE_DIR / "action_nsfw_clip_text_v1.npz"


def xclip_available() -> bool:
    """Есть ли локальные веса X-CLIP рядом с приложением."""
    return local_model_dir(XCLIP_LOCAL_NAME) is not None


def action_cache_signature(
    catalog_signature: str, is_nsfw: bool = False
) -> str:
    """Подпись кэша действий: список действий + модель + ветка + версия."""
    backend = "xclip" if xclip_available() else "clip"
    branch = "nsfw" if is_nsfw else "normal"
    return (
        f"{catalog_signature}|v{ACTION_PIPELINE_VERSION}.{ACTION_CACHE_VERSION}|{backend}|{branch}"
    )


def _pooled_features(output) -> np.ndarray:
    """Достаёт пулированные признаки из выхода модели transformers."""
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        features = output.pooler_output.float()
    elif isinstance(output, tuple):
        features = output[0].float()
    else:
        features = output.float()
    features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy()


ACTION_BRANCH_THRESHOLDS = {
    "nsfw": (MIN_NSFW_ACTION_CONFIDENCE, MIN_NSFW_ACTION_MARGIN),
    "xclip": (MIN_XCLIP_ACTION_CONFIDENCE, MIN_XCLIP_ACTION_MARGIN),
    "clip_ordinary": (MIN_ACTION_CONFIDENCE, MIN_ACTION_MARGIN),
    "clip_all": (MIN_ACTION_CONFIDENCE, MIN_ACTION_MARGIN),
    "photo_nsfw": (0.16, 0.03),
    "photo_ordinary": (MIN_ACTION_CONFIDENCE, MIN_ACTION_MARGIN),
}


def select_action_labels(
    probs,
    class_ids,
    branch: str = "clip_all",
    min_confidence: float | None = None,
    min_margin: float | None = None,
) -> tuple[str, float, list[str]]:
    """Выбирает основное действие и до MAX_ACTION_TAGS меток из вероятностей."""
    if min_confidence is None or min_margin is None:
        default_conf, default_margin = ACTION_BRANCH_THRESHOLDS.get(
            branch, (MIN_ACTION_CONFIDENCE, MIN_ACTION_MARGIN)
        )
        if min_confidence is None:
            min_confidence = default_conf
        if min_margin is None:
            min_margin = default_margin
    arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return "unknown", 0.0, []
    order = np.argsort(arr)[::-1]
    top = int(order[0])
    confidence = float(arr[top])
    second = float(arr[int(order[1])]) if len(order) > 1 else 0.0
    top_id = (
        class_ids[top]
        if 0 <= top < len(class_ids)
        else "unknown"
    )
    if (
        top_id == "unknown"
        or confidence < min_confidence
        or (confidence - second) < min_margin
    ):
        return "unknown", confidence, []
    extra_floor = max(
        EXTRA_ACTION_MIN_PROB, confidence * EXTRA_ACTION_RELATIVE
    )
    extras: list[str] = []
    for index in order[1:]:
        if len(extras) >= MAX_ACTION_TAGS - 1:
            break
        idx = int(index)
        class_id = class_ids[idx] if 0 <= idx < len(class_ids) else "unknown"
        if class_id == "unknown":
            continue
        if float(arr[idx]) >= extra_floor:
            extras.append(class_id)
    return top_id, confidence, extras


def default_action_items() -> list[dict]:
    return copy.deepcopy(DEFAULT_ACTION_ITEMS)


def _split_prompts(value) -> list[str]:
    if isinstance(value, str):
        parts = re.split(r"[|\n\r]+", value)
    elif isinstance(value, (list, tuple)):
        parts = [str(item) for item in value]
    else:
        parts = []
    return [part.strip() for part in parts if part.strip()]


def validate_actions(items) -> list[dict]:
    """Проверяет и нормализует список действий. Бросает ValueError."""
    if not isinstance(items, list) or not items:
        raise ValueError("Список действий пуст — добавьте хотя бы одно действие.")
    cleaned: list[dict] = []
    seen: set[str] = set()
    for row, raw in enumerate(items, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"Строка {row}: неверный формат действия.")
        action_id = str(raw.get("id", "")).strip().lower()
        if action_id == "unknown":
            raise ValueError(
                f"Строка {row}: ID «unknown» зарезервирован для неопределённых."
            )
        if not _ACTION_ID_RE.match(action_id):
            raise ValueError(
                f"Строка {row}: ID «{action_id}» должен состоять из латинских "
                "букв, цифр и подчёркиваний, начинаться с буквы и быть не "
                "длиннее 15 символов."
            )
        if action_id in seen:
            raise ValueError(f"Строка {row}: ID «{action_id}» повторяется.")
        seen.add(action_id)

        label = str(raw.get("label", "")).strip()
        if not label:
            raise ValueError(f"Действие «{action_id}»: укажите подпись.")
        prompts = _split_prompts(raw.get("prompts", []))
        if not prompts:
            raise ValueError(
                f"Действие «{action_id}»: добавьте хотя бы один промпт для CLIP."
            )
        cleaned.append(
            {
                "id": action_id,
                "label": label,
                "nsfw": bool(raw.get("nsfw", False)),
                "prompts": prompts,
            }
        )
    return cleaned


def _catalog_signature(items: list[dict]) -> str:
    payload = json.dumps(
        items, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


class ActionCatalog:
    """Редактируемый список действий видео (Config/actions.json)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else ACTIONS_PATH
        self.items: list[dict] = []
        self.ids: tuple[str, ...] = ()
        self.labels: dict[str, str] = {}
        self.prompts: dict[str, list[str]] = {}
        self.suffix: dict[str, str] = {}
        self.nsfw: dict[str, bool] = {}
        self.signature: str = ""
        self._load()

    def _load(self) -> None:
        source = "defaults"
        items: list[dict] | None = None
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data = data.get("actions")
                items = validate_actions(data)
                source = "file"
            except (OSError, ValueError) as exc:
                log.warning(
                    "Не удалось прочитать %s (%s) — используются действия по умолчанию",
                    self.path,
                    exc,
                )
        if items is None:
            items = default_action_items()
            if not self.path.exists():
                try:
                    self._write(items)
                    source = "created"
                except OSError:
                    log.exception("Не удалось создать %s", self.path)
        self._set_items(items)
        log.info(
            "Действия видео: %d категорий (источник: %s, подпись %s)",
            len(self.ids),
            source,
            self.signature,
        )

    def _write(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(items, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def _set_items(self, items: list[dict]) -> None:
        self.items = copy.deepcopy(items)
        self.ids = tuple(item["id"] for item in self.items)
        self.labels = {item["id"]: item["label"] for item in self.items}
        self.labels["unknown"] = "—"
        self.prompts = {
            item["id"]: list(item["prompts"]) for item in self.items
        }
        self.suffix = {item["id"]: item["id"] for item in self.items}
        self.suffix["unknown"] = ""
        self.nsfw = {
            item["id"]: bool(item.get("nsfw", False)) for item in self.items
        }
        self.signature = _catalog_signature(self.items)

    def save(self, items: list[dict]) -> list[dict]:
        """Проверяет, сохраняет в JSON и обновляет подпись каталога."""
        cleaned = validate_actions(items)
        self._write(cleaned)
        self._set_items(cleaned)
        log.info(
            "Список действий сохранён: %d категорий, подпись %s",
            len(self.ids),
            self.signature,
        )
        return cleaned

    def label(self, action: str) -> str:
        return self.labels.get(action, "—")


_CATALOG: ActionCatalog | None = None


def get_action_catalog() -> ActionCatalog:
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = ActionCatalog()
    return _CATALOG


def reload_action_catalog() -> ActionCatalog:
    global _CATALOG
    _CATALOG = ActionCatalog()
    return _CATALOG


class ActionText:
    """Текстовые эмбеддинги действий (CLIP zero-shot, кэш на диске).

    Кэш привязан к подписи каталога: после правки списка или промптов
    эмбеддинги автоматически пересчитываются.
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self.embeddings: np.ndarray | None = None
        self.signature: str | None = None

    def _ensure(self) -> None:
        catalog = get_action_catalog()
        dim = int(getattr(self.embedder, "dim", CLIP_DIM))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        cache_sig = f"{model_tag}|{catalog.signature}"
        expected = (len(catalog.ids), dim)
        if (
            self.embeddings is not None
            and self.signature == cache_sig
            and self.embeddings.shape == expected
        ):
            return
        try:
            data = np.load(_ACTION_TEXT_CACHE)
            vectors = np.asarray(data["v"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if vectors.shape != expected or stored != cache_sig:
                raise ValueError("stale")
            self.embeddings = vectors
            self.signature = cache_sig
            return
        except (OSError, ValueError, KeyError):
            pass

        prompts: list[str] = []
        owners: list[int] = []
        for class_index, action_id in enumerate(catalog.ids):
            for prompt in catalog.prompts[action_id]:
                prompts.append(prompt)
                owners.append(class_index)
        if not prompts:
            self.embeddings = np.zeros(expected, dtype=np.float32)
            self.signature = cache_sig
            return
        raw = np.asarray(
            self.embedder.text_embeddings(prompts), dtype=np.float32
        )
        centroids = np.zeros(expected, dtype=np.float32)
        for class_index in range(len(catalog.ids)):
            part = raw[np.asarray(owners) == class_index]
            mean = part.mean(axis=0)
            norm = float(np.linalg.norm(mean)) or 1.0
            centroids[class_index] = (mean / norm).astype(np.float32)
        self.embeddings = centroids
        self.signature = cache_sig
        try:
            _ACTION_TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                _ACTION_TEXT_CACHE, v=centroids, sig=cache_sig
            )
        except OSError:
            pass


class XClipActionText:
    """Текстовые эмбеддинги действий в пространстве X-CLIP."""

    def __init__(self, model, processor, device):
        self.model = model
        self.processor = processor
        self.device = device
        self.embeddings: np.ndarray | None = None
        self.signature: str | None = None

    def _ensure(self) -> None:
        catalog = get_action_catalog()
        expected_rows = len(catalog.ids)
        model_signature = f"xclip|{XCLIP_ID}|{catalog.signature}"
        if (
            self.embeddings is not None
            and self.signature == model_signature
            and self.embeddings.shape[0] == expected_rows
        ):
            return
        try:
            data = np.load(_XCLIP_ACTION_TEXT_CACHE)
            vectors = np.asarray(data["v"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if (
                vectors.ndim == 2
                and vectors.shape[0] == expected_rows
                and stored == model_signature
            ):
                self.embeddings = vectors
                self.signature = model_signature
                return
        except (OSError, ValueError, KeyError):
            pass

        prompts: list[str] = []
        owners: list[int] = []
        for class_index, action_id in enumerate(catalog.ids):
            for prompt in catalog.prompts[action_id]:
                prompts.append(prompt)
                owners.append(class_index)
        if not prompts:
            self.embeddings = np.zeros((expected_rows, 0), dtype=np.float32)
            self.signature = model_signature
            return

        import torch

        inputs = self.processor(
            text=prompts, return_tensors="pt", padding=True, truncation=True
        )
        moved = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.get_text_features(**moved)
        raw = _pooled_features(output)
        centroids = np.zeros((expected_rows, raw.shape[1]), dtype=np.float32)
        for class_index in range(expected_rows):
            part = raw[np.asarray(owners) == class_index]
            mean = part.mean(axis=0)
            norm = float(np.linalg.norm(mean)) or 1.0
            centroids[class_index] = (mean / norm).astype(np.float32)
        self.embeddings = centroids
        self.signature = model_signature
        try:
            _XCLIP_ACTION_TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                _XCLIP_ACTION_TEXT_CACHE, v=centroids, sig=model_signature
            )
        except OSError:
            pass


class XClipActionClassifier:
    """Действие видео через X-CLIP (видео-текстовая zero-shot модель).

    В отличие от покадрового CLIP, X-CLIP получает сразу 8 кадров клипа и
    обучен на видео-действиях, поэтому лучше различает танец, ходьбу,
    разговор, спорт и т. п.
    """

    def __init__(self, embedder):
        import torch
        from transformers import XCLIPModel, XCLIPProcessor

        ref = local_model_dir(XCLIP_LOCAL_NAME)
        if not ref:
            raise FileNotFoundError("X-CLIP weights not found")
        self.device = _pick_device(getattr(embedder, "device_pref", "auto"))
        self.processor = XCLIPProcessor.from_pretrained(ref)
        self.model = XCLIPModel.from_pretrained(ref).to(self.device).eval()
        self.text = XClipActionText(self.model, self.processor, self.device)
        self.scale = 14.28
        try:
            value = float(self.model.logit_scale.exp().float().item())
            if np.isfinite(value) and value > 1.0:
                self.scale = value
        except Exception:
            pass
        log.info("Модель действий видео: X-CLIP (%s)", ref)

    def ensure(self) -> None:
        self.text._ensure()

    @staticmethod
    def _make_windows(frames: list) -> list[list]:
        """Нарезает кадры клипа на окна по 8 кадров для X-CLIP."""
        n = len(frames)
        if n <= 10:
            indices = np.linspace(0, n - 1, XCLIP_NUM_FRAMES).round().astype(int)
            return [[frames[int(index)] for index in indices]]
        count = min(4, max(2, (n + 4) // 8))
        starts = np.linspace(0, n - XCLIP_NUM_FRAMES, count).round().astype(int)
        unique_starts = []
        for start in starts:
            value = int(start)
            if value not in unique_starts:
                unique_starts.append(value)
        return [
            frames[start : start + XCLIP_NUM_FRAMES]
            for start in unique_starts
        ]

    def _load_windows(self, photo) -> list[list]:
        frames = video_lib.load_frames(
            photo.path,
            photo.cache_key,
            video_lib.auto_frame_count(photo.duration),
        )
        if not frames:
            return []
        return self._make_windows(list(frames))

    def _features_for_windows(self, windows: list[list]) -> np.ndarray | None:
        if not windows:
            return None
        import torch

        batches = []
        for picks in windows:
            inputs = self.processor(images=picks, return_tensors="pt")
            pixel_values = inputs["pixel_values"]
            # Разные версии/конфиги XCLIPProcessor возвращают либо (F,3,H,W),
            # либо уже готовый видеотензор (1,F,3,H,W).
            if pixel_values.ndim == 4:
                pixel_values = pixel_values.unsqueeze(0)
            if pixel_values.ndim != 5:
                raise ValueError(
                    f"X-CLIP: неожиданная форма кадров "
                    f"{tuple(pixel_values.shape)}"
                )
            batches.append(pixel_values)
        pixel_values = torch.cat(batches, dim=0).to(self.device)
        if self.device.type == "cuda":
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            ctx = contextlib.nullcontext()
        with torch.inference_mode(), ctx:
            output = self.model.get_video_features(pixel_values=pixel_values)
        return _pooled_features(output)

    def video_features(self, photo) -> np.ndarray | None:
        """Признаки X-CLIP по всем 8-кадровым окнам клипа."""
        catalog = get_action_catalog()
        self.text._ensure()
        if (
            not photo.is_video
            or self.text.embeddings is None
            or not catalog.ids
        ):
            return None
        return self._features_for_windows(self._load_windows(photo))

    def _probs_from_features(
        self, features: np.ndarray | None, embeddings: np.ndarray, class_ids
    ) -> np.ndarray | None:
        if features is None or embeddings is None or not len(class_ids):
            return None
        _label, _confidence, probs = classify_label_vectors(
            features,
            embeddings,
            class_ids,
            0.0,
            0.0,
            scale=self.scale,
        )
        return np.asarray(probs, dtype=np.float32)

    @staticmethod
    def _probs_confident(probs: np.ndarray) -> bool:
        if probs.size == 0:
            return False
        order = np.argsort(probs)[::-1]
        top = float(probs[int(order[0])])
        second = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        return (
            top >= XCLIP_ADAPTIVE_CONFIDENCE
            and (top - second) >= XCLIP_ADAPTIVE_MARGIN
        )

    def subset_probs(
        self, photo, embeddings: np.ndarray | None, class_ids, adaptive: bool = True
    ) -> np.ndarray | None:
        """Вероятности действий X-CLIP; для длинного видео окна адаптивно."""
        if (
            not photo.is_video
            or embeddings is None
            or not len(class_ids)
            or np.asarray(embeddings).size == 0
        ):
            return None
        self.ensure()
        windows = self._load_windows(photo)
        if not windows:
            return None
        first_features = self._features_for_windows(windows[:1])
        probs = self._probs_from_features(
            first_features, embeddings, class_ids
        )
        if probs is None:
            return None
        if adaptive and len(windows) > 1 and not self._probs_confident(probs):
            rest_features = self._features_for_windows(windows[1:])
            if rest_features is not None and first_features is not None:
                all_features = np.concatenate(
                    [first_features, rest_features], axis=0
                )
                full_probs = self._probs_from_features(
                    all_features, embeddings, class_ids
                )
                if full_probs is not None:
                    probs = full_probs
        return probs

    def classify_probs(
        self, photo, adaptive: bool = True
    ) -> tuple[str, float, np.ndarray]:
        catalog = get_action_catalog()
        self.text._ensure()
        probs = (
            self.subset_probs(
                photo, self.text.embeddings, tuple(catalog.ids), adaptive
            )
            if self.text.embeddings is not None
            else None
        )
        if probs is None:
            return "unknown", 0.0, np.zeros(len(catalog.ids), dtype=np.float32)
        action, confidence, _extras = select_action_labels(
            probs, tuple(catalog.ids), "xclip"
        )
        return action, confidence, probs

    def classify(self, photo) -> tuple[str, float]:
        action, confidence, _probs = self.classify_probs(photo)
        return action, confidence


class LegacyClipHead:
    """Старый CLIP только для тонких NSFW-действий.

    SigLIP отлично работает для стиля, фона и общей эротики, но на 30
    откровенных формулировках старый CLIP ViT-B/32 даёт более осмысленные
    вероятности; его ответы смешиваются с SigLIP в ActionClassifier.
    """

    def __init__(self, embedder):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = _pick_device(getattr(embedder, "device_pref", "auto"))
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        ref = local_model_dir(CLIP_LOCAL_NAME) or CLIP_MODEL_ID
        self.processor = CLIPProcessor.from_pretrained(ref)
        try:
            model = CLIPModel.from_pretrained(ref, dtype=self.dtype)
        except TypeError:
            model = CLIPModel.from_pretrained(ref, torch_dtype=self.dtype)
        self.model = model.to(self.device).eval()
        self.embeddings: np.ndarray | None = None
        self.signature: str | None = None
        log.info("Дополнительный CLIP для NSFW-действий: %s", ref)

    def _ensure_text(self) -> None:
        catalog = get_action_catalog()
        signature = f"nsfw-clip|{CLIP_MODEL_ID}|{catalog.signature}"
        expected = (len(catalog.ids), CLIP_DIM)
        if (
            self.embeddings is not None
            and self.signature == signature
            and self.embeddings.shape == expected
        ):
            return
        try:
            data = np.load(_NSFW_CLIP_TEXT_CACHE)
            vectors = np.asarray(data["v"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if vectors.shape == expected and stored == signature:
                self.embeddings = vectors
                self.signature = signature
                return
        except (OSError, ValueError, KeyError):
            pass

        import torch

        prompts: list[str] = []
        owners: list[int] = []
        for class_index, action_id in enumerate(catalog.ids):
            for prompt in catalog.prompts[action_id]:
                prompts.append(prompt)
                owners.append(class_index)
        if not prompts:
            self.embeddings = np.zeros(expected, dtype=np.float32)
            self.signature = signature
            return
        inputs = self.processor(
            text=prompts, return_tensors="pt", padding=True, truncation=True
        )
        moved = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            output = self.model.get_text_features(**moved)
        raw = _pooled_features(output)
        centroids = np.zeros(expected, dtype=np.float32)
        for class_index in range(len(catalog.ids)):
            part = raw[np.asarray(owners) == class_index]
            mean = part.mean(axis=0)
            norm = float(np.linalg.norm(mean)) or 1.0
            centroids[class_index] = (mean / norm).astype(np.float32)
        self.embeddings = centroids
        self.signature = signature
        try:
            _NSFW_CLIP_TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                _NSFW_CLIP_TEXT_CACHE, v=centroids, sig=signature
            )
        except OSError:
            pass

    def nsfw_probs(self, photo, catalog, indices: list[int]):
        self._ensure_text()
        if self.embeddings is None or not indices:
            return None
        frames = video_lib.load_frames(
            photo.path, photo.cache_key, XCLIP_NUM_FRAMES
        )
        if not frames:
            return None
        if len(frames) > 12:
            frames = [
                frames[i]
                for i in np.linspace(0, len(frames) - 1, 12).round().astype(int)
            ]
        import torch

        inputs = self.processor(images=frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(
            self.device, dtype=self.dtype
        )
        with torch.inference_mode():
            output = self.model.get_image_features(pixel_values=pixel_values)
        features = _pooled_features(output)
        idx = np.asarray(indices, dtype=int)
        class_ids = tuple(catalog.ids[i] for i in indices)
        return classify_label_vectors(
            features,
            self.embeddings[idx],
            class_ids,
            0.0,
            0.0,
            scale=100.0,
        )


class ActionClassifier:
    """Действие видео: X-CLIP, если веса установлены, иначе CLIP по кадрам.

    Для фото действие не определяется (unknown), чтобы не дробить сеты
    фотографий по случайным статичным кадрам.
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self.text = ActionText(embedder)
        self._xclip: XClipActionClassifier | None = None
        self._xclip_checked = False
        self._xclip_failed = False
        self._nsfw_clip: LegacyClipHead | None = None
        self._nsfw_clip_checked = False

    def _try_xclip(self) -> bool:
        if self._xclip is not None:
            return True
        if self._xclip_checked:
            return False
        self._xclip_checked = True
        if not xclip_available():
            log.info(
                "X-CLIP не найден в Models\\%s — действия видео "
                "определяются через CLIP",
                XCLIP_LOCAL_NAME,
            )
            return False
        try:
            self._xclip = XClipActionClassifier(self.embedder)
        except Exception:
            log.exception("Не удалось загрузить X-CLIP — используется CLIP")
            self._xclip = None
            self._xclip_failed = True
            return False
        return True

    def _ensure_clip_text(self) -> None:
        try:
            self.text._ensure()
        except Exception:
            log.exception("Не удалось подготовить тексты действий CLIP")

    def ensure(self, use_video: bool = True) -> None:
        if use_video and self._try_xclip():
            try:
                assert self._xclip is not None
                self._xclip.ensure()
                # Тексты CLIP тоже нужны: NSFW-классы определяются гибридно.
                self._ensure_clip_text()
                return
            except Exception:
                log.exception(
                    "Не удалось подготовить X-CLIP — используется CLIP"
                )
                self._xclip = None
                self._xclip_failed = True
        self.text._ensure()

    def _get_nsfw_clip(self) -> LegacyClipHead | None:
        if self._nsfw_clip is not None:
            return self._nsfw_clip
        if self._nsfw_clip_checked:
            return None
        self._nsfw_clip_checked = True
        if local_model_dir(CLIP_LOCAL_NAME) is None:
            return None
        try:
            self._nsfw_clip = LegacyClipHead(self.embedder)
        except Exception:
            log.exception("Не удалось загрузить CLIP для NSFW-действий")
            self._nsfw_clip = None
        return self._nsfw_clip

    @staticmethod
    def _select_labels(
        class_ids, probs, min_confidence: float, min_margin: float
    ) -> tuple[str, float, list[str]]:
        return select_action_labels(
            probs, class_ids, "clip_all", min_confidence, min_margin
        )

    def _nsfw_probs(self, photo, catalog, indices: list[int]):
        if not indices:
            return None
        sig_result = self._clip_subset_probs(
            photo, catalog, indices, 0.0, 0.0
        )
        clip_head = self._get_nsfw_clip()
        clip_result = None
        if clip_head is not None:
            try:
                clip_result = clip_head.nsfw_probs(photo, catalog, indices)
            except Exception:
                log.exception("Ошибка CLIP при NSFW-действиях")
                self._nsfw_clip = None
                self._nsfw_clip_checked = True
        if sig_result is None and clip_result is None:
            return None
        if sig_result is not None and clip_result is not None:
            w = float(NSFW_CLIP_BLEND)
            probs = (
                w * np.asarray(clip_result[2], dtype=np.float64)
                + (1.0 - w) * np.asarray(sig_result[2], dtype=np.float64)
            )
            total = float(probs.sum())
            if total > 0:
                probs = probs / total
        elif clip_result is not None:
            probs = clip_result[2]
        else:
            probs = sig_result[2]
        return np.asarray(probs, dtype=np.float32)

    def _nsfw_action(self, photo, catalog, indices: list[int]):
        probs = self._nsfw_probs(photo, catalog, indices)
        if probs is None:
            return None
        class_ids = tuple(catalog.ids[i] for i in indices)
        return select_action_labels(probs, class_ids, "nsfw")

    def _clip_subset_probs(
        self,
        photo,
        catalog,
        indices: list[int],
        min_confidence: float,
        min_margin: float,
    ):
        if self.text.embeddings is None or not indices:
            return None
        vectors = clip_vectors_for_photo(photo)
        if vectors is None or not catalog.ids:
            return None
        idx = np.asarray(indices, dtype=int)
        class_ids = tuple(catalog.ids[i] for i in indices)
        text = self.text.embeddings[idx]
        return classify_label_vectors(
            vectors,
            text,
            class_ids,
            min_confidence,
            min_margin,
            scale=float(getattr(self.embedder, "similarity_scale", 100.0)),
        )

    def base_probs(
        self, photo, is_nsfw: bool = False
    ) -> tuple[np.ndarray, str]:
        """Базовые вероятности действий по всем классам + 'unknown'.

        Возвращает (полный_вектор_вероятностей, ветка). Вектор имеет длину
        len(catalog.ids) + 1 (последний элемент — unknown). Ветка задаёт
        пороги уверенности: nsfw / xclip / clip_ordinary / clip_all.
        """
        catalog = get_action_catalog()
        ids = list(catalog.ids)
        full = np.zeros(len(ids) + 1, dtype=np.float32)
        if not ids:
            return full, "clip_all"
        ordinary = [
            i for i, action_id in enumerate(ids)
            if not catalog.nsfw.get(action_id, False)
        ]
        nsfw = [
            i for i, action_id in enumerate(ids)
            if catalog.nsfw.get(action_id, False)
        ]
        if not photo.is_video:
            self._ensure_clip_text()
            if is_nsfw and nsfw:
                result = self._clip_subset_probs(
                    photo, catalog, nsfw, 0.0, 0.0
                )
                if result is not None:
                    full[np.asarray(nsfw, dtype=int)] = result[2]
                return full, "photo_nsfw"
            if ordinary:
                result = self._clip_subset_probs(
                    photo, catalog, ordinary, 0.0, 0.0
                )
                if result is not None:
                    full[np.asarray(ordinary, dtype=int)] = result[2]
                return full, "photo_ordinary"
            return full, "clip_all"
        self.ensure()
        if is_nsfw and nsfw:
            probs = self._nsfw_probs(photo, catalog, nsfw)
            if probs is not None:
                full[np.asarray(nsfw, dtype=int)] = probs
            return full, "nsfw"
        if self._xclip is not None:
            try:
                self._xclip.ensure()
                if ordinary:
                    embeddings = self._xclip.text.embeddings
                    if embeddings is not None:
                        idx = np.asarray(ordinary, dtype=int)
                        class_ids = tuple(ids[i] for i in ordinary)
                        probs_arr = self._xclip.subset_probs(
                            photo, embeddings[idx], class_ids, adaptive=True
                        )
                        if probs_arr is not None:
                            full[idx] = probs_arr
                            return full, "xclip"
                    result = self._clip_subset_probs(
                        photo, catalog, ordinary, 0.0, 0.0
                    )
                    if result is not None:
                        full[np.asarray(ordinary, dtype=int)] = result[2]
                    return full, "clip_ordinary"
            except Exception:
                log.exception("Ошибка X-CLIP — переключаюсь на CLIP")
                self._xclip = None
                self._xclip_failed = True
                self._xclip_checked = True
                self._ensure_clip_text()
        all_indices = list(range(len(ids)))
        result = self._clip_subset_probs(
            photo, catalog, all_indices, 0.0, 0.0
        )
        if result is not None:
            full[: len(ids)] = result[2]
        return full, "clip_all"

    def blend_adapter(self, photo, base_probs: np.ndarray) -> np.ndarray:
        from .training import apply_action_adapter

        blended = apply_action_adapter(photo, base_probs)
        if blended is None:
            return np.asarray(base_probs, dtype=np.float32)
        return np.asarray(blended, dtype=np.float32)

    def classify_tags(
        self, photo, is_nsfw: bool = False
    ) -> tuple[str, float, list[str]]:
        """Действие видео и дополнительные метки (до MAX_ACTION_TAGS)."""
        catalog = get_action_catalog()
        base, branch = self.base_probs(photo, is_nsfw=is_nsfw)
        if float(base.sum()) <= 0.0:
            return "unknown", 0.0, []
        probs = self.blend_adapter(photo, base)
        class_ids = tuple(catalog.ids) + ("unknown",)
        return select_action_labels(probs, class_ids, branch)

    def classify(self, photo, is_nsfw: bool = False) -> tuple[str, float]:
        action, confidence, _extras = self.classify_tags(
            photo, is_nsfw=is_nsfw
        )
        return action, confidence
