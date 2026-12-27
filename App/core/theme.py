from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from collections import Counter
from pathlib import Path

import numpy as np

from .action import (
    ActionClassifier,
    action_cache_signature,
    get_action_catalog,
    select_action_labels,
)
from .cluster import compute_medoid, required_min_size
from .clothing import (
    ClothingColorClassifier,
    combine_clothing_colors,
    set_color_fields_from_photos,
)
from .config import CACHE_DIR, local_model_dir
from .embed import CLIP_DIM, load_rgb
from .facets import get_facets
from .models import Photo, PhotoSet
from .nsfw import (
    MAX_NSFW_FRAMES,
    NSFW_THRESHOLD,
    ExplicitNsfwScorer,
    NsfwClassifier,
    aggregate_frame_scores,
    nsfw_available,
    nsfw_cache_signature,
    nsfw_threshold_for,
)
from .style import (
    ANIMATED_STYLES,
    STYLE_CACHE_VERSION,
    STYLE_IDS,
    STYLE_LABELS,
    STYLE_NAME_HINTS,
    StyleClassifier,
    select_style,
)
from .training import (
    adapter_alpha_for_photo,
    adapter_alpha_for_task,
    apply_action_adapter,
    apply_nsfw_adapter,
    apply_style_adapter,
    predict_action_detail,
    predict_view,
)
from . import video as video_lib
from .sqlite_cache import SqliteJsonStore
from .text_detect import TextDetector, clear_text_flags
from .vlm import get_vlm_client, vlm_status

YOLOS_ID = "hustvl/yolos-tiny"
YOLOS_LOCAL_NAME = "yolos-tiny"

log = logging.getLogger(__name__)

PERSON_CLASS_ID = 1
PERSON_THRESHOLD = 0.30

THEME_LABELS = {
    "no_people": "без людей",
    "solo": "один человек",
    "duo": "двое",
    "trio": "трое",
    "group": "группа",
    "selfie": "селфи",
    "selfie_group": "групповое селфи",
    "unknown": "—",
    "pose": "поза",
}

THEME_HINTS = {
    "selfie_group": "selfie",
    "selfie": "selfie",
    "group": "group",
    "trio": "trio",
    "duo": "duo",
    "solo": "solo",
}

THEME_SUFFIX = {
    "selfie_group": "selfie",
    "selfie": "selfie",
    "group": "group",
    "trio": "trio",
    "duo": "duo",
    "solo": "solo",
}

POSE_LABELS = {
    "front": "анфас",
    "back": "со спины",
    "side": "в профиль",
    "lying": "лёжа",
    "sitting": "сидя",
    "standing": "стоя",
    "upside_down": "вверх ногами",
    "unknown": "",
    "none": "",
}

POSE_HINTS = {
    "back": "back_view",
    "side": "side_view",
    "lying": "lying",
    "upside_down": "upside_down",
}

SELFIE_PROMPTS = [
    "a selfie",
    "a portrait photo of a person",
    "a photo of a person in a scene",
]

POSE_PROMPTS = [
    ("front", "a photo of a person facing the camera"),
    ("back", "a photo of a person seen from behind"),
    ("side", "a photo of a person in profile"),
    ("lying", "a photo of a person lying down"),
    ("upside_down", "an upside-down photo of a person"),
]

_TEXT_CACHE = CACHE_DIR / "theme_text_v1.npz"


class PersonDetector:
    """Считает людей на кадре (YOLOS-tiny, COCO), без распознавания лиц."""

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self.device = None
        self.model = None
        self.processor = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        from transformers import (
            YolosForObjectDetection,
            YolosImageProcessorPil,
        )

        self.device = (
            torch.device("cpu")
            if self.device_pref == "cpu"
            else (
                torch.device("cuda")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        )
        ref = local_model_dir(YOLOS_LOCAL_NAME) or YOLOS_ID
        self.processor = YolosImageProcessorPil.from_pretrained(ref)
        self.model = YolosForObjectDetection.from_pretrained(ref).to(self.device).eval()

    def detect_people(self, images: list) -> list[list]:
        import torch

        self.load()
        if not images:
            return []
        inputs = self.processor(images=images, return_tensors="pt")
        moved = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**moved)
        sizes = [(im.height, im.width) for im in images]
        results = self.processor.post_process_object_detection(
            outputs, threshold=PERSON_THRESHOLD, target_sizes=sizes
        )
        boxes = []
        for result in results:
            labels = result["labels"].tolist()
            height, width = sizes[len(boxes)]
            selected = []
            for label, box in zip(labels, result["boxes"].tolist()):
                if label == PERSON_CLASS_ID:
                    x0,y0,x1,y1 = box
                    if (x1-x0)*(y1-y0) >= width*height*.015:
                        selected.append([max(0.,x0/width),max(0.,y0/height),min(1.,x1/width),min(1.,y1/height)])
            selected.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)
            kept=[]
            for box in selected:
                area=(box[2]-box[0])*(box[3]-box[1])
                if kept and area < .2*(kept[0][2]-kept[0][0])*(kept[0][3]-kept[0][1]):continue
                duplicate=False
                for other in kept:
                    intersection=max(0,min(box[2],other[2])-max(box[0],other[0]))*max(0,min(box[3],other[3])-max(box[1],other[1]))
                    if intersection/max(area,1e-8)>.65:duplicate=True;break
                if not duplicate:kept.append(box)
            boxes.append(kept)
        return boxes


    def count_people(self, images: list) -> list[int]:
        return [len(boxes) for boxes in self.detect_people(images)]


class ThemeText:
    """Текстовые эмбеддинги для селфи и позы (кэшируются на диск)."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.scale = float(getattr(embedder, "similarity_scale", 100.0))
        self._selfie = None
        self._pose = None
        self._posture = None

    def _ensure(self) -> None:
        if self._selfie is not None and self._pose is not None:
            return
        dim = int(getattr(self.embedder, "dim", CLIP_DIM))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip")) + "|text-v2"
        try:
            data = np.load(_TEXT_CACHE)
            self._selfie = np.asarray(data["selfie"], dtype=np.float32)
            self._pose = np.asarray(data["pose"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if self._selfie.shape != (len(SELFIE_PROMPTS), dim):
                raise ValueError("stale")
            if self._pose.shape != (len(POSE_PROMPTS), dim):
                raise ValueError("stale")
            if stored != model_tag:
                raise ValueError("stale")
        except (OSError, ValueError, KeyError):
            self._selfie = self.embedder.text_embeddings(SELFIE_PROMPTS)
            self._pose = self.embedder.text_embeddings(
                [prompt for _, prompt in POSE_PROMPTS]
            )
            try:
                _TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    _TEXT_CACHE,
                    selfie=self._selfie,
                    pose=self._pose,
                    sig=np.array(model_tag),
                )
            except OSError:
                pass

        if self._posture is None:
            self._posture = self.embedder.text_embeddings([
                "a person standing upright on their feet",
                "a person sitting on a chair, bed or floor",
                "a person lying down horizontally on a bed or floor",
            ])


def _softmax(scores: np.ndarray, scale: float = 100.0) -> np.ndarray:
    scaled = np.asarray(scores, dtype=np.float64) * float(scale)
    scaled -= scaled.max()
    exp = np.exp(scaled)
    return exp / exp.sum()


def _classify_theme(
    photo: Photo, people: int, text: ThemeText
) -> tuple[str, bool, str]:
    """Возвращает (theme, selfie, pose)."""
    if people <= 0:
        return "no_people", False, "none"

    image = photo.content_embedding if photo.content_embedding is not None else photo.clip_embedding
    if image is None:
        return ("solo" if people == 1 else "duo" if people == 2 else "trio" if people == 3 else "group"), False, "unknown"

    selfie_scores = text._selfie @ image
    selfie_probs = _softmax(selfie_scores, text.scale)
    selfie = bool(selfie_probs[0] >= 0.5)

    pose_scores = text._pose @ image
    pose_probs = _softmax(pose_scores, text.scale)
    best = int(np.argmax(pose_probs))
    pose = POSE_PROMPTS[best][0] if pose_probs[best] >= 0.45 else "unknown"
    posture = getattr(text, "_posture", None)
    if posture is not None:
        probabilities = _softmax(posture @ image, text.scale)
        if float(probabilities.max()) >= .55:
            pose = ("standing", "sitting", "lying")[int(np.argmax(probabilities))]
            if pose == "lying" and photo.person_boxes and photo.width and photo.height:
                box = max(photo.person_boxes, key=lambda b:(b[2]-b[0])*(b[3]-b[1]))
                width = (box[2]-box[0])*photo.width
                height = (box[3]-box[1])*photo.height
                if height > 1.2*width:
                    pose = "unknown"


    if selfie:
        theme = "selfie_group" if people >= 4 else "selfie"
    elif people == 1:
        theme = "solo"
    elif people == 2:
        theme = "duo"
    elif people == 3:
        theme = "trio"
    else:
        theme = "group"
    return theme, selfie, pose


def _classify_video(
    photo: Photo, people: int, text: ThemeText
) -> tuple[str, bool, str]:
    """Тема видео: селфи и поза голосуют по кадрам, люди — по максимуму."""
    if people <= 0:
        return "no_people", False, "none"

    vectors = photo.frame_vectors
    dim = int(getattr(photo, "semantic_dim", 0) or 0)
    if dim <= 0 and photo.clip_embedding is not None:
        dim = int(np.asarray(photo.clip_embedding).shape[-1])
    if dim <= 0:
        dim = CLIP_DIM
    if vectors is None or vectors.ndim != 2 or vectors.shape[1] < dim:
        return _classify_theme(photo, people, text)

    semantic = np.asarray(vectors[:, :dim], dtype=np.float32)
    norms = np.linalg.norm(semantic, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    semantic = semantic / norms
    scale = float(getattr(text, "scale", 100.0))

    selfie_probs = np.stack(
        [_softmax(text._selfie @ semantic[i], scale) for i in range(len(semantic))]
    ).mean(axis=0)
    selfie = bool(selfie_probs[0] >= 0.5)

    pose_probs = np.stack(
        [_softmax(text._pose @ semantic[i], scale) for i in range(len(semantic))]
    ).mean(axis=0)
    best = int(np.argmax(pose_probs))
    pose = POSE_PROMPTS[best][0] if pose_probs[best] >= 0.45 else "unknown"

    if selfie:
        theme = "selfie_group" if people >= 4 else "selfie"
    elif people == 1:
        theme = "solo"
    elif people == 2:
        theme = "duo"
    elif people == 3:
        theme = "trio"
    else:
        theme = "group"
    return theme, selfie, pose


class ThemeCache:
    def __init__(self):
        self.path = CACHE_DIR / "themes_v1.db"
        self.legacy_path = CACHE_DIR / "themes_v1.json"
        self._store = SqliteJsonStore(self.path, self.legacy_path)
        self.dirty = False

    def get(self, photo: Photo) -> dict | None:
        return self._store.get(photo.cache_key)

    def put(self, photo: Photo, data: dict) -> None:
        self._store.put(photo.cache_key, data)
        self.dirty = True

    def save(self) -> None:
        if not self.dirty:
            return
        self._store.save()
        self.dirty = False


class ThemeAnalyzer:
    def __init__(self, embedder, detector: PersonDetector, settings=None, dino=None):
        self.embedder = embedder
        self.detector = detector
        self.settings = settings
        self.text = ThemeText(embedder)
        self.style = StyleClassifier(embedder)
        self.action = ActionClassifier(embedder)
        self.cache = ThemeCache()
        self._nsfw_classifier = None
        self._nsfw_checked = False
        self._explicit_scorer = ExplicitNsfwScorer(embedder)
        self.clothing = ClothingColorClassifier(embedder)
        self.text_detector = TextDetector()
        from .photo_content import PhotoContent
        self.photo_content = PhotoContent(embedder, detector, dino)

    def _ensure_nsfw(self, photos: list[Photo], should_cancel=None) -> None:
        """NSFW-ансамбль: Falconsai ViT + zero-shot SigLIP по явным промптам."""
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        signature = nsfw_cache_signature(model_tag)
        todo: list[Photo] = []
        for photo in photos:
            entry = self.cache.get(photo) or {}
            if (
                entry.get("nsfw_sig") == signature
                and "nsfw" in entry
                and "nsfw_score" in entry
            ):
                continue
            todo.append(photo)
        if not todo:
            return

        classifier = None
        if nsfw_available():
            if not self._nsfw_checked:
                self._nsfw_checked = True
                try:
                    self._nsfw_classifier = NsfwClassifier(
                        getattr(self.embedder, "device_pref", "auto")
                    )
                except Exception:
                    log.exception("Не удалось загрузить NSFW-классификатор")
                    self._nsfw_classifier = None
            classifier = self._nsfw_classifier

        if classifier is None:
            for photo in todo:
                entry = self.cache.get(photo) or {}
                zero = self._explicit_scorer.score_photo(photo)
                score = float(zero) if zero is not None else 0.0
                entry.update(
                    nsfw=bool(score >= NSFW_THRESHOLD),
                    nsfw_score=round(score, 4),
                    nsfw_pre_vlm_score=round(score, 4),
                    nsfw_classifier_score=0.0,
                    nsfw_zeroshot_score=(
                        round(float(zero), 4) if zero is not None else None
                    ),
                    nsfw_frame_hits=0,
                    nsfw_frame_count=0,
                    nsfw_sig=signature,
                )
                self.cache.put(photo, entry)
            self.cache.save()
            return

        batch_size = 12
        for start in range(0, len(todo), batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = todo[start : start + batch_size]
            images = []
            owners: list[Photo] = []
            for photo in chunk:
                try:
                    if photo.is_video:
                        # Проверяем кадры клипа (до 12).
                        frames = video_lib.load_frames(
                            photo.path,
                            photo.cache_key,
                            video_lib.auto_frame_count(photo.duration),
                            should_cancel=should_cancel,
                        )
                        if not frames:
                            raise OSError("нет кадров")
                        if len(frames) > MAX_NSFW_FRAMES:
                            picks = [
                                frames[i]
                                for i in np.linspace(
                                    0, len(frames) - 1, MAX_NSFW_FRAMES
                                ).round().astype(int)
                            ]
                        else:
                            picks = list(frames)
                        for image in picks:
                            images.append(image)
                            owners.append(photo)
                    else:
                        images.append(load_rgb(photo.path, 512))
                        owners.append(photo)
                except InterruptedError:
                    raise
                except OSError:
                    continue

            scores = classifier.classify_images(images) if images else []
            grouped: dict[int, list[float]] = {}
            for photo, score in zip(owners, scores):
                grouped.setdefault(id(photo), []).append(float(score))
            for photo in chunk:
                values = grouped.get(id(photo), [])
                if values:
                    model_score, hits = aggregate_frame_scores(values)
                else:
                    model_score, hits = 0.0, 0
                zero = self._explicit_scorer.score_photo(photo)
                if zero is not None:
                    combined = 0.78 * model_score + 0.22 * float(zero)
                else:
                    combined = model_score
                combined = max(0.0, min(1.0, float(combined)))
                entry = self.cache.get(photo) or {}
                entry.update(
                    nsfw=bool(combined >= NSFW_THRESHOLD),
                    nsfw_score=round(combined, 4),
                    nsfw_classifier_score=round(float(model_score), 4),
                    nsfw_pre_vlm_score=round(combined, 4),
                    nsfw_zeroshot_score=(
                        round(float(zero), 4) if zero is not None else None
                    ),
                    nsfw_frame_hits=int(hits),
                    nsfw_frame_count=len(values),
                    nsfw_sig=signature,
                )
                self.cache.put(photo, entry)
            self.cache.save()

    @staticmethod
    def _effective_nsfw(photo: Photo, entry: dict | None) -> float:
        base = float(entry.get("nsfw_score", 0.0)) if entry else 0.0
        adapted = apply_nsfw_adapter(photo, base)
        return float(adapted) if adapted is not None else base

    def _ensure_style(self, photo: Photo) -> dict:
        """Классифицирует стиль и действие по готовым CLIP-эмбеддингам.

        В кэше хранятся базовые вероятности моделей; обучаемый адаптер
        применяется поверх них в _apply_cache, поэтому после дообучения
        не требуется заново гонять тяжёлые модели.
        """
        catalog = get_action_catalog()
        entry = self.cache.get(photo)
        old_style = entry.get("style") if entry else None
        version = int(entry.get("style_ver", 0)) if entry else 0
        is_nsfw = self._effective_nsfw(photo, entry) >= nsfw_threshold_for(
            photo, self.settings
        )
        action_sig = action_cache_signature(catalog.signature, is_nsfw)
        if not photo.is_video:
            action_sig += "|photo-content-v3"
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        action_ready = (
            entry is not None
            and entry.get("action_sig") == action_sig
            and "action" in entry
            and bool(entry.get("action_probs"))
            and "action_branch" in entry
        )
        style_ready = (
            entry is not None
            and version == STYLE_CACHE_VERSION
            and entry.get("semantic_sig") == model_tag
            and old_style in STYLE_LABELS
            and "style_probs" in entry
        )
        if style_ready and action_ready:
            return entry

        if entry is None:
            entry = {}
        base_style_probs = self.style.base_probs(photo)
        if base_style_probs is not None:
            entry["style_probs"] = [
                round(float(value), 5) for value in base_style_probs
            ]
            style, confidence = select_style(base_style_probs)
        else:
            entry.pop("style_probs", None)
            style, confidence = "unknown", 0.0

        if old_style in ANIMATED_STYLES and style not in ANIMATED_STYLES:
            # Данные людей для анимации не считались — пересчитаем.
            for key in ("people", "selfie", "pose", "theme"):
                entry.pop(key, None)

        entry["style"] = style
        entry["style_confidence"] = round(float(confidence), 4)
        entry["style_ver"] = STYLE_CACHE_VERSION
        entry["semantic_sig"] = model_tag
        if style in ANIMATED_STYLES:
            entry.update(
                people=0,
                selfie=False,
                pose="none",
                theme="unknown",
            )

        action_ready = (
            bool(entry.get("action_probs"))
            and entry.get("action_sig") == action_sig
            and "action" in entry
            and "action_branch" in entry
        )
        if not action_ready:
            base_probs, action_branch = self.action.base_probs(
                photo, is_nsfw=is_nsfw
            )
            entry["action_probs"] = [
                round(float(value), 5) for value in base_probs
            ]
            entry["action_branch"] = action_branch
            class_ids = tuple(catalog.ids) + ("unknown",)
            action, action_confidence, extras = select_action_labels(
                base_probs, class_ids, action_branch
            )
            entry["action"] = action
            entry["action_confidence"] = round(float(action_confidence), 4)
            entry["extra_actions"] = list(extras)
            entry["action_sig"] = action_sig

        self.cache.put(photo, entry)
        return entry

    def _ensure_clothing(self, photos: list[Photo], should_cancel=None) -> None:
        """Цвет одежды (верх/низ) zero-shot по уже готовым SigLIP-эмбеддингам."""
        signature = ""
        todo: list[Photo] = []
        try:
            self.clothing.ensure()
            signature = str(getattr(self.clothing, "signature", ""))
        except Exception:
            log.exception("Не удалось подготовить классификатор цвета одежды")
            return
        if not signature:
            return
        for photo in photos:
            entry = self.cache.get(photo) or {}
            if entry.get("clothing_sig") == signature:
                continue
            todo.append(photo)
        if not todo:
            return
        done = 0
        for photo in todo:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            entry = self.cache.get(photo) or {}
            result = self.clothing.classify(
                photo,
                theme=str(entry.get("theme", "unknown") or ""),
                people_count=int(entry.get("people", 0) or 0),
            )
            entry.update(
                clothing_upper=str(result.get("clothing_upper", "")),
                clothing_upper_confidence=float(result.get("clothing_upper_confidence",0.)),
                clothing_lower_confidence=float(result.get("clothing_lower_confidence",0.)),
                clothing_lower=str(result.get("clothing_lower", "")),
                clothing_color=str(result.get("clothing_color", "")),
                clothing_color_label=str(
                    result.get("clothing_color_label", "—")
                ),
                clothing_confidence=float(
                    result.get("clothing_confidence", 0.0) or 0.0
                ),
                clothing_sig=signature,
            )
            self.cache.put(photo, entry)
            done += 1
            if done % 32 == 0:
                self.cache.save()
        self.cache.save()
        log.info("Цвет одежды определён: файлов=%d", done)

    def _ensure_text(self, photos: list[Photo], should_cancel=None) -> None:
        """Определить фото/кадры с текстом (эвристика по компонентам букв)."""
        if not getattr(getattr(self, "settings", None), "split_by_text", True):
            clear_text_flags(photos)
            return
        signature = f"text-v1|{getattr(self.text_detector, 'signature', '1')}"
        todo: list[Photo] = []
        for photo in photos:
            entry = self.cache.get(photo) or {}
            if entry.get("text_sig") == signature:
                continue
            todo.append(photo)
        if not todo:
            return
        done = 0
        text_count = 0
        for photo in todo:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            entry = self.cache.get(photo) or {}
            try:
                result = self.text_detector.classify(photo)
            except Exception:
                log.exception("Ошибка определения текста: %s", photo.path.name)
                result = {
                    "has_text": False,
                    "text_score": 0.0,
                    "text_lines": 0,
                    "text_components": 0,
                }
            has_text = bool(result.get("has_text", False))
            if has_text:
                text_count += 1
            entry.update(
                has_text=has_text,
                text_score=float(result.get("text_score", 0.0) or 0.0),
                text_lines=int(result.get("text_lines", 0) or 0),
                text_components=int(result.get("text_components", 0) or 0),
                text_sig=signature,
            )
            self.cache.put(photo, entry)
            done += 1
            if done % 32 == 0:
                self.cache.save()
        self.cache.save()
        log.info("Текст на фото определён: проверено=%d, с текстом=%d", done, text_count)

    def _ensure_vlm(self, photos: list[Photo], should_cancel=None, progress=None) -> int | None:
        """Второй уровень: Qwen3.5-9B-Uncensored для спорных NSFW-файлов."""
        settings = self.settings
        if settings is None or not bool(getattr(settings, "vlm_enabled", False)):
            return
        client = get_vlm_client(settings)
        ok, message = vlm_status(
            bool(getattr(settings, "vlm_enabled", True)),
            str(getattr(settings, "vlm_model_path", "")),
            str(getattr(settings, "vlm_mmproj_path", "")),
            str(getattr(settings, "vlm_server_path", "")),
        )
        if not ok:
            log.info("VLM-проверка пропущена: %s", message)
            return
        low = float(getattr(settings, "vlm_nsfw_low", 0.25))
        high = float(getattr(settings, "vlm_nsfw_high", 0.75))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        signature = f"{getattr(client, 'signature', '')}|{get_action_catalog().signature}|{nsfw_cache_signature(model_tag)}"
        borderline: list[Photo] = []
        extended: list[Photo] = []
        verify_color = bool(getattr(settings, "vlm_verify_color", True))
        verify_action = bool(getattr(settings, "vlm_verify_action", True))
        extended_limit = max(
            0, int(getattr(settings, "vlm_extended_limit", 60) or 0)
        )
        for photo in photos:
            entry = self.cache.get(photo) or {}
            if entry.get("vlm_sig") == signature:
                continue
            score = float(entry.get("nsfw_score", 0.0))
            manual_label = bool(getattr(photo, "manual_labels", False))
            if low <= score <= high and not manual_label:
                borderline.append(photo)
                continue
            theme_value = str(entry.get("theme", "unknown") or "")
            style_value = str(entry.get("style", "") or "")
            people = int(entry.get("people", 0) or 0)
            reason = False
            if (
                verify_color
                and not entry.get("clothing_color")
                and theme_value != "no_people"
                and (
                    people > 0
                    or style_value in ("anime", "cartoon", "cgi")
                )
            ):
                reason = True
            if not reason and verify_action and not manual_label:
                action_value = str(entry.get("action", "unknown") or "")
                action_conf = float(
                    entry.get("action_confidence", 0.0) or 0.0
                )
                if photo.is_video:
                    if action_value in ("", "unknown") or action_conf < 0.30:
                        reason = True
                elif (
                    action_value in ("", "unknown")
                    and theme_value != "no_people"
                ):
                    reason = True
            if reason:
                extended.append(photo)
        if extended_limit > 0:
            extended = extended[:extended_limit]
        else:
            extended = []
        candidates = borderline + extended
        if not candidates:
            return
        # Даём VLM шанс восстановиться после временной ошибки в прошлом запуске.
        if hasattr(client, "failed_reason"):
            client.failed_reason = ""
        catalog = get_action_catalog()
        action_ids = list(catalog.ids)
        log.info(
            "VLM-проверка: спорных NSFW=%d, неуверенный цвет/действие=%d "
            "(диапазон NSFW %.2f–%.2f)",
            len(borderline),
            len(extended),
            low,
            high,
        )
        done = 0
        if progress:
            progress(0, len(candidates))
        for photo in candidates:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            result = client.classify_media(
                photo.path,
                is_video=photo.is_video,
                cache_key=photo.cache_key,
                action_ids=action_ids,
                should_cancel=should_cancel,
            )
            if result is None:
                log.info(
                    "VLM-проверка остановлена: %s",
                    getattr(client, "failed_reason", "нет ответа"),
                )
                self.cache.save()
                raise RuntimeError(getattr(client, "failed_reason", "") or "VLM не вернул ответ")
            entry = self.cache.get(photo) or {}
            base = float(entry.get("nsfw_pre_vlm_score", entry.get("nsfw_score", 0.0)))
            vlm_score = float(result.get("nsfw_score", 0.5))
            confidence = float(result.get("confidence", 0.5))
            weight = 0.25 + 0.35 * max(0.0, min(1.0, confidence))
            combined = (1.0 - weight) * base + weight * vlm_score
            combined = max(0.0, min(1.0, combined))
            entry.update(
                nsfw_pre_vlm_score=base,
                nsfw=bool(combined >= NSFW_THRESHOLD),
                nsfw_score=round(combined, 4),
                nsfw_vlm_score=round(vlm_score, 4),
                nsfw_vlm_confidence=round(confidence, 4),
                vlm_style=str(result.get("style") or ""),
                vlm_action=str(result.get("action") or "unknown"),
                vlm_detail=str(result.get("action_detail") or ""),
                vlm_view=str(result.get("view") or ""),
                vlm_confidence=round(confidence, 4),
                vlm_reason=str(result.get("reason") or ""),
                vlm_sig=signature,
            )
            if confidence >= 0.50:
                vlm_upper = str(result.get("clothing_upper") or "")
                vlm_lower = str(result.get("clothing_lower") or "")
                if vlm_upper or vlm_lower:
                    color_code, color_label = combine_clothing_colors(
                        vlm_upper, vlm_lower
                    )
                    if color_code:
                        entry.update(
                            clothing_upper=vlm_upper,
                            clothing_lower=vlm_lower,
                            clothing_color=color_code,
                            clothing_color_label=color_label,
                            clothing_confidence=round(
                                max(
                                    float(
                                        entry.get("clothing_confidence", 0.0)
                                        or 0.0
                                    ),
                                    confidence,
                                ),
                                4,
                            ),
                        )
            self.cache.put(photo, entry)
            done += 1
            if progress:
                progress(done, len(candidates))
            if done % 8 == 0:
                self.cache.save()
        self.cache.save()
        return done

    def analyze(self, photos: list[Photo], progress=None, should_cancel=None) -> None:
        if not photos:
            return

        if hasattr(self, "photo_content"):
            self.photo_content.ensure(photos, should_cancel)
            for photo in photos:
                if not photo.is_video and photo.content_embedding is not None:
                    entry = self.cache.get(photo) or {}
                    if entry.get("photo_content_sig") != "v7":
                        for key in ("people", "theme", "pose", "clothing_sig"):
                            entry.pop(key, None)
                        entry["photo_content_sig"] = "v7"
                        self.cache.put(photo, entry)
        # Сначала отдельная NSFW-проверка: от неё зависит, по каким классам
        # (обычным или NSFW) классифицировать действие видео.
        self._ensure_nsfw(photos, should_cancel)

        for photo in photos:
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            self._ensure_style(photo)
        # Сохраняем стиль/действия сразу: даже если отменить сканирование
        # на следующем этапе, эта часть уже не потеряется.
        self.cache.save()

        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        todo: list[Photo] = []
        for photo in photos:
            entry = self.cache.get(photo) or {}
            if entry.get("style") in ANIMATED_STYLES:
                continue
            if (
                entry.get("semantic_sig") != model_tag
                or "people" not in entry
                or "theme" not in entry
                or int(entry.get("people", -1)) < 0
            ):
                todo.append(photo)

        known = len(photos) - len(todo)
        done = 0
        if todo:
            self.text._ensure()
            self.detector.load()
        batch_size = (
            12
            if getattr(self.detector.device, "type", "") == "cuda"
            else 6
        )
        for start in range(0, len(todo), batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = todo[start : start + batch_size]
            images = []
            owners: list[Photo] = []
            for photo in chunk:
                try:
                    if photo.is_video:
                        frames = video_lib.load_frames(
                            photo.path, photo.cache_key, 3, should_cancel=should_cancel
                        )
                        selected = video_lib.select_stable_frames(frames, 7)
                        if not selected:
                            raise OSError("нет кадров")
                        picks = [
                            selected[i]
                            for i in np.linspace(
                                0, len(selected) - 1, min(3, len(selected))
                            ).round().astype(int)
                        ]
                        for image in picks:
                            images.append(image)
                            owners.append(photo)
                    else:
                        images.append(load_rgb(photo.path, 800))
                        owners.append(photo)
                except InterruptedError:
                    raise
                except OSError:
                    continue

            if owners and all(not p.is_video and p.content_embedding is not None for p in owners):
                counts = [len(p.person_boxes) for p in owners]
            else:
                counts = self.detector.count_people(images) if images else []
            grouped: dict[int, list[int]] = {}
            order: list[Photo] = []
            for photo, count in zip(owners, counts):
                key = id(photo)
                grouped.setdefault(key, []).append(int(count))
                if all(id(item) != key for item in order):
                    order.append(photo)

            for photo in order:
                people = len(photo.person_boxes) if not photo.is_video and photo.content_embedding is not None else max(grouped.get(id(photo), [0]))
                if photo.is_video:
                    theme, selfie, pose = _classify_video(photo, people, self.text)
                else:
                    theme, selfie, pose = _classify_theme(photo, people, self.text)
                entry = self.cache.get(photo) or {}
                entry.update(
                    people=int(people),
                    selfie=bool(selfie),
                    pose=pose,
                    theme=theme,
                )
                entry.setdefault("style", "unknown")
                entry.setdefault("style_confidence", 0.0)
                entry["style_ver"] = STYLE_CACHE_VERSION
                entry["semantic_sig"] = model_tag
                entry.setdefault("action", "unknown")
                entry.setdefault("action_confidence", 0.0)
                entry.setdefault("extra_actions", [])
                entry.setdefault(
                    "action_sig",
                    action_cache_signature(
                        get_action_catalog().signature,
                        bool(entry.get("nsfw", False)),
                    ),
                )
                self.cache.put(photo, entry)

            # Промежуточное сохранение после каждой партии: при отмене
            # обработанные файлы не придётся анализировать заново.
            self.cache.save()
            done += len(chunk)
            if progress:
                progress(known + done, len(photos))

        self._ensure_clothing(photos, should_cancel)
        self._ensure_text(photos, should_cancel)
        self.cache.save()
        self._apply_cache(photos)

    def _apply_cache(self, photos: list[Photo]) -> None:
        from .recognition import saved_labels, apply_saved_labels, prefer_vlm
        manual = saved_labels()
        catalog = get_action_catalog()
        action_class_ids = tuple(catalog.ids) + ("unknown",)
        action_ids = set(catalog.ids)
        facets = get_facets()
        view_ids = {str(item.get("id", "")) for item in facets.views}
        for photo in photos:
            data = self.cache.get(photo) or {}
            photo.people_count = int(data.get("people", 0))
            photo.selfie = bool(data.get("selfie", False))
            photo.pose = str(data.get("pose", "none"))
            photo.theme = str(data.get("theme", "unknown"))
            photo.theme_label = THEME_LABELS.get(photo.theme, "—")
            photo.pose_label = POSE_LABELS.get(photo.pose, "")

            # Стиль: базовые вероятности + обучаемый адаптер.
            base_style = data.get("style_probs")
            photo.style_probs = None
            photo.style_base_probs = None
            style_done = False
            if isinstance(base_style, list) and len(base_style) == len(STYLE_IDS):
                try:
                    base_arr = np.asarray(base_style, dtype=np.float32)
                    photo.style_base_probs = base_arr.copy()
                    probs = base_arr
                    blended = apply_style_adapter(photo, base_arr)
                    if blended is not None:
                        probs = blended
                    probs = np.asarray(probs, dtype=np.float32)
                    photo.style_probs = probs.copy()
                    style, style_conf = select_style(probs)
                    photo.style = style
                    photo.style_confidence = float(style_conf)
                    style_done = True
                except (TypeError, ValueError):
                    style_done = False
            if not style_done:
                photo.style = str(data.get("style", "unknown"))
                photo.style_confidence = float(
                    data.get("style_confidence", 0.0)
                )
            photo.style_label = STYLE_LABELS.get(photo.style, "—")
            vlm_confidence = float(data.get("vlm_confidence", 0.) or 0.)
            vlm_style = str(data.get("vlm_style") or "unknown")
            if (vlm_style in STYLE_IDS and prefer_vlm(photo.style, photo.style_confidence,
                    vlm_confidence, adapter_alpha_for_task(photo, "style"))):
                photo.style, photo.style_confidence = vlm_style, vlm_confidence
                photo.style_label = STYLE_LABELS[vlm_style]

            # Действие: базовые вероятности + обучаемый адаптер.
            base_action = data.get("action_probs")
            photo.action_probs = None
            photo.action_base_probs = None
            photo.action_branch = str(data.get("action_branch") or "clip_all")
            action_done = False
            if isinstance(base_action, list) and len(base_action) == len(action_class_ids):
                try:
                    base_arr = np.asarray(base_action, dtype=np.float32)
                    photo.action_base_probs = base_arr.copy()
                    probs = base_arr
                    blended = apply_action_adapter(photo, base_arr)
                    if blended is not None:
                        probs = blended
                    probs = np.asarray(probs, dtype=np.float32)
                    photo.action_probs = probs.copy()
                    branch = photo.action_branch
                    action, action_conf, extras = select_action_labels(
                        probs, action_class_ids, branch
                    )
                    photo.action = action
                    photo.action_confidence = float(action_conf)
                    photo.extra_actions = [
                        item for item in extras if item != "unknown"
                    ]
                    action_done = True
                except (TypeError, ValueError):
                    action_done = False
            if not action_done:
                photo.action = str(data.get("action", "unknown"))
                photo.action_confidence = float(
                    data.get("action_confidence", 0.0)
                )
                photo.extra_actions = [
                    str(item) for item in (data.get("extra_actions") or [])
                    if str(item) not in ("", "unknown")
                ]
            vlm_confidence = float(data.get("vlm_confidence", 0.0) or 0.0)
            vlm_action = str(data.get("vlm_action") or "unknown")
            if (
                vlm_action in action_ids
                and prefer_vlm(photo.action, photo.action_confidence, vlm_confidence,
                               adapter_alpha_for_task(photo, "action"))
            ):
                photo.action = vlm_action
                photo.action_confidence = max(
                    float(photo.action_confidence), vlm_confidence
                )
                photo.extra_actions = []
            photo.action_label = catalog.label(photo.action)

            # Поза/подтип действия и ракурс — обучаемые признаки.
            detail = predict_action_detail(photo)
            photo.action_detail = detail[0] if detail is not None else "unknown"
            if facets.detail_info(photo.action, photo.action_detail) is None:
                photo.action_detail = "unknown"
            vlm_detail = str(data.get("vlm_detail") or "")
            if (
                vlm_detail
                and prefer_vlm(photo.action_detail, detail[1] if detail else 0., vlm_confidence,
                               adapter_alpha_for_task(photo, "detail"))
                and facets.detail_info(photo.action, vlm_detail) is not None
            ):
                photo.action_detail = vlm_detail
            photo.action_detail_label = facets.detail_label(
                photo.action, photo.action_detail
            )
            view = predict_view(photo)
            photo.view = view[0] if view is not None else "unknown"
            vlm_view = str(data.get("vlm_view") or "")
            if (vlm_view in view_ids and prefer_vlm(photo.view, view[1] if view else 0.,
                    vlm_confidence, adapter_alpha_for_task(photo, "view"))):
                photo.view = vlm_view
            photo.view_label = facets.view_label(photo.view)
            photo.clothing_upper = str(data.get("clothing_upper") or "")
            photo.clothing_upper_confidence=float(data.get("clothing_upper_confidence",0.))
            photo.clothing_lower_confidence=float(data.get("clothing_lower_confidence",0.))
            photo.clothing_lower = str(data.get("clothing_lower") or "")
            photo.clothing_color = str(data.get("clothing_color") or "")
            photo.clothing_color_label = str(
                data.get("clothing_color_label") or "—"
            )
            photo.clothing_confidence = float(
                data.get("clothing_confidence", 0.0) or 0.0
            )
            photo.has_text = bool(data.get("has_text", False))
            photo.text_score = float(data.get("text_score", 0.0) or 0.0)
            photo.text_lines = int(data.get("text_lines", 0) or 0)
            photo.text_signature = str(data.get("text_sig", ""))

            # NSFW: ансамбль (Falconsai + zero-shot + VLM) + обучаемый адаптер.
            base_score = float(data.get("nsfw_score", 0.0))
            photo.nsfw_base_score = base_score
            photo.nsfw_model_score = float(
                data.get("nsfw_classifier_score", base_score)
            )
            zero = data.get("nsfw_zeroshot_score")
            photo.nsfw_zeroshot_score = (
                float(zero) if zero is not None else None
            )
            vlm_score = data.get("nsfw_vlm_score")
            photo.nsfw_vlm_score = (
                float(vlm_score) if vlm_score is not None else None
            )
            photo.nsfw_vlm_confidence = vlm_confidence
            photo.nsfw_vlm_reason = str(data.get("vlm_reason") or "")
            adapted_score = apply_nsfw_adapter(photo, base_score)
            score = float(adapted_score) if adapted_score is not None else base_score
            if "nsfw_score" not in data and data.get("nsfw"):
                score = 1.0
            photo.nsfw_score = score
            threshold = nsfw_threshold_for(photo, getattr(self, "settings", None))
            photo.nsfw_threshold = float(threshold)
            photo.nsfw = bool(score >= threshold)
            photo.adapter_alpha = float(adapter_alpha_for_photo(photo))
            if apply_saved_labels(photo, manual):
                photo.nsfw_threshold = nsfw_threshold_for(photo, getattr(self, "settings", None))
            if photo.style in ANIMATED_STYLES:
                photo.people_count, photo.selfie, photo.pose = 0, False, "none"
                photo.theme, photo.theme_label, photo.pose_label = "unknown", "—", ""
        if not getattr(getattr(self, "settings", None), "split_by_text", True):
            clear_text_flags(photos)


def _group_label(theme: str, pose: str) -> str:
    label = THEME_LABELS.get(theme, "—")
    if theme not in ("no_people", "unknown") and pose in (
        "back",
        "side",
        "lying",
        "upside_down",
    ):
        label = f"{label} · {POSE_LABELS[pose]}"
    return label


def _dominant_pose(group: list[int], photos: list[Photo]) -> str:
    poses = Counter(photos[i].pose for i in group)
    poses.pop("none", None)
    poses.pop("unknown", None)
    if not poses:
        return "front"
    return poses.most_common(1)[0][0]


def _photo_style(photo: Photo) -> str:
    return photo.style or "unknown"


def _photo_action(photo: Photo) -> str:
    if not photo.is_video and photo.content_embedding is not None and not photo.manual_labels:
        return "unknown"  # Automatic photo actions contribute to distance, not brittle hard partitions.
    return photo.action or "unknown"


# Below this confidence an automatic video action must not split a visual group.
HARD_VIDEO_ACTION_CONFIDENCE = 0.55


def _cluster_actions(group: list[int], photos: list[Photo]) -> dict[int, str]:
    """Действия для деления группы: неуверенные видео следуют за большинством."""
    result = {index: _photo_action(photos[index]) for index in group}
    soft = [
        index for index in group
        if photos[index].is_video and not photos[index].manual_labels
        and float(photos[index].action_confidence) < HARD_VIDEO_ACTION_CONFIDENCE
    ]
    if not soft:
        return result
    known = [i for i in group if photos[i].is_video and result[i] != "unknown"]
    firm = [i for i in known if i not in set(soft)]
    votes: Counter = Counter()
    for index in firm or known:
        votes[result[index]] += 1.0 if firm else max(
            0.01, float(photos[index].action_confidence)
        )
    dominant = votes.most_common(1)[0][0] if votes else "unknown"
    result.update({index: dominant for index in soft})
    return result


def _hint_join(*parts: str) -> str:
    return "_".join(part for part in parts if part and part != "unknown")


def _photo_nsfw(photo: Photo) -> bool:
    return bool(getattr(photo, "nsfw", False))


def _group_nsfw_score(group: list[int], photos: list[Photo]) -> float:
    if not group:
        return 0.0
    return max(float(getattr(photos[i], "nsfw_score", 0.0)) for i in group)


def _theme_split_sets(
    group: list[int],
    medoid: int,
    style: str,
    action: str,
    nsfw: bool,
    photos: list[Photo],
    embeddings: np.ndarray,
    min_size: int,
    min_video_size: int | None = None,
) -> list[PhotoSet]:
    """Делит одну стиле-действенную группу кластера по теме людей."""
    style_label = STYLE_LABELS.get(style, "—")
    action_label = get_action_catalog().label(action)
    nsfw_score = _group_nsfw_score(group, photos)
    theme_groups: dict[str, list[int]] = {}
    for index in group:
        theme_groups.setdefault(photos[index].theme, []).append(index)

    if len(theme_groups) > 1 and all(
        len(part) >= required_min_size(part, photos, min_size, min_video_size)
        for part in theme_groups.values()
    ):
        result = []
        for theme, part in theme_groups.items():
            part.sort()
            result.append(
                PhotoSet(
                    members=part,
                    medoid=compute_medoid(part, embeddings),
                    theme=theme,
                    theme_label=_group_label(theme, _dominant_pose(part, photos)),
                    style=style,
                    style_label=style_label,
                    action=action,
                    action_label=action_label,
                    nsfw=nsfw,
                    nsfw_score=_group_nsfw_score(part, photos),
                )
            )
        return result

    dominant = (
        max(theme_groups, key=lambda key: len(theme_groups[key]))
        if theme_groups
        else "unknown"
    )
    return [
        PhotoSet(
            members=list(group),
            medoid=medoid,
            theme=dominant,
            theme_label=_group_label(dominant, _dominant_pose(group, photos)),
            style=style,
            style_label=style_label,
            action=action,
            action_label=action_label,
            nsfw=nsfw,
            nsfw_score=nsfw_score,
        )
    ]


def _video_color_groups(
    groups: dict[str, list[int]],
    photos: list[Photo],
    min_size: int,
    min_video_size: int | None,
    visual: bool,
) -> dict[str, list[int]]:
    """Отделить крупные цвета, а неизвестные и редкие оставить вместе."""
    large = {
        code: members for code, members in groups.items()
        if code and len(members) >= required_min_size(
            members, photos, min_size, min_video_size
        )
    }
    rest = [i for code, members in groups.items() if code not in large for i in members]
    if not large or not rest:
        return large or {"": rest}
    if visual or len(rest) < required_min_size(rest, photos, min_size, min_video_size):
        only_unknown = all(not code for code in groups if code not in large)
        if visual or only_unknown:
            biggest = max(large, key=lambda code: (len(large[code]), code))
            large[biggest] = large[biggest] + rest
            return large
    large[""] = rest
    return large


def _split_sets_by_clothing_color(
    sets: list[PhotoSet],
    photos: list[Photo],
    embeddings: np.ndarray,
    min_size: int,
    min_video_size: int | None,
    enabled: bool,
    visual_sets: int = 0,
) -> tuple[list[PhotoSet], list[int]]:
    """Разделить готовые сеты по цвету одежды (верх/низ).

    Маленькие цветовые подгруппы не смешиваются с другими цветами, а уходят
    в остатки («Вне сетов»), где их можно объединить вручную.

    Для сетов с видео цвет определяется по целому кадру и ненадёжен, поэтому
    отделяются только цвета, которых хватает на свой сет, а остальные видео
    остаются вместе. Первые ``visual_sets`` сетов собраны по похожести: в них
    видео редкого цвета не выбрасываются.
    """
    result: list[PhotoSet] = []
    leftovers: list[int] = []
    for position, photo_set in enumerate(sets):
        set_color_fields_from_photos(photo_set, photos)
        if enabled and photo_set.members and all(not photos[i].is_video and photos[i].content_embedding is not None for i in photo_set.members):
            result.append(photo_set)
            continue
        if not enabled:
            result.append(photo_set)
            continue
        groups: dict[str, list[int]] = {}
        for index in photo_set.members:
            code = str(getattr(photos[index], "clothing_color", "") or "")
            groups.setdefault(code, []).append(index)
        if any(photos[index].is_video for index in photo_set.members):
            groups = _video_color_groups(
                groups, photos, min_size, min_video_size, position < visual_sets
            )
        if len(groups) <= 1:
            result.append(photo_set)
            continue
        for code, members in sorted(
            groups.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            members = sorted(members)
            if len(members) < required_min_size(
                members, photos, min_size, min_video_size
            ):
                leftovers.extend(members)
                continue
            if len(members) == len(photo_set.members):
                part = photo_set
            else:
                medoid = (
                    photo_set.medoid
                    if photo_set.medoid in members
                    else compute_medoid(members, embeddings)
                )
                part = PhotoSet(
                    members=members,
                    medoid=medoid,
                    name=photo_set.name,
                    auto_name=photo_set.auto_name,
                    theme=photo_set.theme,
                    theme_label=photo_set.theme_label,
                    style=photo_set.style,
                    style_label=photo_set.style_label,
                    action=photo_set.action,
                    action_label=photo_set.action_label,
                    detail=photo_set.detail,
                    detail_label=photo_set.detail_label,
                    view=photo_set.view,
                    view_label=photo_set.view_label,
                    nsfw=photo_set.nsfw,
                    nsfw_score=photo_set.nsfw_score,
                    name_hint=photo_set.name_hint,
                )
            set_color_fields_from_photos(part, photos)
            result.append(part)
    return result, leftovers


def split_sets_by_text(
    sets: list[PhotoSet],
    photos: list[Photo],
    embeddings: np.ndarray,
    min_size: int,
    min_video_size: int | None,
    enabled: bool = True,
) -> tuple[list[PhotoSet], list[int]]:
    """Отделить фото/видео с текстом в самостоятельные сеты (suffix _text)."""
    result: list[PhotoSet] = []
    leftovers: list[int] = []
    for photo_set in sets:
        has_flags = {
            index: bool(getattr(photos[index], "has_text", False))
            for index in photo_set.members
        }
        text_members = [
            index for index in photo_set.members if has_flags[index]
        ]
        plain_members = [
            index for index in photo_set.members if not has_flags[index]
        ]
        if not enabled:
            photo_set.has_text = bool(text_members)
            result.append(photo_set)
            continue
        if not text_members or not plain_members:
            photo_set.has_text = bool(text_members)
            result.append(photo_set)
            continue
        for members, is_text in (
            (plain_members, False),
            (text_members, True),
        ):
            if len(members) < required_min_size(
                members, photos, min_size, min_video_size
            ):
                leftovers.extend(members)
                continue
            if len(members) == len(photo_set.members):
                part = photo_set
            else:
                medoid = (
                    photo_set.medoid
                    if photo_set.medoid in members
                    else compute_medoid(members, embeddings)
                )
                part = PhotoSet(
                    members=sorted(members),
                    medoid=medoid,
                    name=photo_set.name,
                    auto_name=photo_set.auto_name,
                    theme=photo_set.theme,
                    theme_label=photo_set.theme_label,
                    style=photo_set.style,
                    style_label=photo_set.style_label,
                    action=photo_set.action,
                    action_label=photo_set.action_label,
                    detail=photo_set.detail,
                    detail_label=photo_set.detail_label,
                    view=photo_set.view,
                    view_label=photo_set.view_label,
                    clothing_color=photo_set.clothing_color,
                    clothing_color_label=photo_set.clothing_color_label,
                    has_text=is_text,
                    nsfw=photo_set.nsfw,
                    nsfw_score=photo_set.nsfw_score,
                    name_hint=photo_set.name_hint,
                )
            part.has_text = is_text
            result.append(part)
    return result, leftovers


def refine_sets(
    members_list: list[list[int]],
    medoids: list[int],
    leftovers: list[int],
    photos: list[Photo],
    embeddings: np.ndarray,
    min_size: int,
    use_themes: bool,
    min_video_size: int | None = None,
    split_by_color: bool = True,
) -> tuple[list[PhotoSet], list[int]]:
    """Делит кластеры по стилю, действию и теме, собирает сеты из остатков.

    Стиль и действие видео — жёсткие границы: живое видео, аниме, мультфильм
    и 3D-анимация не смешиваются, а видео с разными действиями расходятся по
    разным сетам. Слишком маленькие группы уходят в остатки, где могут
    объединиться с такой же группой из других мест.
    """
    available = sorted(set(leftovers).union(*(set(group) for group in members_list)))
    modern = [i for i in available if not photos[i].is_video and photos[i].content_embedding is not None]
    if use_themes and modern:
        from .content_sets import two_stage_sets
        modern_sets, modern_left = two_stage_sets(photos, modern, min_size)
        removed = set(modern)
        legacy_groups = [[i for i in group if i not in removed] for group in members_list]
        legacy_groups = [group for group in legacy_groups if group]
        legacy_left = [i for i in leftovers if i not in removed]
        if legacy_groups or legacy_left:
            other, other_left = refine_sets(legacy_groups, [compute_medoid(g,embeddings) for g in legacy_groups],
                                            legacy_left,photos,embeddings,min_size,use_themes,min_video_size,split_by_color)
            return modern_sets + other, sorted(modern_left + other_left)
        return modern_sets, modern_left

    catalog = get_action_catalog()
    result: list[PhotoSet] = []

    def needed(group: list[int]) -> int:
        return required_min_size(group, photos, min_size, min_video_size)

    if not use_themes:
        for members, medoid in zip(members_list, medoids):
            result.append(
                PhotoSet(
                    members=list(members),
                    medoid=medoid,
                    theme="unknown",
                    theme_label="—",
                )
            )
        return result, list(leftovers)

    remaining = list(leftovers)

    for members, medoid in zip(members_list, medoids):
        by_key: dict[tuple[str, str, bool], list[int]] = {}
        by_kind: dict[tuple[str, bool], list[int]] = {}
        for index in members:
            by_kind.setdefault(
                (_photo_style(photos[index]), _photo_nsfw(photos[index])), []
            ).append(index)
        for (style, nsfw), part in by_kind.items():
            for index, action in _cluster_actions(part, photos).items():
                by_key.setdefault((style, action, nsfw), []).append(index)

        if len(by_key) == 1:
            (style, action, nsfw), group = next(iter(by_key.items()))
            result.extend(
                _theme_split_sets(
                    group,
                    medoid,
                    style,
                    action,
                    nsfw,
                    photos,
                    embeddings,
                    min_size,
                    min_video_size,
                )
            )
            continue

        for (style, action, nsfw), group in sorted(
            by_key.items(), key=lambda item: (-len(item[1]), item[0])
        ):
            if len(group) < needed(group):
                remaining.extend(group)
                continue
            result.extend(
                _theme_split_sets(
                    group,
                    compute_medoid(group, embeddings),
                    style,
                    action,
                    nsfw,
                    photos,
                    embeddings,
                    min_size,
                    min_video_size,
                )
            )

    visual_sets = len(result)

    def take(
        group: list[int],
        theme: str,
        hint: str,
        label: str,
        style: str = "unknown",
        action: str = "unknown",
        nsfw: bool = False,
    ) -> None:
        nonlocal remaining
        group.sort()
        result.append(
            PhotoSet(
                members=group,
                medoid=compute_medoid(group, embeddings),
                theme=theme,
                theme_label=label,
                style=style,
                style_label=STYLE_LABELS.get(style, "—"),
                action=action,
                action_label=catalog.label(action),
                nsfw=nsfw,
                nsfw_score=_group_nsfw_score(group, photos),
                name_hint=hint,
            )
        )
        taken = set(group)
        remaining = [index for index in remaining if index not in taken]

    # Аниме, мультфильмы и 3D-анимация из остатков собираются по стилю,
    # действию и NSFW-признаку.
    for style in ("anime", "cartoon", "cgi"):
        style_left = [
            index for index in remaining if _photo_style(photos[index]) == style
        ]
        if not style_left:
            continue
        actions = [
            action
            for action in catalog.ids
            if any(_photo_action(photos[index]) == action for index in style_left)
        ]
        if any(_photo_action(photos[index]) == "unknown" for index in style_left):
            actions.append("unknown")
        for action in actions:
            for nsfw_flag in (False, True):
                group = [
                    index
                    for index in remaining
                    if _photo_style(photos[index]) == style
                    and _photo_action(photos[index]) == action
                    and _photo_nsfw(photos[index]) == nsfw_flag
                ]
                if len(group) < needed(group):
                    continue
                if action == "unknown":
                    hint = STYLE_NAME_HINTS[style]
                else:
                    hint = _hint_join(STYLE_NAME_HINTS[style], action)
                take(
                    group, "unknown", hint, "—", style, action, nsfw_flag
                )

    styles = []
    for index in remaining:
        style = _photo_style(photos[index])
        if style not in ANIMATED_STYLES and style not in styles:
            styles.append(style)

    for style in styles:
        style_left = [
            index for index in remaining if _photo_style(photos[index]) == style
        ]
        actions = [
            action
            for action in catalog.ids
            if any(_photo_action(photos[index]) == action for index in style_left)
        ]
        if any(_photo_action(photos[index]) == "unknown" for index in style_left):
            actions.append("unknown")

        for action in actions:
            for nsfw_flag in (False, True):
                def pick(theme=None, pose=None) -> list[int]:
                    found = []
                    for index in remaining:
                        if _photo_style(photos[index]) != style:
                            continue
                        if _photo_action(photos[index]) != action:
                            continue
                        if _photo_nsfw(photos[index]) != nsfw_flag:
                            continue
                        if theme is not None and photos[index].theme != theme:
                            continue
                        if pose is not None and photos[index].pose != pose:
                            continue
                        found.append(index)
                    return found

                def hint_for(base: str) -> str:
                    return _hint_join(action, base)

                for theme in ("selfie_group", "selfie", "group"):
                    group = pick(theme=theme)
                    if len(group) >= needed(group):
                        take(
                            group,
                            theme,
                            hint_for(THEME_HINTS[theme]),
                            _group_label(theme, _dominant_pose(group, photos)),
                            style,
                            action,
                            nsfw_flag,
                        )

                for pose in ("back", "side", "lying", "upside_down"):
                    group = pick(pose=pose)
                    if len(group) >= needed(group):
                        take(
                            group,
                            "pose",
                            hint_for(POSE_HINTS[pose]),
                            f"поза: {POSE_LABELS[pose]}",
                            style,
                            action,
                            nsfw_flag,
                        )

                for theme in ("trio", "duo", "solo"):
                    group = pick(theme=theme)
                    if len(group) >= needed(group):
                        take(
                            group,
                            theme,
                            hint_for(THEME_HINTS[theme]),
                            _group_label(theme, _dominant_pose(group, photos)),
                            style,
                            action,
                            nsfw_flag,
                        )

                if action != "unknown":
                    # Видео с действием, но без выраженной темы людей (пейзаж,
                    # без людей и т. п.) собираются в отдельный сет по действию.
                    group = [
                        index
                        for index in remaining
                        if _photo_style(photos[index]) == style
                        and _photo_action(photos[index]) == action
                        and _photo_nsfw(photos[index]) == nsfw_flag
                    ]
                    if len(group) >= needed(group):
                        take(
                            group,
                            "action",
                            action,
                            catalog.label(action),
                            style,
                            action,
                            nsfw_flag,
                        )

    result, color_leftovers = _split_sets_by_clothing_color(
        result,
        photos,
        embeddings,
        min_size,
        min_video_size,
        split_by_color,
        visual_sets,
    )
    remaining.extend(color_leftovers)
    # Reunite compatible photo fragments across former scene clusters.
    candidates = {}
    for index in remaining:
        p = photos[index]
        if p.is_video or p.content_embedding is None:
            continue
        key = (_photo_style(p), _photo_action(p), p.nsfw, "", "", min(p.people_count, 4))
        candidates.setdefault(key, []).append(index)
    from .cluster import find_sets
    taken = set()
    for key, indices in candidates.items():
        if len(indices) < needed(indices):
            continue
        vectors = np.stack([photos[i].content_embedding for i in indices])
        groups, centers, _ = find_sets(vectors, [photos[i] for i in indices], .23,
                                       min_size, False, 0., similarity_weights=None)
        for group, center in zip(groups, centers):
            members = [indices[i] for i in group]
            part = PhotoSet(members=members, medoid=indices[center], style=key[0],
                            style_label=STYLE_LABELS.get(key[0], "—"), action=key[1],
                            action_label=catalog.label(key[1]), nsfw=key[2],
                            nsfw_score=_group_nsfw_score(members, photos),
                            theme=photos[indices[center]].theme,
                            theme_label=photos[indices[center]].theme_label)
            set_color_fields_from_photos(part, photos)
            result.append(part);taken.update(members)
    validated = []
    for part in result:
        if part.members and all(not photos[i].is_video and photos[i].content_embedding is not None for i in part.members):
            indices = part.members
            vectors = np.stack([photos[i].content_embedding for i in indices])
            groups, centers, rejected = find_sets(vectors, [photos[i] for i in indices], .23, min_size, False, 0.)
            remaining.extend(indices[i] for i in rejected)
            taken.difference_update(indices[i] for i in rejected)
            for group, center in zip(groups, centers):
                item = replace(part, members=[indices[i] for i in group], medoid=indices[center])
                set_color_fields_from_photos(item, photos)
                validated.append(item)
        else:
            validated.append(part)
    result = validated
    for part in result:
        if part.members and all(not photos[i].is_video and photos[i].content_embedding is not None for i in part.members):
            votes=Counter(photos[i].action for i in part.members if photos[i].action != "unknown")
            part.action=votes.most_common(1)[0][0] if votes else "unknown"
            part.action_label=catalog.label(part.action)
    return result, sorted(set(remaining) - taken)
