from __future__ import annotations

import contextlib
import logging

import numpy as np
from PIL import Image

from .config import CACHE_DIR, local_model_dir
from .embed import _auto_batch_size, _is_cuda_oom, _pick_device

log = logging.getLogger(__name__)

NSFW_MODEL_ID = "Falconsai/nsfw_image_detection"
NSFW_LOCAL_NAME = "nsfw-image-detection"
NSFW_CACHE_VERSION = 4
NSFW_THRESHOLD = 0.50
# Сколько кадров видео проверять NSFW-классификатором (до 12 равномерно).
MAX_NSFW_FRAMES = 12
ZEROSHOT_CACHE = CACHE_DIR / "nsfw_zeroshot_v1.npz"

EXPLICIT_PROMPTS = [
    "explicit pornographic image with nudity and exposed genitals",
    "naked person with exposed breasts or genitals",
    "close-up of exposed genitals",
    "people having explicit sex",
    "pornographic sexual act",
    "topless woman with exposed breasts",
    "nude erotic photo",
    "explicit adult sexual content",
]
SAFE_PROMPTS = [
    "safe for work photo of fully clothed people",
    "ordinary everyday scene without nudity",
    "portrait of a person wearing clothes",
    "family friendly non-sexual photo",
    "landscape or object without people",
    "fashion photo with full clothing",
    "safe anime or cartoon character with clothes",
    "non-sexual sports or work scene",
]


def nsfw_available() -> bool:
    return local_model_dir(NSFW_LOCAL_NAME) is not None


def nsfw_cache_signature(model_tag: str = "") -> str:
    state = "on" if nsfw_available() else "off"
    return (
        f"{NSFW_MODEL_ID}|v{NSFW_CACHE_VERSION}|{state}|"
        f"zeroshot:{model_tag or 'default'}"
    )


def nsfw_threshold_for(photo, settings=None) -> float:
    """Порог NSFW по стилю/типу файла (настройки из вкладки «NSFW»)."""
    if settings is None:
        return float(NSFW_THRESHOLD)
    style = str(getattr(photo, "style", "") or "").lower()
    if style in ("live", "anime", "cartoon", "cgi"):
        value = getattr(settings, f"nsfw_threshold_{style}", None)
        if value is not None:
            return max(0.05, min(0.95, float(value)))
    if bool(getattr(photo, "is_video", False)):
        value = getattr(settings, "nsfw_threshold_video", NSFW_THRESHOLD)
    else:
        value = getattr(settings, "nsfw_threshold_photo", NSFW_THRESHOLD)
    return max(0.05, min(0.95, float(value)))


def aggregate_frame_scores(values: list[float]) -> tuple[float, int]:
    """Устойчивая агрегация NSFW-скоров кадров видео.

    Возвращает (скор, число кадров выше порога). Для 3+ кадров берётся
    среднее top-3, чтобы один случайный кадр не переводил весь клип в NSFW.
    """
    if not values:
        return 0.0, 0
    clean = [max(0.0, min(1.0, float(v))) for v in values]
    hits = sum(1 for value in clean if value >= NSFW_THRESHOLD)
    if len(clean) < 3:
        return float(np.mean(clean)), hits
    top = sorted(clean, reverse=True)[:3]
    return float(np.mean(top)), hits


class ExplicitNsfwScorer:
    """Второй сигнал NSFW: zero-shot SigLIP/CLIP по явным/безопасным промптам."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.centroids: np.ndarray | None = None
        self.signature = ""

    def _ensure(self) -> None:
        if self.centroids is not None:
            return
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        signature = f"nsfw-zeroshot-v1|{model_tag}"
        dim = int(getattr(self.embedder, "dim", 512))
        try:
            with np.load(ZEROSHOT_CACHE, allow_pickle=False) as data:
                vectors = np.asarray(data["v"], dtype=np.float32)
                stored = str(np.asarray(data["sig"]).item())
            if vectors.shape == (2, dim) and stored == signature:
                self.centroids = vectors
                self.signature = signature
                return
        except (OSError, ValueError, KeyError):
            pass
        raw = np.asarray(
            self.embedder.text_embeddings(EXPLICIT_PROMPTS + SAFE_PROMPTS),
            dtype=np.float32,
        )
        pos = raw[: len(EXPLICIT_PROMPTS)].mean(axis=0)
        neg = raw[len(EXPLICIT_PROMPTS) :].mean(axis=0)
        pos = pos / max(float(np.linalg.norm(pos)), 1e-9)
        neg = neg / max(float(np.linalg.norm(neg)), 1e-9)
        self.centroids = np.stack([neg, pos]).astype(np.float32)
        self.signature = signature
        try:
            ZEROSHOT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                ZEROSHOT_CACHE, v=self.centroids, sig=np.array(signature)
            )
        except OSError:
            pass

    def score_photo(self, photo) -> float | None:
        try:
            self._ensure()
            if self.centroids is None:
                return None
            from .style import clip_vectors_for_photo

            vectors = clip_vectors_for_photo(photo)
            if vectors is None or vectors.size == 0:
                return None
            arr = np.asarray(vectors, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
            scale = float(getattr(self.embedder, "similarity_scale", 100.0))
            logits = (arr @ self.centroids.T) * scale
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            pos_probs = exp[:, 1] / exp.sum(axis=1)
            if len(pos_probs) >= 3:
                top = np.sort(pos_probs)[-3:]
                return float(np.mean(top))
            return float(np.mean(pos_probs))
        except Exception:
            log.exception("Не удалось посчитать zero-shot NSFW-скор")
            return None


class NsfwClassifier:
    """Бинарный классификатор normal / nsfw (Falconsai ViT).

    Возвращает вероятность NSFW для каждого изображения. Для видео берётся
    максимум по нескольким кадрам: достаточно одного откровенного кадра.
    """

    def __init__(self, device_pref: str = "auto"):
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
        )

        ref = local_model_dir(NSFW_LOCAL_NAME)
        if not ref:
            raise FileNotFoundError("NSFW classifier weights not found")
        self.device = _pick_device(device_pref)
        self.processor = AutoImageProcessor.from_pretrained(ref)
        self.model = (
            AutoModelForImageClassification.from_pretrained(ref)
            .to(self.device)
            .eval()
        )
        self.nsfw_index = 1
        for index, label in (self.model.config.id2label or {}).items():
            if "nsfw" in str(label).lower():
                self.nsfw_index = int(index)
                break
        log.info(
            "Модель NSFW: %s (labels=%s, index=%d)",
            ref,
            self.model.config.id2label,
            self.nsfw_index,
        )

    def _forward(self, pixel_values) -> np.ndarray:
        import torch

        if self.device.type == "cuda":
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            ctx = contextlib.nullcontext()
        with torch.inference_mode(), ctx:
            logits = self.model(pixel_values=pixel_values).logits.float()
        probs = torch.softmax(logits, dim=-1)[:, self.nsfw_index]
        return probs.cpu().numpy().astype(np.float32)

    def _chunk(self, chunk: list[Image.Image]) -> np.ndarray:
        import torch

        try:
            inputs = self.processor(images=chunk, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            return self._forward(pixel_values)
        except RuntimeError as exc:
            if (
                self.device.type == "cuda"
                and _is_cuda_oom(exc)
                and len(chunk) > 1
            ):
                torch.cuda.empty_cache()
                mid = len(chunk) // 2
                return np.concatenate(
                    [
                        self._chunk(chunk[:mid]),
                        self._chunk(chunk[mid:]),
                    ]
                )
            raise

    def classify_images(self, images: list[Image.Image]) -> list[float]:
        if not images:
            return []
        batch_size = _auto_batch_size(
            self.device, 48 * 1024 * 1024, 24, 64
        )
        result = np.zeros(len(images), dtype=np.float32)
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            result[start : start + len(chunk)] = self._chunk(chunk)
        return [float(value) for value in result]
