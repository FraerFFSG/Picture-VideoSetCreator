from __future__ import annotations

import numpy as np

from .config import CACHE_DIR
from .embed import CLIP_DIM, DINO_DIM

# Стили контента. Классы «аниме», «мультфильм» и «3D-анимация» отделены от
# живого видео, чтобы сеты разных стилей никогда не смешивались.
STYLE_IDS: tuple[str, ...] = ("live", "anime", "cartoon", "cgi")
ANIMATED_STYLES = frozenset({"anime", "cartoon", "cgi"})

STYLE_LABELS = {
    "live": "живое",
    "anime": "аниме",
    "cartoon": "мультфильм",
    "cgi": "3D-анимация",
    "unknown": "—",
}

# Суффикс имени папки сета. У живого видео суффикса нет.
STYLE_SUFFIX = {
    "live": "",
    "anime": "anime",
    "cartoon": "cartoon",
    "cgi": "cgi",
    "unknown": "",
}

# Названия для сетов из остатков, целиком собранных по стилю.
STYLE_NAME_HINTS = {
    "anime": "anime",
    "cartoon": "cartoon",
    "cgi": "cgi",
}

STYLE_CACHE_VERSION = 6
MIN_STYLE_CONFIDENCE = 0.40
MIN_STYLE_MARGIN = 0.08

STYLE_PROMPTS: dict[str, list[str]] = {
    "live": [
        "a real life photograph of real people in a real place",
        "a frame from a live-action video showing real people",
        "a realistic camera photo of a real-world scene",
        "a candid photo taken with a camera of actual people",
    ],
    "anime": [
        "a frame from a Japanese anime series with 2D drawn characters",
        "an anime style illustration with large eyes and cel shading",
        "a screenshot from an anime movie with hand-drawn animation",
        "a Japanese animation drawing of a character",
    ],
    "cartoon": [
        "a frame from a 2D cartoon with simple drawn characters",
        "a colorful western animated cartoon with hand-drawn characters",
        "a classic cartoon illustration with exaggerated cartoon characters",
        "a flat 2D animated cartoon drawing",
    ],
    "cgi": [
        "a frame from a 3D animated movie with computer generated cartoon characters",
        "a 3D CGI render of a stylized animated character",
        "a computer animated 3D cartoon with smooth rendered surfaces",
        "a video game cutscene with 3D computer graphics",
    ],
}

_STYLE_TEXT_CACHE = CACHE_DIR / "style_text_v1.npz"


def _softmax(scores: np.ndarray, scale: float = 100.0) -> np.ndarray:
    scaled = np.asarray(scores, dtype=np.float64) * float(scale)
    scaled -= scaled.max(axis=-1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=-1, keepdims=True)


class StyleText:
    """Текстовые эмбеддинги классов стиля (CLIP zero-shot, кэш на диске)."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.embeddings: np.ndarray | None = None

    def _ensure(self) -> None:
        if self.embeddings is not None:
            return
        dim = int(getattr(self.embedder, "dim", CLIP_DIM))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip")) + "|text-v2"
        expected = (len(STYLE_IDS), dim)
        try:
            data = np.load(_STYLE_TEXT_CACHE)
            vectors = np.asarray(data["v"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if vectors.shape != expected or stored != model_tag:
                raise ValueError("stale")
            self.embeddings = vectors
            return
        except (OSError, ValueError, KeyError):
            pass

        prompts: list[str] = []
        owners: list[int] = []
        for class_index, style_id in enumerate(STYLE_IDS):
            for prompt in STYLE_PROMPTS[style_id]:
                prompts.append(prompt)
                owners.append(class_index)
        raw = np.asarray(self.embedder.text_embeddings(prompts), dtype=np.float32)
        centroids = np.zeros(expected, dtype=np.float32)
        for class_index in range(len(STYLE_IDS)):
            part = raw[np.asarray(owners) == class_index]
            mean = part.mean(axis=0)
            norm = float(np.linalg.norm(mean)) or 1.0
            centroids[class_index] = (mean / norm).astype(np.float32)
        self.embeddings = centroids
        try:
            _STYLE_TEXT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                _STYLE_TEXT_CACHE, v=centroids, sig=np.array(model_tag)
            )
        except OSError:
            pass


def semantic_dim_for_photo(photo, vectors=None) -> int:
    """Размерность смысловой части эмбеддинга (SigLIP 768 или CLIP 512)."""
    dim = int(getattr(photo, "semantic_dim", 0) or 0)
    if dim <= 0 and photo.clip_embedding is not None:
        dim = int(np.asarray(photo.clip_embedding).shape[-1])
    if (
        dim <= 0
        and vectors is not None
        and getattr(vectors, "ndim", 0) == 2
        and vectors.shape[1] > DINO_DIM
    ):
        dim = int(vectors.shape[1] - DINO_DIM)
    return dim if dim > 0 else CLIP_DIM


def clip_vectors_for_photo(photo) -> np.ndarray | None:
    """Смысловые векторы кадров (SigLIP/CLIP): для видео все кадры, для фото один."""
    recognition = getattr(photo, "recognition_vectors", None)
    if photo.is_video and recognition is not None and getattr(recognition, "ndim", 0) == 2:
        return np.asarray(recognition, dtype=np.float32)
    vectors = photo.frame_vectors
    if photo.is_video and vectors is not None and getattr(vectors, "ndim", 0) == 2:
        dim = semantic_dim_for_photo(photo, vectors)
        if vectors.shape[1] >= dim:
            return np.asarray(vectors[:, :dim], dtype=np.float32)
    if photo.clip_embedding is not None:
        return np.asarray(photo.clip_embedding, dtype=np.float32).reshape(1, -1)
    if vectors is not None and getattr(vectors, "ndim", 0) == 2:
        dim = semantic_dim_for_photo(photo, vectors)
        if vectors.shape[1] >= dim:
            return np.asarray(vectors[:, :dim], dtype=np.float32)
    return None


def classify_label_vectors(
    vectors: np.ndarray,
    text_embeddings: np.ndarray,
    class_ids: tuple[str, ...],
    min_confidence: float,
    min_margin: float,
    scale: float = 100.0,
) -> tuple[str, float, np.ndarray]:
    """Zero-shot классификация CLIP-векторов кадров по текстовым классам.

    Вероятности считаются для каждого кадра и усредняются по кадрам. Если
    лучший класс не уверен или почти равен второму, возвращается unknown.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = np.isfinite(arr).all(axis=1) & (norms[:, 0] > 1e-8)
    arr, norms = arr[valid], norms[valid]
    if not len(arr):
        return "unknown", 0., np.zeros(len(class_ids), dtype=np.float32)
    norms[norms == 0] = 1.0
    arr = arr / norms
    text = np.asarray(text_embeddings, dtype=np.float32)
    if text.ndim != 2 or text.shape != (len(class_ids), arr.shape[1]):
        raise ValueError("Число текстовых эмбеддингов должно совпадать со списком классов")
    probs = _softmax(arr @ text.T, scale=scale)
    mean_probs = probs.mean(axis=0)
    order = np.argsort(mean_probs)[::-1]
    top = int(order[0])
    confidence = float(mean_probs[top])
    second = float(mean_probs[int(order[1])]) if len(order) > 1 else 0.0
    if confidence < min_confidence or (confidence - second) < min_margin:
        return "unknown", confidence, mean_probs
    return class_ids[top], confidence, mean_probs


def classify_clip_vectors(
    vectors: np.ndarray,
    text_embeddings: np.ndarray,
    scale: float = 100.0,
) -> tuple[str, float, np.ndarray]:
    """Возвращает (style, confidence, probabilities) по SigLIP/CLIP-векторам."""
    return classify_label_vectors(
        vectors,
        text_embeddings,
        STYLE_IDS,
        MIN_STYLE_CONFIDENCE,
        MIN_STYLE_MARGIN,
        scale=scale,
    )


def select_style(probs: np.ndarray) -> tuple[str, float]:
    arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return "unknown", 0.0
    order = np.argsort(arr)[::-1]
    top = int(order[0])
    confidence = float(arr[top])
    second = float(arr[int(order[1])]) if len(order) > 1 else 0.0
    if (
        confidence < MIN_STYLE_CONFIDENCE
        or (confidence - second) < MIN_STYLE_MARGIN
    ):
        return "unknown", confidence
    if top >= len(STYLE_IDS):
        return "unknown", confidence
    return STYLE_IDS[top], confidence


class StyleClassifier:
    def __init__(self, embedder):
        self.embedder = embedder
        self.text = StyleText(embedder)

    def ensure(self) -> None:
        self.text._ensure()

    def base_probs(self, photo) -> np.ndarray | None:
        """Базовые вероятности стиля по SigLIP/CLIP без обучаемого адаптера."""
        self.text._ensure()
        vectors = clip_vectors_for_photo(photo)
        if vectors is None or self.text.embeddings is None:
            return None
        _style, _confidence, probs = classify_label_vectors(
            vectors,
            self.text.embeddings,
            STYLE_IDS,
            0.0,
            0.0,
            scale=float(getattr(self.embedder, "similarity_scale", 100.0)),
        )
        return np.asarray(probs, dtype=np.float32)

    def classify(
        self,
        photo,
        base_probs: np.ndarray | None = None,
        apply_adapter: bool = True,
    ) -> tuple[str, float]:
        if base_probs is None:
            base_probs = self.base_probs(photo)
        if base_probs is None:
            return "unknown", 0.0
        probs = np.asarray(base_probs, dtype=np.float32)
        if apply_adapter:
            from .training import apply_style_adapter

            blended = apply_style_adapter(photo, probs)
            if blended is not None:
                probs = blended
        return select_style(probs)
