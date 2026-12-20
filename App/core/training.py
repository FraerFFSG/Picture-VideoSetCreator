from __future__ import annotations

import json
import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import CONFIG_DIR
from .file_identity import stat_key
from .action_learning import ActionEnsemble, fit_action_ensemble

log = logging.getLogger(__name__)

TRAINING_DIR = CONFIG_DIR / "training"
EXAMPLES_JSON = TRAINING_DIR / "examples.json"
EMBEDDINGS_NPZ = TRAINING_DIR / "embeddings.npz"
ADAPTER_NPZ = TRAINING_DIR / "adapter.npz"

# Насколько похож кадр на сохранённые пользователем примеры, чтобы применять
# дообученный адаптер. Ниже GATE_LOW — работает базовая модель, выше
# GATE_HIGH — адаптер имеет почти решающий голос.
GATE_LOW = 0.55
GATE_HIGH = 0.88
MAX_ADAPTER_WEIGHT = 0.92

NSFW_CLASSES = ("normal", "nsfw")
MAX_HISTORY_ENTRIES = 50


@dataclass
class ActiveLearningScore:
    score: float = 0.0
    style: float = 0.0
    action: float = 0.0
    nsfw: float = 0.0
    labelled: bool = False


def _normalized_entropy(probs) -> float:
    try:
        arr = np.asarray(probs, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return 1.0
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if arr.size < 2 or total <= 0.0:
        return 1.0 if arr.size < 2 else 0.0
    p = arr / total
    nz = p[p > 0.0]
    entropy = float(-(nz * np.log(nz)).sum())
    scale = math.log(float(arr.size))
    if scale <= 0.0:
        return 0.0
    return max(0.0, min(1.0, entropy / scale))


def _task_uncertainty(probs, confidence: float, value: str) -> float:
    unknown = str(value or "") in ("", "unknown", "none")
    if probs is not None:
        uncertainty = _normalized_entropy(probs)
        if unknown:
            uncertainty = max(uncertainty, 0.65)
        return float(uncertainty)
    if unknown:
        return 1.0
    try:
        conf = float(confidence)
    except (TypeError, ValueError):
        conf = 0.0
    return float(max(0.0, min(1.0, 1.0 - conf)))


def active_learning_score(photo, labelled: bool = False) -> ActiveLearningScore:
    """Насколько файл полезен для ручной разметки (0 — уверенно, 1 — спорно)."""
    style = _task_uncertainty(
        getattr(photo, "style_probs", None),
        float(getattr(photo, "style_confidence", 0.0) or 0.0),
        str(getattr(photo, "style", "unknown") or "unknown"),
    )
    has_action_signal = bool(
        bool(getattr(photo, "is_video", False))
        or getattr(photo, "action_probs", None) is not None
        or str(getattr(photo, "action", "unknown") or "unknown") != "unknown"
    )
    if has_action_signal:
        action = _task_uncertainty(
            getattr(photo, "action_probs", None),
            float(getattr(photo, "action_confidence", 0.0) or 0.0),
            str(getattr(photo, "action", "unknown") or "unknown"),
        )
    else:
        action = 0.0
    try:
        nsfw_score = max(
            0.0, min(1.0, float(getattr(photo, "nsfw_score", 0.0) or 0.0))
        )
    except (TypeError, ValueError):
        nsfw_score = 0.0
    nsfw = 1.0 - abs(nsfw_score - 0.5) * 2.0
    if bool(getattr(photo, "is_video", False)):
        score = 0.35 * style + 0.35 * action + 0.30 * nsfw
    else:
        score = 0.40 * style + 0.25 * action + 0.35 * nsfw
    return ActiveLearningScore(
        score=float(max(0.0, min(1.0, score))),
        style=float(style),
        action=float(action),
        nsfw=float(max(0.0, min(1.0, nsfw))),
        labelled=bool(labelled),
    )


def rank_active_learning(
    photos: list,
    indices: list[int] | None = None,
    labelled_keys: set[str] | None = None,
) -> list[tuple[int, ActiveLearningScore]]:
    """Очередь активного обучения: сначала неразмеченные и самые неуверенные."""
    keys = {str(key) for key in (labelled_keys or set())}
    candidates = list(range(len(photos))) if indices is None else list(indices)
    ranked: list[tuple[int, ActiveLearningScore]] = []
    for index in candidates:
        if not (0 <= index < len(photos)):
            continue
        photo = photos[index]
        labelled = str(getattr(photo, "cache_key", "")) in keys
        info = active_learning_score(photo, labelled=labelled)
        ranked.append((index, info))
    ranked.sort(
        key=lambda pair: (
            1 if pair[1].labelled else 0,
            -pair[1].score,
            pair[0],
        )
    )
    return ranked


def mean_semantic_embedding(photo) -> np.ndarray | None:
    """Усреднённый смысловой эмбеддинг файла (SigLIP/CLIP), L2-нормализованный."""
    if not photo.is_video and photo.clip_embedding is not None:
        vec = np.asarray(photo.clip_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0 and vec.size > 0:
            return (vec / norm).astype(np.float32)
    frame_vectors = getattr(photo, "recognition_vectors", None)
    if frame_vectors is None:
        frame_vectors = photo.frame_vectors
    if frame_vectors is not None and getattr(frame_vectors, "ndim", 0) == 2:
        dim = int(getattr(photo, "semantic_dim", 0) or 0)
        if dim <= 0 and photo.clip_embedding is not None:
            dim = int(np.asarray(photo.clip_embedding).shape[-1])
        if dim <= 0:
            from .embed import CLIP_DIM

            dim = CLIP_DIM
        if frame_vectors.shape[1] >= dim:
            arr = np.asarray(frame_vectors[:, :dim], dtype=np.float32)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
            mean = arr.mean(axis=0)
            norm = float(np.linalg.norm(mean))
            if norm > 0:
                return (mean / norm).astype(np.float32)
    if photo.clip_embedding is not None:
        vec = np.asarray(photo.clip_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            return (vec / norm).astype(np.float32)
    return None


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - arr.max(axis=-1, keepdims=True)
    exp = np.exp(arr)
    return (exp / exp.sum(axis=-1, keepdims=True)).astype(np.float32)


@dataclass
class TaskHead:
    classes: tuple[str, ...]
    weights: np.ndarray  # (classes, dim)
    bias: np.ndarray  # (classes,)
    support: np.ndarray  # (N, dim), normalized
    support_labels: np.ndarray | None = None
    neighbor_weight: float = 0.0
    ensemble: ActionEnsemble | None = None

    def predict(self, embedding: np.ndarray) -> np.ndarray:
        return self.predict_batch(np.asarray(embedding).reshape(1, -1))[0]

    def predict_batch(self, embeddings: np.ndarray) -> np.ndarray:
        if self.ensemble is not None:
            return self.ensemble.predict_batch(embeddings)
        x = np.asarray(embeddings, dtype=np.float32)
        linear = _softmax(x @ self.weights.T + self.bias)
        labels = self.support_labels
        if self.neighbor_weight <= 0 or labels is None or self.support is None or not len(self.support):
            return linear
        labels = np.asarray(labels, dtype=np.int64)
        if labels.shape != (len(self.support),) or np.any(labels < 0) or np.any(labels >= len(self.classes)):
            return linear
        similarity = _normalize_rows(x) @ _normalize_rows(self.support).T
        k = min(5, len(self.support))
        picks = np.argpartition(similarity, -k, axis=1)[:, -k:]
        votes = np.zeros_like(linear)
        for row, indices in enumerate(picks):
            scores = similarity[row, indices]
            weights = np.exp(40.0 * (scores - scores.max()))
            np.add.at(votes[row], labels[indices], weights)
        votes /= np.maximum(votes.sum(axis=1, keepdims=True), 1e-9)
        weight = max(0.0, min(1.0, self.neighbor_weight))
        return ((1.0 - weight) * linear + weight * votes).astype(np.float32)


@dataclass
class TrainingAdapter:
    model_tag: str
    dim: int
    style: TaskHead | None = None
    action: TaskHead | None = None
    nsfw: TaskHead | None = None
    detail: TaskHead | None = None
    view: TaskHead | None = None
    updated: float = 0.0


_ADAPTER: TrainingAdapter | None = None
_ADAPTER_STAMP: tuple[int, int] | None = None


def _current_model_tag() -> str:
    from .config import local_model_dir
    from .embed import CLIP_LOCAL_NAME, SIGLIP_LOCAL_NAME

    if local_model_dir(SIGLIP_LOCAL_NAME):
        return SIGLIP_LOCAL_NAME
    return CLIP_LOCAL_NAME


def _normalize_rows(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def _gate_alpha(embedding: np.ndarray, support: np.ndarray | None) -> float:
    if support is None or len(support) == 0:
        return 0.0
    sim = float(np.max(np.asarray(support) @ embedding))
    if sim <= GATE_LOW:
        return 0.0
    if sim >= GATE_HIGH:
        return float(MAX_ADAPTER_WEIGHT)
    ratio = (sim - GATE_LOW) / (GATE_HIGH - GATE_LOW)
    return float(MAX_ADAPTER_WEIGHT * ratio)


def _blend(
    adapter: TrainingAdapter | None,
    task_name: str,
    photo,
    base_probs: np.ndarray,
    class_ids: tuple[str, ...],
) -> np.ndarray | None:
    if adapter is None:
        return None
    head: TaskHead | None = getattr(adapter, task_name, None)
    if head is None:
        return None
    from .embed import CLIP_DIM, local_model_dir, SIGLIP_LOCAL_NAME

    expected_tag = (
        SIGLIP_LOCAL_NAME
        if local_model_dir(SIGLIP_LOCAL_NAME)
        else "clip-vit-base-patch32"
    )
    if adapter.model_tag != expected_tag:
        return None
    base = np.asarray(base_probs, dtype=np.float32).reshape(-1)
    if base.shape[0] != len(class_ids):
        return None
    embedding = mean_semantic_embedding(photo)
    if embedding is None:
        return None
    if embedding.shape[0] != adapter.dim:
        return None
    alpha = _gate_alpha(embedding, head.support)
    if alpha <= 0.0:
        return None
    head_probs = head.predict(embedding)
    full = np.zeros(len(class_ids), dtype=np.float32)
    index = {name: i for i, name in enumerate(class_ids)}
    for class_name, prob in zip(head.classes, head_probs):
        target = index.get(class_name)
        if target is not None:
            full[target] = float(prob)
    total = float(full.sum())
    if total <= 0.0:
        return None
    full /= total
    base_total = float(base.sum())
    if base_total <= 0.0:
        return full
    base = base / base_total
    covered = [index[name] for name in head.classes if name in index]
    alpha *= float(base[covered].sum())
    blended = (1.0 - alpha) * base + alpha * full
    total = float(blended.sum())
    if total <= 0.0:
        return None
    return (blended / total).astype(np.float32)


def _blend_with_embedding(
    adapter: TrainingAdapter,
    task_name: str,
    embedding: np.ndarray,
    base_probs: np.ndarray,
    class_ids: tuple[str, ...],
    alpha: float | None = None,
) -> np.ndarray | None:
    head: TaskHead | None = getattr(adapter, task_name, None)
    if head is None:
        return None
    if alpha is None:
        alpha = _gate_alpha(embedding, head.support)
    if alpha <= 0.0:
        return None
    base = np.asarray(base_probs, dtype=np.float32).reshape(-1)
    if base.shape[0] != len(class_ids):
        return None
    head_probs = head.predict(embedding)
    full = np.zeros(len(class_ids), dtype=np.float32)
    index = {name: i for i, name in enumerate(class_ids)}
    for class_name, prob in zip(head.classes, head_probs):
        target = index.get(class_name)
        if target is not None:
            full[target] = float(prob)
    total = float(full.sum())
    if total <= 0.0:
        return None
    full /= total
    base_total = float(base.sum())
    if base_total <= 0.0:
        return full
    base = base / base_total
    covered = [index[name] for name in head.classes if name in index]
    alpha *= float(base[covered].sum())
    blended = (1.0 - alpha) * base + alpha * full
    total = float(blended.sum())
    if total <= 0.0:
        return None
    return (blended / total).astype(np.float32)


def _adapter_for_current_model() -> TrainingAdapter | None:
    adapter = get_adapter()
    if adapter is None:
        return None
    from .config import local_model_dir
    from .embed import SIGLIP_LOCAL_NAME

    expected_tag = (
        SIGLIP_LOCAL_NAME
        if local_model_dir(SIGLIP_LOCAL_NAME)
        else "clip-vit-base-patch32"
    )
    if adapter.model_tag != expected_tag:
        return None
    return adapter


def _predict_task(photo, task_name: str) -> tuple[str, float] | None:
    adapter = _adapter_for_current_model()
    if adapter is None:
        return None
    head: TaskHead | None = getattr(adapter, task_name, None)
    if head is None:
        return None
    embedding = mean_semantic_embedding(photo)
    if embedding is None or embedding.shape[0] != adapter.dim:
        return None
    alpha = _gate_alpha(embedding, head.support)
    if alpha < 0.08:
        return None
    probs = head.predict(embedding)
    if probs.size == 0:
        return None
    top = int(np.argmax(probs))
    confidence = float(probs[top])
    if confidence < 0.22:
        return None
    return head.classes[top], confidence


def apply_style_adapter(photo, base_probs: np.ndarray) -> np.ndarray | None:
    from .style import STYLE_IDS

    return _blend(
        _adapter_for_current_model(), "style", photo, base_probs, tuple(STYLE_IDS)
    )


def apply_action_adapter(photo, base_probs: np.ndarray) -> np.ndarray | None:
    from .action import get_action_catalog

    catalog = get_action_catalog()
    class_ids = tuple(catalog.ids) + ("unknown",)
    return _blend(
        _adapter_for_current_model(), "action", photo, base_probs, class_ids
    )


def apply_nsfw_adapter(photo, base_score: float) -> float | None:
    base = np.array([1.0 - float(base_score), float(base_score)], dtype=np.float32)
    blended = _blend(
        _adapter_for_current_model(), "nsfw", photo, base, NSFW_CLASSES
    )
    if blended is None:
        return None
    return float(blended[1])


def predict_action_detail(photo) -> tuple[str, float] | None:
    return _predict_task(photo, "detail")


def predict_view(photo) -> tuple[str, float] | None:
    return _predict_task(photo, "view")


TASKS = ("style", "action", "nsfw", "detail", "view")
TASK_TITLES = {
    "style": "Стиль",
    "action": "Действие",
    "nsfw": "NSFW",
    "detail": "Уточнение",
    "view": "Вид",
}


@dataclass
class TrainingImpact:
    total: int = 0
    affected: int = 0
    head_applied: dict[str, int] = field(default_factory=dict)
    head_changed: dict[str, int] = field(default_factory=dict)
    changes: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        for task in TASKS:
            self.head_applied.setdefault(task, 0)
            self.head_changed.setdefault(task, 0)


def adapter_alpha_for_task(photo, task_name: str) -> float:
    adapter = _adapter_for_current_model()
    if adapter is None:
        return 0.0
    head: TaskHead | None = getattr(adapter, task_name, None)
    if head is None:
        return 0.0
    embedding = mean_semantic_embedding(photo)
    if embedding is None or embedding.shape[0] != adapter.dim:
        return 0.0
    return float(_gate_alpha(embedding, head.support))


def adapter_alpha_for_photo(photo) -> float:
    adapter = _adapter_for_current_model()
    if adapter is None:
        return 0.0
    embedding = mean_semantic_embedding(photo)
    if embedding is None or embedding.shape[0] != adapter.dim:
        return 0.0
    best = 0.0
    for task_name in TASKS:
        head: TaskHead | None = getattr(adapter, task_name, None)
        if head is not None:
            best = max(best, float(_gate_alpha(embedding, head.support)))
    return best


def preview_training_impact(photos: list) -> TrainingImpact:
    """Что изменит текущий адаптер в метках файлов (без записи в кэш)."""
    impact = TrainingImpact(total=len(photos))
    adapter = _adapter_for_current_model()
    if adapter is None:
        return impact
    from .action import get_action_catalog, select_action_labels
    from .facets import get_facets
    from .nsfw import NSFW_THRESHOLD
    from .style import STYLE_IDS, STYLE_LABELS, select_style

    catalog = get_action_catalog()
    class_ids = tuple(catalog.ids) + ("unknown",)
    action_titles = {action_id: catalog.label(action_id) for action_id in catalog.ids}
    facets = get_facets()
    for photo in photos:
        embedding = mean_semantic_embedding(photo)
        if embedding is None or embedding.shape[0] != adapter.dim:
            continue
        alphas = {
            task_name: (
                float(_gate_alpha(embedding, head.support))
                if (head := getattr(adapter, task_name, None)) is not None
                else 0.0
            )
            for task_name in TASKS
        }
        if any(alpha > 0.0 for alpha in alphas.values()):
            impact.affected += 1
        for task_name, alpha in alphas.items():
            if alpha > 0.0:
                impact.head_applied[task_name] += 1

        # Стиль
        base_style = getattr(photo, "style_base_probs", None)
        if base_style is not None and alphas.get("style", 0.0) > 0.0:
            try:
                base_arr = np.asarray(base_style, dtype=np.float32)
                blended = _blend_with_embedding(
                    adapter,
                    "style",
                    embedding,
                    base_arr,
                    tuple(STYLE_IDS),
                    alpha=alphas["style"],
                )
                probs = blended if blended is not None else base_arr
                new_style, _conf = select_style(probs)
                if new_style != photo.style:
                    impact.head_changed["style"] += 1
                    impact.changes.append({
                        "rel": photo.rel,
                        "field": "Стиль",
                        "before": STYLE_LABELS.get(photo.style, photo.style or "—"),
                        "after": STYLE_LABELS.get(new_style, new_style or "—"),
                        "alpha": round(alphas["style"], 2),
                    })
            except (TypeError, ValueError):
                pass

        # Действие
        base_action = getattr(photo, "action_base_probs", None)
        if base_action is not None and alphas.get("action", 0.0) > 0.0:
            try:
                base_arr = np.asarray(base_action, dtype=np.float32)
                blended = _blend_with_embedding(
                    adapter,
                    "action",
                    embedding,
                    base_arr,
                    class_ids,
                    alpha=alphas["action"],
                )
                probs = blended if blended is not None else base_arr
                new_action, _conf, _extras = select_action_labels(
                    probs,
                    class_ids,
                    str(getattr(photo, "action_branch", "clip_all") or "clip_all"),
                )
                if new_action != photo.action:
                    impact.head_changed["action"] += 1
                    impact.changes.append({
                        "rel": photo.rel,
                        "field": "Действие",
                        "before": action_titles.get(photo.action, catalog.label(photo.action)),
                        "after": action_titles.get(new_action, catalog.label(new_action)),
                        "alpha": round(alphas["action"], 2),
                    })
            except (TypeError, ValueError):
                pass

        # NSFW
        if alphas.get("nsfw", 0.0) > 0.0:
            base_score = float(getattr(photo, "nsfw_base_score", 0.0) or 0.0)
            base_pair = np.array(
                [1.0 - base_score, base_score], dtype=np.float32
            )
            blended = _blend_with_embedding(
                adapter,
                "nsfw",
                embedding,
                base_pair,
                NSFW_CLASSES,
                alpha=alphas["nsfw"],
            )
            new_score = float(blended[1]) if blended is not None else base_score
            threshold = float(
                getattr(photo, "nsfw_threshold", NSFW_THRESHOLD)
                or NSFW_THRESHOLD
            )
            old_nsfw = bool(getattr(photo, "nsfw", new_score >= threshold))
            new_nsfw = bool(new_score >= threshold)
            if old_nsfw != new_nsfw:
                impact.head_changed["nsfw"] += 1
                impact.changes.append({
                    "rel": photo.rel,
                    "field": "NSFW",
                    "before": f"{'да' if old_nsfw else 'нет'} ({photo.nsfw_score:.2f})",
                    "after": f"{'да' if new_nsfw else 'нет'} ({new_score:.2f})",
                    "alpha": round(alphas["nsfw"], 2),
                })

        # Уточнение
        if alphas.get("detail", 0.0) >= 0.08:
            head = getattr(adapter, "detail", None)
            new_detail = "unknown"
            if head is not None:
                probs = head.predict(embedding)
                if probs.size:
                    top = int(np.argmax(probs))
                    if float(probs[top]) >= 0.22:
                        new_detail = head.classes[top]
            if new_detail != photo.action_detail and new_detail not in ("", "unknown"):
                impact.head_changed["detail"] += 1
                impact.changes.append({
                    "rel": photo.rel,
                    "field": "Уточнение",
                    "before": facets.detail_label(photo.action, photo.action_detail),
                    "after": facets.detail_label(photo.action, new_detail),
                    "alpha": round(alphas["detail"], 2),
                })

        # Вид
        if alphas.get("view", 0.0) >= 0.08:
            head = getattr(adapter, "view", None)
            new_view = "unknown"
            if head is not None:
                probs = head.predict(embedding)
                if probs.size:
                    top = int(np.argmax(probs))
                    if float(probs[top]) >= 0.22:
                        new_view = head.classes[top]
            if new_view != photo.view and new_view not in ("", "unknown"):
                impact.head_changed["view"] += 1
                impact.changes.append({
                    "rel": photo.rel,
                    "field": "Вид",
                    "before": facets.view_label(photo.view),
                    "after": facets.view_label(new_view),
                    "alpha": round(alphas["view"], 2),
                })
    return impact


def _read_adapter_file(path: Path) -> TrainingAdapter | None:
    if not path.exists():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        model_tag = str(np.asarray(data["model_tag"]).item())
        dim = int(np.asarray(data["dim"]).item())
        updated = float(np.asarray(data["updated"]).item())

        def read_head(prefix: str) -> TaskHead | None:
            key = f"{prefix}_classes"
            if key not in data:
                return None
            classes = tuple(str(x) for x in np.asarray(data[key]).tolist())
            weights = np.asarray(data[f"{prefix}_W"], dtype=np.float32)
            bias = np.asarray(data[f"{prefix}_b"], dtype=np.float32)
            support = np.asarray(data[f"{prefix}_support"], dtype=np.float32)
            labels = np.asarray(data[f"{prefix}_support_labels"], dtype=np.int64) if f"{prefix}_support_labels" in data else None
            mix = float(data[f"{prefix}_neighbor_weight"]) if f"{prefix}_neighbor_weight" in data else 0.0
            ensemble = ActionEnsemble.read(data, prefix, len(classes), dim)
            return TaskHead(classes, weights, bias, support, labels, mix, ensemble)

        return TrainingAdapter(
            model_tag=model_tag,
            dim=dim,
            style=read_head("style"),
            action=read_head("action"),
            nsfw=read_head("nsfw"),
            detail=read_head("detail"),
            view=read_head("view"),
            updated=updated,
        )
    except (OSError, ValueError, KeyError, IndexError) as exc:
        log.warning("Не удалось прочитать обучаемый адаптер: %s", exc)
        return None


def get_adapter(force: bool = False) -> TrainingAdapter | None:
    global _ADAPTER, _ADAPTER_STAMP
    if not ADAPTER_NPZ.exists():
        _ADAPTER = None
        _ADAPTER_STAMP = None
        return None
    try:
        stat = ADAPTER_NPZ.stat()
        stamp = (int(stat.st_mtime_ns), int(stat.st_size))
    except OSError:
        return _ADAPTER
    if not force and _ADAPTER is not None and _ADAPTER_STAMP == stamp:
        return _ADAPTER
    adapter = _read_adapter_file(ADAPTER_NPZ)
    if adapter is not None:
        _ADAPTER = adapter
        _ADAPTER_STAMP = stamp
    return adapter


def reload_adapter() -> TrainingAdapter | None:
    return get_adapter(force=True)


class TrainingStore:
    """Хранит примеры пользователя и обучает лёгкие линейные адаптеры."""

    def __init__(self, directory: Path | str | None = None):
        self.dir = Path(directory) if directory is not None else TRAINING_DIR
        self.examples_path = self.dir / "examples.json"
        self.embeddings_path = self.dir / "embeddings.npz"
        self.adapter_path = self.dir / "adapter.npz"
        self.history_dir = self.dir / "history"
        self.history_index_path = self.history_dir / "index.json"

    def load(self) -> tuple[list[dict], np.ndarray]:
        if not self.examples_path.exists():
            return [], np.zeros((0, 0), dtype=np.float32)
        try:
            data = json.loads(self.examples_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                records = list(data.get("examples") or [])
            elif isinstance(data, list):
                records = list(data)
            else:
                records = []
        except (OSError, ValueError):
            return [], np.zeros((0, 0), dtype=np.float32)
        embeddings = np.zeros((0, 0), dtype=np.float32)
        if self.embeddings_path.exists():
            try:
                arr = np.load(self.embeddings_path, allow_pickle=False)
                embeddings = np.asarray(arr["emb"], dtype=np.float32)
            except (OSError, ValueError, KeyError):
                embeddings = np.zeros((0, 0), dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
            # Потерянное/битое сопоставление — оставляем только записи без
            # эмбеддингов, они будут перезаписаны при новом сохранении.
            return [], np.zeros((0, 0), dtype=np.float32)
        # Keep existing labelled examples associated with unchanged files.
        # History snapshots stay untouched; migrated keys are persisted on save.
        for record in records:
            if not isinstance(record, dict) or len(str(record.get("key", ""))) != 40:
                continue
            try:
                path = Path(record["path"])
                stat = path.stat()
                legacy = f"{record['rel']}|{stat.st_mtime:.0f}|{stat.st_size}"
                if hashlib.sha1(legacy.encode("utf-8")).hexdigest() == record["key"]:
                    record["key"] = stat_key(path)
            except (OSError, KeyError, ValueError, TypeError):
                pass
        return records, embeddings

    def count(self) -> int:
        records, _embeddings = self.load()
        return len(records)

    def example_keys(self) -> set[str]:
        records, _embeddings = self.load()
        return {
            str(record.get("key"))
            for record in records
            if record.get("key")
        }

    # ---------- история изменений обучения ----------

    @staticmethod
    def _labels_of(record: dict | None) -> dict:
        record = record or {}
        return {
            "style": str(record.get("style") or ""),
            "action": str(record.get("action") or ""),
            "action_detail": str(record.get("action_detail") or ""),
            "view": str(record.get("view") or ""),
            "nsfw": bool(record.get("nsfw", False)),
        }

    def _friendly_labels(self, record: dict | None) -> dict[str, str]:
        from .action import get_action_catalog
        from .facets import get_facets
        from .style import STYLE_LABELS

        record = record or {}
        style_code = str(record.get("style") or "")
        action_code = str(record.get("action") or "")
        detail_code = str(record.get("action_detail") or "")
        view_code = str(record.get("view") or "")
        facets = get_facets()
        return {
            "style": (
                STYLE_LABELS.get(style_code, style_code) if style_code else "—"
            ),
            "action": (
                get_action_catalog().label(action_code) if action_code else "—"
            ),
            "action_detail": (
                facets.detail_label(action_code, detail_code)
                if detail_code
                else "—"
            ),
            "view": facets.view_label(view_code) if view_code else "—",
            "nsfw": "да" if record.get("nsfw") else "нет",
        }

    @staticmethod
    def _describe_labels_change(
        old_labels: dict[str, str],
        new_labels: dict[str, str],
        existed: bool,
    ) -> str:
        names = {
            "style": "стиль",
            "action": "действие",
            "action_detail": "уточнение",
            "view": "вид",
            "nsfw": "NSFW",
        }
        if not existed:
            return (
                f"стиль: {new_labels.get('style', '—')}; "
                f"действие: {new_labels.get('action', '—')}; "
                f"уточнение: {new_labels.get('action_detail', '—')}; "
                f"вид: {new_labels.get('view', '—')}; "
                f"NSFW: {new_labels.get('nsfw', 'нет')}"
            )
        parts: list[str] = []
        for key, title in names.items():
            old = old_labels.get(key, "—")
            new = new_labels.get(key, "—")
            if old != new:
                parts.append(f"{title}: {old} → {new}")
        return "; ".join(parts) if parts else "метки без изменений"

    def _history_load(self) -> dict:
        data = None
        if self.history_index_path.exists():
            try:
                data = json.loads(
                    self.history_index_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                data = None
        if not isinstance(data, dict):
            data = {}
        raw_entries = data.get("entries")
        entries: list[dict] = []
        max_entry = 0
        max_state = 0
        if isinstance(raw_entries, list):
            for raw in raw_entries:
                if not isinstance(raw, dict):
                    continue
                try:
                    entry = dict(raw)
                    entry["id"] = int(entry.get("id", 0))
                    entry["before"] = int(entry.get("before", 0))
                    entry["after"] = int(entry.get("after", 0))
                    entry["time"] = float(entry.get("time", 0.0))
                except (TypeError, ValueError):
                    continue
                if entry["id"] <= 0:
                    continue
                max_entry = max(max_entry, entry["id"])
                max_state = max(max_state, entry["before"], entry["after"])
                entries.append(entry)
        try:
            next_entry = int(data.get("next_entry", max_entry + 1))
        except (TypeError, ValueError):
            next_entry = max_entry + 1
        try:
            next_state = int(data.get("next_state", max_state + 1))
        except (TypeError, ValueError):
            next_state = max_state + 1
        return {
            "next_entry": max(next_entry, max_entry + 1),
            "next_state": max(next_state, max_state + 1),
            "entries": entries,
        }

    def _history_save(self, index: dict) -> None:
        self.history_dir.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(self.history_index_path) + ".tmp")
        tmp.write_text(
            json.dumps(index, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.history_index_path)

    def _snapshot_json_path(self, state_id: int) -> Path:
        return self.history_dir / f"state_{int(state_id)}.json"

    def _snapshot_npz_path(self, state_id: int) -> Path:
        return self.history_dir / f"state_{int(state_id)}.npz"

    def _write_history_snapshot(
        self,
        state_id: int,
        records: list[dict],
        embeddings: np.ndarray,
    ) -> None:
        if state_id <= 0:
            return
        self.history_dir.mkdir(parents=True, exist_ok=True)
        json_path = self._snapshot_json_path(state_id)
        tmp_json = Path(str(json_path) + ".tmp")
        tmp_json.write_text(
            json.dumps({"examples": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_json.replace(json_path)
        npz_path = self._snapshot_npz_path(state_id)
        if (
            len(records)
            and embeddings.ndim == 2
            and embeddings.shape[0] == len(records)
        ):
            tmp_npz = Path(str(npz_path) + ".tmp")
            with open(tmp_npz, "wb") as handle:
                np.savez_compressed(handle, emb=embeddings)
            tmp_npz.replace(npz_path)
        else:
            try:
                npz_path.unlink()
            except OSError:
                pass

    def _read_history_snapshot(
        self, state_id: int
    ) -> tuple[list[dict], np.ndarray]:
        if int(state_id) <= 0:
            return [], np.zeros((0, 0), dtype=np.float32)
        json_path = self._snapshot_json_path(state_id)
        if not json_path.exists():
            raise ValueError(
                f"Снимок истории #{state_id} не найден — откат невозможен."
            )
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            records = list(data.get("examples") or [])
        elif isinstance(data, list):
            records = list(data)
        else:
            records = []
        if not records:
            return [], np.zeros((0, 0), dtype=np.float32)
        npz_path = self._snapshot_npz_path(state_id)
        if not npz_path.exists():
            raise ValueError(f"Эмбеддинги снимка истории #{state_id} не найдены.")
        with np.load(npz_path, allow_pickle=False) as arr:
            embeddings = np.asarray(arr["emb"], dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
            raise ValueError(f"Повреждён снимок истории #{state_id}.")
        return records, embeddings

    @staticmethod
    def _history_head(index: dict) -> int:
        entries = index.get("entries") or []
        if not entries:
            return 0
        return int(entries[-1].get("after", 0) or 0)

    def _prune_history(self, index: dict) -> None:
        entries = index.get("entries") or []
        if len(entries) > MAX_HISTORY_ENTRIES:
            entries = entries[-MAX_HISTORY_ENTRIES:]
            index["entries"] = entries
        referenced = {0}
        for entry in entries:
            referenced.add(int(entry.get("before", 0) or 0))
            referenced.add(int(entry.get("after", 0) or 0))
        try:
            for path in self.history_dir.glob("state_*.*"):
                stem = path.name.split(".", 1)[0]
                if not stem.startswith("state_"):
                    continue
                try:
                    state_id = int(stem.split("_", 1)[1])
                except ValueError:
                    continue
                if state_id not in referenced:
                    try:
                        path.unlink()
                    except OSError:
                        pass
        except OSError:
            pass

    def _record_history(
        self,
        action: str,
        description: str,
        before_state: int,
        *,
        records: list[dict],
        embeddings: np.ndarray,
        photo=None,
        old_labels: dict[str, str] | None = None,
        new_labels: dict[str, str] | None = None,
        target_state: int | None = None,
    ) -> dict:
        index = self._history_load()
        entry_id = int(index["next_entry"])
        index["next_entry"] = entry_id + 1
        if target_state is None:
            after_state = int(index["next_state"])
            index["next_state"] = after_state + 1
            self._write_history_snapshot(after_state, records, embeddings)
        else:
            after_state = int(target_state)
        entry = {
            "id": entry_id,
            "time": time.time(),
            "action": action,
            "description": description,
            "photo": photo.path.name if photo is not None else "",
            "path": str(photo.path) if photo is not None else "",
            "key": photo.cache_key if photo is not None else "",
            "before": int(before_state),
            "after": int(after_state),
            "old_labels": dict(old_labels or {}),
            "new_labels": dict(new_labels or {}),
        }
        index["entries"].append(entry)
        self._prune_history(index)
        self._history_save(index)
        return entry

    def history(self) -> list[dict]:
        """История сохранений и откатов (от старых к новым)."""
        return list(self._history_load().get("entries") or [])

    def revert_to_before(self, entry_id: int) -> TrainingAdapter | None:
        """Вернуть примеры обучения к состоянию до указанного изменения."""
        index = self._history_load()
        entries = index.get("entries") or []
        target_entry = None
        for entry in entries:
            if int(entry.get("id", 0)) == int(entry_id):
                target_entry = entry
                break
        if target_entry is None:
            raise ValueError(f"Изменение #{entry_id} не найдено в истории.")
        target_state = int(target_entry.get("before", 0) or 0)
        # Сначала читаем снимок: если он повреждён/удалён, живые данные не трогаем.
        records, embeddings = self._read_history_snapshot(target_state)
        current_state = self._history_head(index)
        self._save(records, embeddings)
        adapter = self.train()
        description = (
            f"Откат к состоянию до изменения #{int(entry_id)}: "
            f"{target_entry.get('description') or 'изменение обучения'}"
        )
        self._record_history(
            "revert",
            description,
            current_state,
            records=records,
            embeddings=embeddings,
            target_state=target_state,
        )
        log.info(
            "История обучения: откат к состоянию #%d (изменение #%d)",
            target_state,
            int(entry_id),
        )
        return adapter

    def undo_last(self) -> TrainingAdapter | None:
        entries = self.history()
        if not entries:
            raise ValueError("История обучения пуста.")
        return self.revert_to_before(int(entries[-1]["id"]))

    def _save(self, records: list[dict], embeddings: np.ndarray) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp_json = self.examples_path.with_suffix(".json.tmp")
        tmp_json.write_text(
            json.dumps({"examples": records}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_json.replace(self.examples_path)
        if len(records) and embeddings.ndim == 2 and embeddings.shape[0] == len(records):
            tmp_npz = self.embeddings_path.with_suffix(".npz.tmp")
            with open(tmp_npz, "wb") as handle:
                np.savez_compressed(handle, emb=embeddings)
            tmp_npz.replace(self.embeddings_path)
        else:
            try:
                self.embeddings_path.unlink()
            except OSError:
                pass

    def upsert(
        self,
        photo,
        embedding: np.ndarray,
        style: str | None,
        action: str | None,
        nsfw: bool,
        action_detail: str | None = None,
        view: str | None = None,
    ) -> None:
        records, embeddings = self.load()
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm <= 0:
            raise ValueError("Пустой эмбеддинг примера")
        vec = vec / norm
        record = {
            "key": photo.cache_key,
            "path": str(photo.path),
            "rel": photo.rel,
            "style": style or "",
            "action": action or "",
            "action_detail": action_detail or "",
            "view": view or "",
            "nsfw": bool(nsfw),
            "updated": time.time(),
        }
        existed = False
        old_labels: dict[str, str] = {}
        # Если история включается впервые, а примеры уже есть — сохраняем
        # исходный снимок, чтобы «отменить первое изменение» не стерло старые
        # примеры пользователя.
        before_state = 0
        try:
            history_index = self._history_load()
            before_state = self._history_head(history_index)
            if not history_index["entries"] and len(records) > 0:
                baseline_state = int(history_index["next_state"])
                history_index["next_state"] = baseline_state + 1
                self._write_history_snapshot(
                    baseline_state, records, embeddings
                )
                self._history_save(history_index)
                before_state = baseline_state
        except Exception:  # noqa: BLE001
            log.exception("Не удалось сохранить исходный снимок истории")
        if len(records):
            for index, old in enumerate(records):
                if old.get("key") == record["key"]:
                    old_labels = self._friendly_labels(old)
                    records[index] = record
                    embeddings[index] = vec
                    existed = True
                    break
        if not existed:
            if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
                embeddings = np.zeros((0, len(vec)), dtype=np.float32)
            if len(records) == 0:
                embeddings = vec.reshape(1, -1)
            else:
                embeddings = np.vstack([embeddings, vec.reshape(1, -1)])
            records.append(record)
        self._save(records, embeddings)
        new_labels = self._friendly_labels(record)
        description = self._describe_labels_change(
            old_labels, new_labels, existed
        )
        try:
            self._record_history(
                "update" if existed else "save",
                description,
                before_state,
                records=records,
                embeddings=embeddings,
                photo=photo,
                old_labels=old_labels,
                new_labels=new_labels,
            )
        except Exception:  # noqa: BLE001 - история не должна ломать обучение
            log.exception("Не удалось сохранить историю обучения")
        log.info("Пример для обучения сохранён: %s", photo.path.name)

    def has_example(self, key: str) -> bool:
        records, _embeddings = self.load()
        return any(record.get("key") == key for record in records)

    def _drop_missing_embedding(self) -> tuple[list[dict], np.ndarray]:
        records, embeddings = self.load()
        if not records:
            return [], np.zeros((0, 0), dtype=np.float32)
        return records, _normalize_rows(embeddings)

    def _train_head(
        self,
        x: np.ndarray,
        labels: list[int],
        classes: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        # Чистый NumPy: обучение крошечной линейной головы не требует
        # PyTorch/CUDA и не конфликтует с его завершением на Windows.
        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(labels, dtype=np.int64)
        n_samples, dim = x.shape
        n_classes = len(classes)
        weights = np.zeros((n_classes, dim), dtype=np.float32)
        for class_index in range(n_classes):
            mask = y == class_index
            if bool(mask.any()):
                weights[class_index] = x[mask].mean(axis=0)
        bias = np.zeros(n_classes, dtype=np.float32)
        # Взвешивание классов: иначе при перекосе (например, 110 NSFW против
        # 5 SFW) редкий класс почти не влияет на решение.
        counts = np.bincount(y, minlength=n_classes).astype(np.float32)
        class_weights = np.where(
            counts > 0,
            n_samples / (max(1, n_classes) * np.maximum(counts, 1.0)),
            0.0,
        ).astype(np.float32)
        class_weights = np.clip(class_weights, 0.25, 8.0)
        sample_weights = class_weights[y].astype(np.float32)
        mean_weight = float(sample_weights.mean())
        if mean_weight > 0:
            sample_weights = sample_weights / mean_weight
        # Adam без PyTorch.
        m_w = np.zeros_like(weights)
        v_w = np.zeros_like(weights)
        m_b = np.zeros_like(bias)
        v_b = np.zeros_like(bias)
        lr = 0.05
        weight_decay = 0.02
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        one_hot = np.zeros((n_samples, n_classes), dtype=np.float32)
        one_hot[np.arange(n_samples), y] = 1.0
        for step in range(1, 221):
            logits = x @ weights.T + bias
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            delta = (
                (probs - one_hot) * sample_weights[:, None]
            ) / max(1, n_samples)
            grad_w = delta.T @ x + weight_decay * weights
            grad_b = delta.sum(axis=0)
            m_w = beta1 * m_w + (1.0 - beta1) * grad_w
            v_w = beta2 * v_w + (1.0 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1.0 - beta1) * grad_b
            v_b = beta2 * v_b + (1.0 - beta2) * (grad_b * grad_b)
            m_w_hat = m_w / (1.0 - beta1 ** step)
            v_w_hat = v_w / (1.0 - beta2 ** step)
            m_b_hat = m_b / (1.0 - beta1 ** step)
            v_b_hat = v_b / (1.0 - beta2 ** step)
            weights -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            bias -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
        return weights.astype(np.float32), bias.astype(np.float32)

    @staticmethod
    def _roc_auc_binary(y_true: list[int], scores: list[float]) -> float | None:
        pos = [score for label, score in zip(y_true, scores) if label == 1]
        neg = [score for label, score in zip(y_true, scores) if label == 0]
        if not pos or not neg:
            return None
        items = sorted(zip(scores, y_true), key=lambda pair: pair[0])
        sum_pos_ranks = 0.0
        index = 0
        while index < len(items):
            end = index + 1
            while end < len(items) and items[end][0] == items[index][0]:
                end += 1
            avg_rank = (index + 1 + end) / 2.0
            for pos_index in range(index, end):
                if items[pos_index][1] == 1:
                    sum_pos_ranks += avg_rank
            index = end
        n_pos = len(pos)
        n_neg = len(neg)
        auc = (
            sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
        ) / float(n_pos * n_neg)
        return float(max(0.0, min(1.0, auc)))

    @staticmethod
    def _classification_metrics(
        y_true: list[str],
        y_pred: list[str],
        classes: list[str],
    ) -> dict:
        total = len(y_true)
        if total <= 0:
            return {"accuracy": None, "macro_f1": None, "per_class": []}
        correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
        per_class = []
        f1_values = []
        for class_name in classes:
            tp = sum(
                1 for a, b in zip(y_true, y_pred)
                if a == class_name and b == class_name
            )
            fp = sum(
                1 for a, b in zip(y_true, y_pred)
                if a != class_name and b == class_name
            )
            fn = sum(
                1 for a, b in zip(y_true, y_pred)
                if a == class_name and b != class_name
            )
            support = sum(1 for a in y_true if a == class_name)
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if (precision + recall)
                else 0.0
            )
            f1_values.append(f1)
            per_class.append({
                "class": class_name,
                "support": support,
                "precision": round(precision, 3),
                "recall": round(recall, 3),
                "f1": round(f1, 3),
            })
        macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
        return {
            "accuracy": round(correct / total, 3),
            "macro_f1": round(macro_f1, 3),
            "per_class": per_class,
        }

    def _evaluate_task(
        self,
        embeddings: np.ndarray,
        labelled: list[tuple[int, str]],
        classes: list[str],
        folds: int = 5,
        positive_class: str | None = None,
        task_name: str = "",
        groups: list[str] | None = None,
    ) -> dict:
        count = len(labelled)
        result = {
            "examples": count,
            "classes": list(classes),
            "accuracy": None,
            "macro_f1": None,
            "roc_auc": None,
            "per_class": [],
            "note": "",
        }
        if count < 2 or len(classes) < 2:
            result["note"] = "Недостаточно примеров или классов для проверки"
            return result
        fold_count = max(2, min(int(folds), count))
        fold_of: dict[int, int] = {}
        by_class: dict[str, list[int]] = {}
        for pos, (index, label) in enumerate(labelled):
            by_class.setdefault(label, []).append(pos)
        unique_groups = sorted({groups[index] for index, _ in labelled}) if groups else []
        if len(unique_groups) >= 2:
            fold_count = min(fold_count, len(unique_groups))
            group_positions = {group: [pos for pos, (index, _) in enumerate(labelled)
                                      if groups[index] == group] for group in unique_groups}
            sizes = [0] * fold_count
            for group in sorted(unique_groups, key=lambda g: (-len(group_positions[g]), g)):
                fold = int(np.argmin(sizes))
                for pos in group_positions[group]:
                    fold_of[pos] = fold
                sizes[fold] += len(group_positions[group])
            result["note"] = "Проверка на других папках: файлы одной папки не разделяются между обучением и проверкой"
            result["validation"] = "folder_groups"
        else:
            rng = np.random.default_rng(42)
            for class_positions in by_class.values():
                for offset, pos in enumerate(rng.permutation(class_positions)):
                    fold_of[int(pos)] = offset % fold_count
            result["validation"] = "stratified"
        class_to_int = {name: i for i, name in enumerate(classes)}
        y_true_all: list[str] = []
        y_pred_all: list[str] = []
        y_binary: list[int] = []
        binary_scores: list[float] = []
        for fold in range(fold_count):
            train_pos = [pos for pos in range(count) if fold_of[pos] != fold]
            val_pos = [pos for pos in range(count) if fold_of[pos] == fold]
            if not train_pos or not val_pos:
                continue
            train_indices = [labelled[pos][0] for pos in train_pos]
            val_indices = [labelled[pos][0] for pos in val_pos]
            y_train = np.asarray(
                [class_to_int[labelled[pos][1]] for pos in train_pos],
                dtype=np.int64,
            )
            ensemble = None
            if task_name == "action":
                inner_groups = [groups[i] for i in train_indices] if groups else None
                ensemble = fit_action_ensemble(embeddings[train_indices], y_train, len(classes), inner_groups)
            if ensemble is not None:
                weights = ensemble.weights[0] / ensemble.temperatures[0]
                bias = np.zeros(len(classes), dtype=np.float32)
            else:
                weights, bias = self._train_head(embeddings[train_indices], list(y_train), tuple(classes))
            head = TaskHead(tuple(classes), weights, bias, embeddings[train_indices],
                            y_train, .5 if task_name in ("action", "action_neighbor") else 0., ensemble)
            probs = head.predict_batch(embeddings[val_indices])
            pred_indices = np.argmax(probs, axis=1)
            for local, pos in enumerate(val_pos):
                true_label = labelled[pos][1]
                pred_label = classes[int(pred_indices[local])]
                y_true_all.append(true_label)
                y_pred_all.append(pred_label)
                if positive_class is not None and positive_class in class_to_int:
                    y_binary.append(
                        1 if true_label == positive_class else 0
                    )
                    binary_scores.append(
                        float(probs[local, class_to_int[positive_class]])
                    )
        metrics = self._classification_metrics(
            y_true_all, y_pred_all, classes
        )
        result.update(metrics)
        if positive_class is not None:
            result["roc_auc"] = self._roc_auc_binary(y_binary, binary_scores)
        result["evaluated"] = len(y_true_all)
        return result

    def evaluate(self, folds: int = 5) -> dict:
        """Кросс-валидация адаптеров по сохранённым примерам и предупреждения."""
        from .action import get_action_catalog
        from .style import STYLE_IDS

        records, embeddings = self.load()
        count = len(records)
        if count == 0 or embeddings.ndim != 2 or embeddings.shape[0] != count:
            return {
                "examples": 0,
                "warnings": ["Нет сохранённых примеров для оценки."],
                "heads": {},
                "nsfw_counts": {"normal": 0, "nsfw": 0},
            }
        x = _normalize_rows(embeddings)
        catalog = get_action_catalog()
        action_order = list(catalog.ids) + ["unknown"]

        def collect(extract, allowed=None):
            labelled: list[tuple[int, str]] = []
            present: set[str] = set()
            for index, record in enumerate(records):
                label = str(extract(record) or "")
                if label in ("", "unknown") and allowed is not None and "unknown" not in allowed:
                    continue
                if allowed is not None and label not in allowed:
                    continue
                if not label:
                    continue
                labelled.append((index, label))
                present.add(label)
            if allowed is not None:
                classes = [name for name in allowed if name in present]
            else:
                classes = sorted(present)
            return labelled, classes

        style_labelled, style_classes = collect(
            lambda r: str(r.get("style") or ""), allowed=list(STYLE_IDS)
        )
        action_labelled, action_classes = collect(
            lambda r: str(r.get("action") or "unknown"), allowed=action_order
        )
        nsfw_labelled = [
            (index, "nsfw" if record.get("nsfw") else "normal")
            for index, record in enumerate(records)
        ]
        nsfw_classes = [
            name for name in ("normal", "nsfw")
            if any(label == name for _, label in nsfw_labelled)
        ]
        detail_labelled, detail_classes = collect(
            lambda r: str(r.get("action_detail") or "")
        )
        view_labelled, view_classes = collect(
            lambda r: str(r.get("view") or "")
        )

        groups = [str(Path(r.get("path") or r.get("rel") or "").parent) for r in records]
        heads = {
            "style": self._evaluate_task(x, style_labelled, style_classes, folds, groups=groups),
            "action": self._evaluate_task(x, action_labelled, action_classes, folds, task_name="action", groups=groups),
            "nsfw": self._evaluate_task(
                x, nsfw_labelled, nsfw_classes, folds, positive_class="nsfw", groups=groups
            ),
            "detail": self._evaluate_task(x, detail_labelled, detail_classes, folds, groups=groups),
            "view": self._evaluate_task(x, view_labelled, view_classes, folds, groups=groups),
        }
        for task, title in TASK_TITLES.items():
            heads[task]["title"] = title

        nsfw_true = sum(1 for _, label in nsfw_labelled if label == "nsfw")
        nsfw_false = count - nsfw_true
        video_examples = sum(
            1 for record in records
            if Path(str(record.get("path") or record.get("rel") or "")).suffix.lower()
            in (".mp4", ".mov", ".m4v")
        )
        photo_examples = count - video_examples
        warnings: list[str] = []
        if count < 20:
            warnings.append(
                f"Мало примеров ({count}). Для устойчивого обучения нужно больше."
            )
        smaller = min(nsfw_true, nsfw_false)
        larger = max(nsfw_true, nsfw_false)
        if smaller == 0:
            warnings.append(
                "В примерах только один класс NSFW — бинарный адаптер не сможет "
                "различать NSFW и обычные файлы."
            )
        elif smaller < max(5, int(larger * 0.15)):
            warnings.append(
                f"Дисбаланс NSFW: NSFW={nsfw_true}, обычных={nsfw_false}. "
                "Добавьте примеры меньшего класса."
            )
        if video_examples and not photo_examples:
            warnings.append(
                "Все примеры — видео. Для фото-папок добавьте фото-примеры."
            )
        if photo_examples and not video_examples:
            warnings.append("Все примеры — фото; для видео добавьте видео-примеры.")
        weak_actions = [
            f"{name} ({item['support']})"
            for name, item in zip(
                action_classes,
                heads["action"].get("per_class", []),
            )
            for item in [item]
            if int(item.get("support", 0)) < 3 and name != "unknown"
        ]
        if weak_actions:
            warnings.append(
                "Мало примеров у действий: " + ", ".join(weak_actions[:8])
            )
        missing_styles = [name for name in STYLE_IDS if name not in style_classes]
        if missing_styles:
            warnings.append("Нет обучающих примеров стилей: " + ", ".join(missing_styles)
                            + ". Для них сохраняется распознавание базовой модели.")
        if len(set(groups)) >= 2:
            warnings.append("Точность проверена на других папках; она может быть ниже проверки на соседних кадрах одной съёмки.")
        if heads["detail"]["examples"] < 10:
            warnings.append("Мало примеров с уточнением — адаптер уточнений слабый.")
        if heads["view"]["examples"] < 10:
            warnings.append("Мало примеров с видом — адаптер вида слабый.")
        return {
            "examples": count,
            "folds": max(2, min(int(folds), count)),
            "warnings": warnings,
            "nsfw_counts": {"normal": nsfw_false, "nsfw": nsfw_true},
            "video_examples": video_examples,
            "photo_examples": photo_examples,
            "heads": heads,
        }

    def train(self) -> TrainingAdapter | None:
        from .action import get_action_catalog
        from .style import STYLE_IDS

        records, embeddings = self._drop_missing_embedding()
        if not records:
            log.info("Обучающих примеров нет — адаптер не создан")
            try:
                if self.adapter_path.exists():
                    self.adapter_path.unlink()
            except OSError:
                pass
            if self.adapter_path == ADAPTER_NPZ:
                reload_adapter()
            return None
        self.dir.mkdir(parents=True, exist_ok=True)
        self.adapter_path = self.dir / "adapter.npz"
        model_tag = _current_model_tag()
        dim = int(embeddings.shape[1])
        payload: dict[str, object] = {
            "model_tag": np.array(model_tag),
            "dim": np.array(dim, dtype=np.int64),
            "updated": np.array(time.time(), dtype=np.float64),
        }

        def train_task(
            task_name: str,
            task_classes: tuple[str, ...],
            labelled: list[tuple[int, str]],
            require_both: bool = False,
        ) -> None:
            valid = [
                (index, label)
                for index, label in labelled
                if label in task_classes
            ]
            if not valid:
                return
            present = [c for c in task_classes if any(lbl == c for _, lbl in valid)]
            if require_both and len(present) < 2:
                return
            if not present:
                return
            class_to_index = {name: i for i, name in enumerate(present)}
            indices = [index for index, _ in valid]
            y = [class_to_index[label] for _, label in valid]
            x = embeddings[indices]
            ensemble = None
            if task_name == "action":
                groups = [str(Path(records[i].get("path") or records[i].get("rel") or "").parent) for i in indices]
                ensemble = fit_action_ensemble(x, y, len(present), groups)
            if ensemble is not None:
                weights = ensemble.weights[0] / ensemble.temperatures[0]
                bias = np.zeros(len(present), dtype=np.float32)
                payload.update(ensemble.payload(task_name))
            else:
                weights, bias = self._train_head(x, y, tuple(present))
            payload[f"{task_name}_classes"] = np.array(present)
            payload[f"{task_name}_W"] = weights
            payload[f"{task_name}_b"] = bias
            payload[f"{task_name}_support"] = embeddings[indices]
            payload[f"{task_name}_support_labels"] = np.asarray(y, dtype=np.int64)
            payload[f"{task_name}_neighbor_weight"] = np.array(.5 if task_name == "action" and ensemble is None else 0.)
            log.info(
                "Адаптер %s обучен: классов=%d, примеров=%d",
                task_name,
                len(present),
                len(indices),
            )

        style_task_classes = tuple(STYLE_IDS)
        train_task(
            "style",
            style_task_classes,
            [(i, str(r.get("style") or "")) for i, r in enumerate(records)],
        )

        catalog = get_action_catalog()
        action_classes = tuple(catalog.ids) + ("unknown",)
        train_task(
            "action",
            action_classes,
            [(i, str(r.get("action") or "")) for i, r in enumerate(records)],
        )

        nsfw_labelled = [
            (i, "nsfw" if r.get("nsfw") else "normal")
            for i, r in enumerate(records)
        ]
        train_task("nsfw", NSFW_CLASSES, nsfw_labelled, require_both=True)

        detail_labels = sorted(
            {str(r.get("action_detail") or "") for r in records} - {""}
        )
        if detail_labels:
            train_task(
                "detail",
                tuple(detail_labels),
                [
                    (i, str(r.get("action_detail") or ""))
                    for i, r in enumerate(records)
                ],
            )
        view_labels = sorted(
            {str(r.get("view") or "") for r in records} - {""}
        )
        if view_labels:
            train_task(
                "view",
                tuple(view_labels),
                [(i, str(r.get("view") or "")) for i, r in enumerate(records)],
            )

        tmp_npz = self.dir / "adapter.tmp.npz"
        with open(tmp_npz, "wb") as handle:
            np.savez_compressed(handle, **payload)
        tmp_npz.replace(self.adapter_path)
        if self.adapter_path == ADAPTER_NPZ:
            adapter = reload_adapter()
        else:
            adapter = _read_adapter_file(self.adapter_path)
        log.info(
            "Обучение завершено: примеров=%d, адаптер=%s",
            len(records),
            adapter is not None,
        )
        return adapter
