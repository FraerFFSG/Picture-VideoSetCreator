from __future__ import annotations

import numpy as np

from .models import Photo

SESSION_SECONDS = 15 * 60
SESSION_METERS = 150.0
EARTH_RADIUS_M = 6371000.0


def cosine_distance_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Косинусное расстояние (0..2) между нормализованными векторами."""
    emb = np.asarray(embeddings, dtype=np.float32)
    sim = emb @ emb.T
    dist = np.clip(1.0 - sim, 0.0, 2.0).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    return dist


def _haversine_matrix(coords: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lat = np.radians(coords[:, 0])
    lon = np.radians(coords[:, 1])
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    )
    dist = 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    dist[~valid, :] = np.nan
    dist[:, ~valid] = np.nan
    return dist


def apply_exif_boost(dist: np.ndarray, photos: list[Photo], weight: float) -> np.ndarray:
    """Сближает кадры, снятые в одном месте/времени (мягкий сигнал)."""
    if weight <= 0 or len(photos) < 2:
        return dist

    n = len(photos)
    times = np.full(n, np.nan, dtype=np.float64)
    for i, photo in enumerate(photos):
        if photo.taken_at is not None:
            times[i] = photo.taken_at.timestamp()

    same_session = np.abs(times[:, None] - times[None, :]) <= SESSION_SECONDS
    same_session &= np.isfinite(times)[:, None] & np.isfinite(times)[None, :]

    gps_valid = np.array([p.gps is not None for p in photos], dtype=bool)
    if gps_valid.any():
        coords = np.zeros((n, 2), dtype=np.float64)
        for i, photo in enumerate(photos):
            if photo.gps is not None:
                coords[i] = photo.gps
        geo = _haversine_matrix(coords, gps_valid)
        same_session &= (geo <= SESSION_METERS) | np.isnan(geo)

    dist *= (1.0 - weight * same_session).astype(np.float32)
    return dist


def agglomerative_average(dist: np.ndarray, threshold: float, count: int | None = None) -> list[list[int]]:
    """Агломеративная кластеризация средней связью с отсечением по порогу."""
    n = dist.shape[0] if count is None else count
    if n == 0:
        return []
    if n == 1:
        return [[0]]

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    condensed = (np.asarray(dist, dtype=np.float64) if dist.ndim == 1
                 else squareform(dist, checks=False).astype(np.float64, copy=False))
    tree = linkage(condensed, method="average")
    labels = fcluster(tree, t=float(threshold), criterion="distance")

    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        clusters.setdefault(int(label), []).append(index)
    return list(clusters.values())


def compute_medoid(cluster: list[int], embeddings: np.ndarray) -> int:
    if len(cluster) == 1:
        return cluster[0]
    sub = embeddings[cluster]
    scores = sub @ sub.sum(axis=0)
    return cluster[int(np.argmax(scores))]


def adjust_video_distances(
    dist: np.ndarray,
    embeddings: np.ndarray,
    photos: list[Photo],
    threshold: float,
    video_threshold: float | None = None,
    mixed_penalty: float = 0.0,
    frame_vectors: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    """Отдельный порог для видео и штраф за смешивание видео с фото."""
    video_idx = [i for i, photo in enumerate(photos) if photo.is_video]
    if not video_idx:
        return dist
    n = len(photos)
    is_video = np.zeros(n, dtype=bool)
    is_video[video_idx] = True

    if video_threshold and video_threshold > 0:
        scale = float(threshold) / float(video_threshold)
        if abs(scale - 1.0) > 1e-6:
            idx = np.array(video_idx)
            dist[np.ix_(idx, idx)] *= scale

    if frame_vectors:
        mixed = is_video[:, None] ^ is_video[None, :]
        for index in video_idx:
            vectors = frame_vectors.get(index)
            if vectors is None or len(vectors) == 0:
                continue
            if vectors.shape[1] != embeddings.shape[1]:
                continue
            sims = np.asarray(vectors, dtype=np.float32) @ embeddings.T
            frame_dist = 1.0 - np.clip(sims, -1.0, 1.0)
            minimum = frame_dist.min(axis=0)
            row = np.where(mixed[index], np.minimum(dist[index], minimum), dist[index])
            dist[index, :] = row
            dist[:, index] = row
        np.fill_diagonal(dist, 0.0)

    if mixed_penalty > 0:
        mixed = is_video[:, None] ^ is_video[None, :]
        dist[mixed] += float(mixed_penalty)
    return dist


def required_min_size(
    indices: list[int],
    photos: list[Photo],
    min_photo: int,
    min_video: int | None = None,
) -> int:
    """Минимум файлов для группы: если в ней есть видео — видеопорог."""
    video_min = int(min_photo) if min_video is None else int(min_video)
    if indices and any(photos[index].is_video for index in indices):
        return video_min
    return int(min_photo)


def _normalized_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype(np.float32)


def _compat_similarity(codes: list[str], valid_values: set[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Матрица совместимости кодов: +1 совпало, -1 разное, 0 если неизвестно."""
    cleaned = [
        str(code or "").strip().lower()
        for code in codes
    ]
    if valid_values is not None:
        cleaned = [code if code in valid_values else "" for code in cleaned]
    valid = np.asarray([bool(code) for code in cleaned], dtype=bool)
    n = len(cleaned)
    if not valid.any():
        return np.zeros((n, n), dtype=np.float32), np.zeros((n, n), dtype=bool)
    unique = {code: i for i, code in enumerate(sorted({c for c in cleaned if c}))}
    ids = np.asarray(
        [unique.get(code, -1) for code in cleaned], dtype=np.int32
    )
    known = valid[:, None] & valid[None, :]
    same = (ids[:, None] == ids[None, :]) & known
    scores = np.where(same, 1.0, -1.0).astype(np.float32)
    return scores, known


def weighted_distance_matrix(
    embeddings: np.ndarray,
    photos: list[Photo],
    semantic_weight: float = 0.45,
    dino_weight: float = 0.35,
    color_weight: float = 0.12,
    pose_weight: float = 0.08,
) -> np.ndarray:
    """Похожесть с настраиваемыми весами: SigLIP + DINO + цвет одежды + поза."""
    emb = np.asarray(embeddings, dtype=np.float32)
    n = len(photos)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n == 1:
        return np.zeros((1, 1), dtype=np.float32)
    sem_dim = 0
    for photo in photos:
        clip = getattr(photo, "clip_embedding", None)
        if clip is not None:
            sem_dim = max(sem_dim, int(np.asarray(clip).size))
    if sem_dim <= 0:
        sem_dim = min(int(emb.shape[1]), 768)
    sem_dim = min(sem_dim, int(emb.shape[1]))

    sem = np.zeros((n, sem_dim), dtype=np.float32)
    for i, photo in enumerate(photos):
        clip = getattr(photo, "clip_embedding", None)
        if clip is not None:
            arr = np.asarray(clip, dtype=np.float32).reshape(-1)
            if arr.size >= sem_dim:
                sem[i] = arr[:sem_dim]
    empty = np.linalg.norm(sem, axis=1) == 0
    if empty.any():
        sem[empty] = emb[empty, :sem_dim]
    sem = _normalized_rows(sem)
    cos_sem = sem @ sem.T

    w_sem = max(0.0, float(semantic_weight))
    w_dino = max(0.0, float(dino_weight))
    w_color = max(0.0, float(color_weight))
    w_pose = max(0.0, float(pose_weight))
    if w_sem + w_dino <= 0.0:
        w_sem, w_dino = 0.45, 0.35

    numerator = w_sem * cos_sem
    denominator = np.full((n, n), w_sem + w_dino, dtype=np.float32)
    if emb.shape[1] > sem_dim and w_dino > 0.0:
        dino = _normalized_rows(emb[:, sem_dim:])
        numerator = numerator + w_dino * (dino @ dino.T)
    elif w_dino > 0.0:
        # DINO-часть недоступна — переносим её вес на семантику.
        numerator = numerator + w_dino * cos_sem

    # Как и в distances.py: по целому кадру цвет и поза двух видео ненадёжны.
    is_video = np.asarray([photo.is_video for photo in photos], dtype=bool)
    comparable = ~(is_video[:, None] & is_video[None, :])

    if w_color > 0.0:
        colors, known = _compat_similarity(
            [str(getattr(p, "clothing_color", "") or "") for p in photos]
        )
        known = known & comparable
        if known.any():
            numerator = numerator + w_color * np.where(known, colors, 0.0)
            denominator = denominator + np.where(known, w_color, 0.0)

    if w_pose > 0.0:
        poses, known = _compat_similarity(
            [str(getattr(p, "pose", "") or "") for p in photos],
            valid_values={"front", "back", "side", "lying", "upside_down"},
        )
        known = known & comparable
        if known.any():
            numerator = numerator + w_pose * np.where(known, poses, 0.0)
            denominator = denominator + np.where(known, w_pose, 0.0)

    similarity = np.clip(numerator / np.maximum(denominator, 1e-6), -1.0, 1.0)
    dist = np.clip(1.0 - similarity, 0.0, 2.0).astype(np.float32)
    from .photo_content import content_distance
    dist = content_distance(dist, photos)
    np.fill_diagonal(dist, 0.0)
    return dist


def find_sets(
    embeddings: np.ndarray,
    photos: list[Photo],
    threshold: float,
    min_size: int,
    use_exif: bool,
    exif_weight: float,
    video_threshold: float | None = None,
    video_mix_penalty: float = 0.0,
    frame_vectors: dict[int, np.ndarray] | None = None,
    min_video_size: int | None = None,
    similarity_weights: dict | None = None,
    should_cancel=None,
) -> tuple[list[list[int]], list[int], list[int]]:
    """Возвращает (кластеры-сеты, их медоиды, индексы одиночек)."""
    n = len(photos)
    if n == 0:
        return [], [], []

    from .distances import condensed_distances
    dist = condensed_distances(
        embeddings, photos, similarity_weights, threshold=threshold,
        video_threshold=video_threshold, mixed_penalty=video_mix_penalty,
        frame_vectors=frame_vectors, exif_weight=exif_weight if use_exif else 0.,
        should_cancel=should_cancel,
    )
    if should_cancel and should_cancel():
        raise InterruptedError("cancelled")
    clusters = agglomerative_average(dist, threshold, n)
    if should_cancel and should_cancel():
        raise InterruptedError("cancelled")
    sets: list[list[int]] = []
    leftovers: list[int] = []
    for cluster in clusters:
        needed = required_min_size(
            cluster, photos, min_size, min_video_size
        )
        if len(cluster) >= needed:
            cluster.sort()
            sets.append(cluster)
        else:
            leftovers.extend(cluster)

    sets.sort(key=len, reverse=True)
    medoids = [compute_medoid(c, embeddings) for c in sets]
    leftovers.sort()
    return sets, medoids, leftovers
