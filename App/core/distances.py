"""Build exact condensed distances with bounded temporary memory."""
from __future__ import annotations

import numpy as np

from .cluster import _normalized_rows, SESSION_SECONDS, SESSION_METERS, EARTH_RADIUS_M


# Folder-mean removal is only stable with enough videos (see content_sets).
VIDEO_CENTER_WEIGHT = .5


def _center_video_pairs(result, semantic, videos):
    """Re-rank video pairs by what differs inside the folder.

    Values keep their own distribution, so the similarity slider keeps its meaning.
    """
    from .content_sets import centering_strength
    indices = np.flatnonzero(videos)
    strength = centering_strength(len(indices))
    if strength <= 0:
        return
    vectors = semantic[indices] - semantic[indices].mean(axis=0)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or float(norms.min()) < 1e-4:
        return
    vectors /= norms
    rows, columns = np.triu_indices(len(indices), 1)
    centered = 1. - (vectors @ vectors.T)[rows, columns].astype(np.float64)
    first, second = indices[rows].astype(np.int64), indices[columns].astype(np.int64)
    positions = first * len(videos) - first * (first + 1) // 2 + second - first - 1
    base = result[positions]
    if base.std() < 1e-6 or centered.std() < 1e-6:
        return
    weight = VIDEO_CENTER_WEIGHT * strength
    mixed = ((1 - weight) * (base - base.mean()) / base.std()
             + weight * (centered - centered.mean()) / centered.std())
    matched = np.empty_like(base)
    matched[np.argsort(mixed, kind="stable")] = np.sort(base)
    result[positions] = matched


def condensed_distances(embeddings, photos, weights=None, *, threshold=0.2,
                        video_threshold=None, mixed_penalty=0.0, frame_vectors=None,
                        exif_weight=0.0, should_cancel=None, block_size=256):
    emb = np.asarray(embeddings, dtype=np.float32)
    n = len(photos)
    # scipy consumes float64 condensed input. No square float64 copy is needed.
    result = np.empty(n * (n - 1) // 2, dtype=np.float64)
    if n < 2:
        return result
    semantic_dim = max((np.asarray(p.clip_embedding).size for p in photos
                        if p.clip_embedding is not None), default=min(emb.shape[1], 768))
    semantic_dim = min(semantic_dim, emb.shape[1])
    semantic = np.array(emb[:, :semantic_dim], copy=True)
    for i, photo in enumerate(photos):
        if photo.clip_embedding is not None:
            vector = np.asarray(photo.clip_embedding).reshape(-1)
            if vector.size >= semantic_dim and np.linalg.norm(vector[:semantic_dim]) > 0:
                semantic[i] = vector[:semantic_dim]
    semantic = _normalized_rows(semantic)
    dino = _normalized_rows(emb[:, semantic_dim:]) if emb.shape[1] > semantic_dim else None
    w = {key: max(0.0, float((weights or {}).get(key, value)))
         for key, value in {"semantic": .45, "dino": .35, "color": .12, "pose": .08}.items()}
    if w["semantic"] + w["dino"] <= 0:
        w["semantic"], w["dino"] = .45, .35

    def codes(field, valid=None):
        values = [str(getattr(p, field, "") or "").strip().lower() for p in photos]
        values = [v if valid is None or v in valid else "" for v in values]
        unique = {v: i for i, v in enumerate(sorted(set(values) - {""}))}
        return np.array([unique.get(v, -1) for v in values], dtype=np.int32)

    colors = codes("clothing_color")
    poses = codes("pose", {"front", "back", "side", "lying", "upside_down"})
    videos = np.array([p.is_video for p in photos])
    times = np.array([p.taken_at.timestamp() if p.taken_at else np.nan for p in photos])
    gps_valid = np.array([p.gps is not None for p in photos])
    coords = np.radians(np.array([p.gps or (0., 0.) for p in photos]))
    frame_vectors = frame_vectors or {}
    offset = 0
    for start in range(0, n, block_size):
        if should_cancel and should_cancel():
            raise InterruptedError("cancelled")
        stop = min(start + block_size, n)
        if weights:
            sim = semantic[start:stop] @ semantic.T
            numerator = w["semantic"] * sim
            if dino is not None and w["dino"] > 0:
                numerator += w["dino"] * (dino[start:stop] @ dino.T)
            else:
                numerator += w["dino"] * sim
            denominator = np.full_like(numerator, w["semantic"] + w["dino"])
            for values, weight in ((colors, w["color"]), (poses, w["pose"])):
                if weight <= 0:
                    continue
                known = (values[start:stop, None] >= 0) & (values[None, :] >= 0)
                # Whole-frame colour and pose are too noisy to compare two videos.
                known &= ~(videos[start:stop, None] & videos[None, :])
                same = values[start:stop, None] == values[None, :]
                numerator += weight * np.where(known, np.where(same, 1., -1.), 0.).astype(np.float32)
                denominator += weight * known
            dist = 1.0 - np.clip(numerator / np.maximum(denominator, 1e-6), -1., 1.)
        else:
            dist = np.clip(1.0 - emb[start:stop] @ emb.T, 0., 2.)
        from .photo_content import content_distance
        dist = content_distance(dist, photos, start)
        mixed = videos[start:stop, None] ^ videos[None, :]
        if video_threshold and video_threshold > 0:
            dist *= np.where(videos[start:stop, None] & videos[None, :],
                             threshold / video_threshold, 1.).astype(np.float32)
        for index, vectors in frame_vectors.items():
            if not videos[index] or vectors is None or len(vectors) == 0 or vectors.shape[1] != emb.shape[1]:
                continue
            minimum = 1. - np.clip(vectors @ emb[start:stop].T, -1., 1.).max(axis=0)
            dist[:, index] = np.where(mixed[:, index], np.minimum(dist[:, index], minimum), dist[:, index])
            if start <= index < stop:
                minimum = 1. - np.clip(vectors @ emb.T, -1., 1.).max(axis=0)
                local = index - start
                dist[local] = np.where(mixed[local], np.minimum(dist[local], minimum), dist[local])
        if mixed_penalty > 0:
            dist += mixed * mixed_penalty
        if exif_weight > 0:
            session = np.abs(times[start:stop, None] - times[None, :]) <= SESSION_SECONDS
            if gps_valid.any():
                lat = coords[start:stop, 0, None]
                lon = coords[start:stop, 1, None]
                h = np.sin((lat - coords[None, :, 0]) / 2.) ** 2
                h += np.cos(lat) * np.cos(coords[None, :, 0]) * np.sin((lon - coords[None, :, 1]) / 2.) ** 2
                meters = 2. * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0., 1.)))
                known = gps_valid[start:stop, None] & gps_valid[None, :]
                session &= ~known | (meters <= SESSION_METERS)
            dist *= (1. - exif_weight * session).astype(np.float32)
        for local, index in enumerate(range(start, stop)):
            count = n - index - 1
            result[offset:offset + count] = dist[local, index + 1:]
            offset += count
    if weights:
        _center_video_pairs(result, semantic, videos)
    return result
