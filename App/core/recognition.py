"""Arbitration between predictions and explicit labels supplied by the user."""
from __future__ import annotations

import numpy as np

from .action import get_action_catalog
from .facets import get_facets
from .style import STYLE_LABELS, STYLE_IDS
from .training import TrainingStore


def saved_labels() -> dict[str, dict]:
    records, _ = TrainingStore().load()
    return {str(record["key"]): record for record in records if record.get("key")}


def prefer_vlm(current: str, confidence: float, vlm_confidence: float, adapter_weight: float = 0.) -> bool:
    if vlm_confidence < .65:
        return False
    if current in ("", "unknown"):
        return True
    return adapter_weight < .4 and confidence < .45


def apply_saved_labels(photo, labels: dict[str, dict]) -> bool:
    record = labels.get(photo.cache_key)
    photo.manual_labels = record is not None
    if record is None:
        return False
    catalog, facets = get_action_catalog(), get_facets()
    style = str(record.get("style") or "")
    if style in STYLE_LABELS:
        photo.style, photo.style_label = style, STYLE_LABELS[style]
        photo.style_confidence = 1.
        if style in STYLE_IDS:
            photo.style_probs = np.eye(len(STYLE_IDS), dtype=np.float32)[STYLE_IDS.index(style)]
    action = str(record.get("action") or "")
    if action in catalog.ids or action == "unknown":
        photo.action, photo.action_label = action, catalog.label(action)
        photo.action_confidence = 1.
        photo.extra_actions = []
        classes = tuple(catalog.ids) + ("unknown",)
        photo.action_probs = np.eye(len(classes), dtype=np.float32)[classes.index(action)]
    detail = str(record.get("action_detail") or "")
    if detail:
        photo.action_detail = detail if facets.detail_info(photo.action, detail) else "unknown"
    elif facets.detail_info(photo.action, photo.action_detail) is None:
        photo.action_detail = "unknown"
    photo.action_detail_label = facets.detail_label(photo.action, photo.action_detail)
    view = str(record.get("view") or "")
    if view:
        photo.view = view if any(v["id"] == view for v in facets.views) else "unknown"
    photo.view_label = facets.view_label(photo.view)
    if "nsfw" in record:
        photo.nsfw = bool(record["nsfw"])
        photo.nsfw_score = float(photo.nsfw)
    photo.adapter_alpha = 1.
    return True
