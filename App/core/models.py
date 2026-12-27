from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from .file_identity import media_key


@dataclass
class Photo:
    path: Path
    rel: str
    mtime: float
    size: int
    taken_at: Optional[datetime] = None
    gps: Optional[tuple[float, float]] = None
    embedding: Optional[np.ndarray] = None
    clip_embedding: Optional[np.ndarray] = None
    semantic_dim: int = 0
    nsfw: bool = False
    nsfw_score: float = 0.0
    nsfw_threshold: float = 0.50
    nsfw_model_score: float = 0.0
    nsfw_zeroshot_score: Optional[float] = None
    nsfw_base_score: float = 0.0
    nsfw_vlm_score: Optional[float] = None
    nsfw_vlm_confidence: float = 0.0
    nsfw_vlm_reason: str = ""
    adapter_alpha: float = 0.0
    people_count: int = -1
    selfie: bool = False
    pose: str = "unknown"
    pose_label: str = ""
    theme: str = "unknown"
    theme_label: str = "—"
    style: str = "unknown"  # live | anime | cartoon | cgi | unknown
    style_label: str = "—"
    style_confidence: float = 0.0
    style_probs: Optional[np.ndarray] = None
    style_base_probs: Optional[np.ndarray] = None
    action: str = "unknown"  # действие видео (см. core.action)
    action_label: str = "—"
    action_confidence: float = 0.0
    action_probs: Optional[np.ndarray] = None
    action_base_probs: Optional[np.ndarray] = None
    action_branch: str = "clip_all"
    extra_actions: list[str] = field(default_factory=list)
    action_detail: str = "unknown"  # поза/подтип действия (обучаемый признак)
    action_detail_label: str = "—"
    view: str = "unknown"  # ракурс/вид в кадре (обучаемый признак)
    view_label: str = "—"
    clothing_upper: str = ""  # цвет верха одежды (zero-shot)
    clothing_lower: str = ""  # цвет низа одежды
    clothing_color: str = ""  # общий код цвета/сочетания для сета
    clothing_color_label: str = "—"
    clothing_confidence: float = 0.0
    has_text: bool = False
    text_score: float = 0.0
    text_lines: int = 0
    text_signature: str = ""
    width: int = 0
    height: int = 0
    kind: str = "photo"  # photo | video
    duration: float = 0.0
    has_audio: bool = False
    rotation: int = 0
    motion: str = ""
    frame_vectors: Optional[np.ndarray] = None
    quality_issues: list[str] = field(default_factory=list)
    duplicate_of: str = ""
    duplicate_kind: str = ""
    duplicate_distance: int = 0
    mtime_ns: int = 0
    manual_labels: bool = False
    recognition_vectors: Optional[np.ndarray] = None
    content_embedding: Optional[np.ndarray] = None
    upper_embedding: Optional[np.ndarray] = None
    lower_embedding: Optional[np.ndarray] = None
    person_boxes: list = field(default_factory=list)
    patterned_regions: list = field(default_factory=list)
    garment_signature: str = ""
    garment_confidences: list = field(default_factory=list)
    garment_colors: list = field(default_factory=list)
    garment_histograms: Optional[np.ndarray] = None
    garment_textures: Optional[np.ndarray] = None
    clothing_upper_confidence: float = 0.
    clothing_lower_confidence: float = 0.
    assignment_confidence: float = 0.
    assignment_reason: str = ""
    _identity_token: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _identity_key: str = field(default="", init=False, repr=False, compare=False)

    @property
    def is_video(self) -> bool:
        return self.kind == "video"

    @property
    def cache_key(self) -> str:
        mtime_ns = self.mtime_ns or round(self.mtime * 1e9)
        token = (self.path, self.size, mtime_ns,
                 None if self.path.is_absolute() else Path.cwd())
        if token != self._identity_token:
            self._identity_key = media_key(self.path, self.size, mtime_ns)
            self._identity_token = token
        return self._identity_key


@dataclass
class PhotoSet:
    members: list[int]
    name: str = ""
    caption: str = ""
    medoid: int = -1
    auto_name: bool = True
    theme: str = "unknown"
    theme_label: str = "—"
    style: str = "unknown"
    style_label: str = "—"
    action: str = "unknown"
    action_label: str = "—"
    detail: str = ""
    detail_label: str = "—"
    view: str = ""
    view_label: str = "—"
    clothing_color: str = ""
    clothing_color_label: str = "—"
    has_text: bool = False
    nsfw: bool = False
    nsfw_score: float = 0.0
    name_hint: str | None = None
    review_required: bool = False

    @property
    def size(self) -> int:
        return len(self.members)

    def sample_paths(self, photos: list[Photo], limit: int = 6) -> list[Path]:
        return [photos[i].path for i in self.sample_indices(limit)]

    def sample_indices(self, limit: int = 8) -> list[int]:
        ordered = ([self.medoid] if self.medoid in self.members else [])
        ordered += [i for i in self.members if i != self.medoid]
        return ordered[:max(0, int(limit))]


@dataclass
class Analysis:
    folder: Path
    photos: list[Photo]
    sets: list[PhotoSet]
    errors: list[str] = field(default_factory=list)
    leftovers: list[int] = field(default_factory=list)
    filtered: list[int] = field(default_factory=list)
    duplicates: list[int] = field(default_factory=list)
    duplicate_groups: list = field(default_factory=list)
    model_tag: str = ""

    @property
    def total(self) -> int:
        return len(self.photos)

    @property
    def in_sets(self) -> int:
        return sum(s.size for s in self.sets)

    @property
    def leftover_count(self) -> int:
        return len(self.leftovers)

    @property
    def duplicate_count(self) -> int:
        return len(self.duplicates)
