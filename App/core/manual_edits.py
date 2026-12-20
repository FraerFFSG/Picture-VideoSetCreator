"""Persist explicit layout changes independently of model predictions."""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

from .config import CONFIG_DIR
from .file_identity import normalized_path
from .models import Analysis, PhotoSet
from .naming import unique_name

log = logging.getLogger(__name__)


def layout(analysis: Analysis) -> dict:
    keys = [photo.cache_key for photo in analysis.photos]
    groups = []
    for group in analysis.sets:
        data = asdict(group)
        data["members"] = [keys[i] for i in group.members]
        data["medoid"] = keys[group.medoid] if group.medoid in group.members else ""
        groups.append(data)
    return {"groups": groups, "leftovers": [keys[i] for i in analysis.leftovers]}


def _signature(group: dict) -> tuple:
    return (frozenset(group["members"]), group["name"])


class ManualEdits:
    def __init__(self, folder: Path, directory: Path | None = None):
        self.folder = normalized_path(folder)
        name = hashlib.sha256(self.folder.encode("utf-8")).hexdigest()
        self.path = (directory or CONFIG_DIR / "projects") / f"{name}.json"
        self.data = {"groups": [], "leftovers": []}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("invalid project")
            if data.get("version") == 1 and data.get("folder") == self.folder:
                if isinstance(data.get("groups"), list) and isinstance(data.get("leftovers"), list):
                    # Validate before applying any part of a project.
                    for group in data["groups"]:
                        PhotoSet(**{**group, "members": [], "medoid": -1})
                        if not isinstance(group["members"], list):
                            raise ValueError("invalid members")
                        _signature(group)
                    self.data = data
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError):
            log.exception("Не удалось прочитать ручные правки %s", self.path)

    def capture(self, before: dict, analysis: Analysis) -> None:
        current = layout(analysis)
        old = {_signature(g) for g in before["groups"]}
        pinned = {_signature(g) for g in self.data["groups"]}
        groups = [g for g in current["groups"] if _signature(g) not in old or _signature(g) in pinned]
        former_members = {key for g in before["groups"] for key in g["members"]}
        forced = set(self.data["leftovers"]) | former_members
        self.data = {
            "version": 1, "folder": self.folder, "groups": groups,
            "leftovers": [key for key in current["leftovers"] if key in forced],
        }
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def apply(self, analysis: Analysis) -> None:
        by_key = {p.cache_key: i for i, p in enumerate(analysis.photos) if p.path.is_file()}
        claimed: set[int] = set()
        groups = []
        for saved in self.data["groups"]:
            members = sorted({by_key[k] for k in saved["members"] if k in by_key} - claimed)
            if not members:
                continue
            claimed.update(members)
            medoid = by_key.get(saved.get("medoid"), members[0])
            group = PhotoSet(**{**saved, "members": members, "medoid": medoid if medoid in members else members[0]})
            groups.append(group)
        forced = {by_key[k] for k in self.data["leftovers"] if k in by_key} - claimed
        claimed.update(forced)
        used = {g.name for g in groups}
        for group in analysis.sets:
            group.members = [i for i in group.members if i not in claimed and analysis.photos[i].path.is_file()]
            if not group.members:
                continue
            if group.medoid not in group.members:
                group.medoid = group.members[0]
            group.name = unique_name(group.name, used, 48)
            groups.append(group)
        analysis.sets = groups
        analysis.leftovers = sorted(forced | {i for i in analysis.leftovers if i not in claimed and analysis.photos[i].path.is_file()})
        analysis.duplicates = [i for i in analysis.duplicates if i not in claimed]
        analysis.filtered = [i for i in analysis.filtered if i not in claimed]
