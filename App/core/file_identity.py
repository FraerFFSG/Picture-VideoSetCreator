"""Versioned identities shared by media caches."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def normalized_path(path: Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def media_key(path: Path, size: int, mtime_ns: int) -> str:
    raw = json.dumps(["media-v2", normalized_path(path), int(size), int(mtime_ns)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def stat_key(path: Path) -> str:
    stat = Path(path).stat()
    return media_key(path, stat.st_size, stat.st_mtime_ns)
