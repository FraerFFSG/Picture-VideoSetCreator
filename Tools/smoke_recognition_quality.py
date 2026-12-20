"""Exercise real multi-scene video recognition with isolated caches."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vlm", action="store_true")
    args = parser.parse_args()
    import core.config as config
    from core.sqlite_cache import SqliteJsonStore
    stores = []
    original = SqliteJsonStore.__init__

    def track(self, *a, **kw):
        original(self, *a, **kw)
        stores.append(self)

    with tempfile.TemporaryDirectory(prefix="recognition-quality-") as temporary, patch.object(SqliteJsonStore, "__init__", track):
        root = Path(temporary)
        config.CACHE_DIR, config.CONFIG_DIR = root / "cache", root / "config"
        from core.pipeline import ModelHub, Reporter, analyze
        from core.vlm import close_vlm
        folder = root / "media"
        folder.mkdir()
        clip = folder / "two_scenes.mp4"
        subprocess.run([str(BASE / "Runtime/ffmpeg/ffmpeg.exe"), "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=red:s=320x240:d=1:r=8",
                        "-f", "lavfi", "-i", "color=blue:s=320x240:d=1:r=8",
                        "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[out]", "-map", "[out]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)], check=True,
                        creationflags=0x08000000 if os.name == "nt" else 0)
        settings = config.Settings(find_duplicates_first=False, use_name_sets=False, vlm_enabled=args.vlm)
        report = Reporter(lambda text: print(text, flush=True), lambda _: None, lambda: False)
        hub = ModelHub()
        try:
            result = analyze(folder, settings, hub, report)
            photo = result.photos[0]
            assert photo.recognition_vectors is not None
            assert len(photo.recognition_vectors) > len(photo.frame_vectors)
            assert photo.recognition_vectors.shape[1] == photo.semantic_dim
            if (BASE / "Models/xclip-base-patch32/config.json").is_file():
                assert photo.action_branch == "xclip", photo.action_branch
            print(json.dumps({"scene_frames": len(photo.frame_vectors),
                              "recognition_frames": len(photo.recognition_vectors)}), flush=True)
            if args.vlm:
                settings.vlm_nsfw_low, settings.vlm_nsfw_high = 0., 1.
                assert hub.refine_vlm(result.photos, settings, report)
                assert photo.nsfw_vlm_score is not None
                print("PASS: real VLM accepted storyboard and action definitions", flush=True)
        finally:
            close_vlm()
            hub.close()
            for store in stores:
                store.close()
    print("PASS: real multi-scene recognition and isolated-cache cleanup", flush=True)
    if os.name == "nt":
        # Exit before main's CUDA-owning locals are finalized on Windows.
        sys.stderr.flush()
        from main import _hard_exit
        _hard_exit(0)
    return 0


if __name__ == "__main__":
    code = main()
    # Same shutdown strategy as the portable app: avoid native CUDA finalizers.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
