from __future__ import annotations

import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "App"))

from core.caption import Captioner  # noqa: E402
from core.embed import ClipEmbedder, load_rgb  # noqa: E402

SAMPLE = BASE / "Tools" / "sample_photos" / "park_1.jpg"


def main() -> int:
    import torch

    print("torch:", torch.__version__, "cuda:", torch.version.cuda,
          "available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))

    started = time.time()
    embedder = ClipEmbedder("auto")
    embedder.load()
    print(
        f"{embedder.backend} ({embedder.cache_tag}, dim={embedder.dim}) loaded in "
        f"{time.time() - started:.1f}s, device: {embedder.device_name()}"
    )
    text = embedder.text_embeddings(["a photo of a park", "a photo of a beach"])
    print("text embeddings:", text.shape, "norms:", text.sum(axis=1))

    started = time.time()
    captioner = Captioner("auto")
    caption = captioner.caption(load_rgb(SAMPLE, 768))
    print(f"caption ({captioner.backend}) in {time.time() - started:.1f}s:")
    print(" ", caption)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
