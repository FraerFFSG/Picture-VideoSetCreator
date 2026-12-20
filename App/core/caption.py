from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CACHE_DIR, local_model_dir
from .embed import CLIP_DIM
from .naming import SCENE_LABELS

BLIP_ID = "Salesforce/blip-image-captioning-base"
_BLIP_LOCAL_NAME = "blip-image-captioning-base"

# Слова, для которых промпт «a photo with a ... background» точнее,
# чем «a photo of a ...».
_MODIFIER_LABELS = {
    "white", "black", "red", "blue", "green", "grey", "gray",
    "wooden", "brick", "concrete", "marble", "neon", "golden", "vintage",
    "indoor", "outdoor", "sunset", "sunrise", "night", "evening",
}


class CaptionCache:
    """Кэш подписей кадров (путь+mtime), чтобы не гонять VLM повторно."""

    def __init__(self):
        self.path = CACHE_DIR / "captions.json"
        self.items: dict[str, str] = {}
        self.dirty = False
        try:
            self.items = {
                str(k): str(v)
                for k, v in json.loads(self.path.read_text(encoding="utf-8")).items()
            }
        except (OSError, ValueError):
            self.items = {}

    @staticmethod
    def key(photo) -> str:
        return photo.cache_key

    def get(self, photo) -> str | None:
        return self.items.get(self.key(photo))

    def put(self, photo, caption: str) -> None:
        self.items[self.key(photo)] = caption
        self.dirty = True

    def save(self) -> None:
        if not self.dirty:
            return
        try:
            self.path.write_text(
                json.dumps(self.items, ensure_ascii=False), encoding="utf-8"
            )
            self.dirty = False
        except OSError:
            pass


class Captioner:
    """Короткие подписи кадров через BLIP (английский, один кадр на сет)."""

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self.device = None
        self.dtype = None
        self.processor = None
        self.model = None
        self.backend = "BLIP"
        self.error = ""

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _pick_device(self):
        import torch

        if self.device_pref == "cpu":
            return torch.device("cpu")
        return (
            torch.device("cuda")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        from transformers.models.blip import (
            BlipForConditionalGeneration,
            BlipProcessor,
        )

        self.device = self._pick_device()
        self.dtype = torch.float32
        ref = local_model_dir(_BLIP_LOCAL_NAME) or BLIP_ID
        self.processor = BlipProcessor.from_pretrained(ref)
        self.model = BlipForConditionalGeneration.from_pretrained(
            ref, dtype=self.dtype
        )
        self.model = self.model.to(self.device).eval()

    def caption(self, image: Image.Image) -> str:
        import torch

        self.load()
        inputs = self.processor(images=image, return_tensors="pt")
        moved = {}
        for key, value in inputs.items():
            if hasattr(value, "is_floating_point") and value.is_floating_point():
                moved[key] = value.to(self.device, dtype=self.dtype)
            else:
                moved[key] = value.to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **moved, max_new_tokens=48, num_beams=3, do_sample=False
            )
        return self.processor.batch_decode(
            generated, skip_special_tokens=True
        )[0].strip()


class SceneNamer:
    """Резервный нейминг: выбирает сцену из словаря по CLIP-эмбеддингу."""

    _PROMPTS = [
        (
            f"a photo with a {label} background"
            if label in _MODIFIER_LABELS
            else f"a photo of a {label}"
        )
        for label in SCENE_LABELS
    ]

    def __init__(self, embedder):
        self.embedder = embedder
        self._text_emb: np.ndarray | None = None

    def _ensure(self) -> None:
        if self._text_emb is not None:
            return
        dim = int(getattr(self.embedder, "dim", CLIP_DIM))
        model_tag = str(getattr(self.embedder, "cache_tag", "clip"))
        expected = (len(SCENE_LABELS), dim)
        path = CACHE_DIR / "clip_scene_labels_v1.npz"
        try:
            data = np.load(path)
            vectors = np.asarray(data["v"], dtype=np.float32)
            stored = str(np.asarray(data["sig"]).item())
            if vectors.shape != expected or stored != model_tag:
                raise ValueError("stale")
            self._text_emb = vectors
        except (OSError, ValueError, KeyError):
            self._text_emb = self.embedder.text_embeddings(self._PROMPTS)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    path, v=self._text_emb, sig=np.array(model_tag)
                )
            except OSError:
                pass

    def best_label(self, image_embedding: np.ndarray) -> str:
        self._ensure()
        scores = self._text_emb @ np.asarray(image_embedding, dtype=np.float32)
        return SCENE_LABELS[int(np.argmax(scores))]
