from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import CACHE_DIR, local_model_dir
from .models import Photo

SIGLIP_MODEL_ID = "google/siglip-base-patch16-384"
SIGLIP_LOCAL_NAME = "siglip-base-patch16-384"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DINO_MODEL_ID = "facebook/dinov2-base"
CLIP_LOCAL_NAME = "clip-vit-base-patch32"
DINO_LOCAL_NAME = "dinov2-base"

# Веса смеси. Косинус по объединённому вектору равен
# w_semantic * cos_semantic + w_dino * cos_dino (веса в сумме 1).
FUSION_CLIP_WEIGHT = 0.5
FUSION_DINO_WEIGHT = 0.5

# CLIP_DIM — размерность старого CLIP и запасной вариант, если SigLIP нет.
CLIP_DIM = 512
DINO_DIM = 768


def load_rgb(path: Path, max_side: int = 512) -> Image.Image:
    with Image.open(path) as im:
        try:
            im.draft("RGB", (max_side * 2, max_side * 2))
        except Exception:
            pass
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        if max(im.size) > max_side:
            im = im.copy()
            im.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        else:
            im = im.copy()
    return im


def _to_features(output):
    """transformers v5 возвращает BaseModelOutputWithPooling вместо тензора."""
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if isinstance(output, tuple):
        return output[0]
    return output


def fuse_embeddings(clip: np.ndarray, dino: np.ndarray) -> np.ndarray:
    if clip.shape[0] != dino.shape[0]:
        raise ValueError("Размеры эмбеддингов не совпадают")
    fused = np.concatenate(
        [
            clip.astype(np.float32) * np.sqrt(FUSION_CLIP_WEIGHT),
            dino.astype(np.float32) * np.sqrt(FUSION_DINO_WEIGHT),
        ],
        axis=1,
    )
    norms = np.linalg.norm(fused, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (fused / norms).astype(np.float32)


class EmbeddingCache:
    """Кэш объединённых векторов по относительному пути, mtime и размеру.

    Векторы дописываются в бинарный файл .bin (float32) небольшими партиями,
    а JSON хранит только ключи и число записей. Это позволяет сохранять
    прогресс после каждой партии без перезаписи и сжатия всего кэша.
    Старый формат .npz читается и при первом сохранении переносится в .bin.
    """

    def __init__(self, folder: Path, tag: str):
        digest = hashlib.md5(
            f"{folder.resolve()}|{tag}".encode("utf-8")
        ).hexdigest()[:12]
        self.npz_path = CACHE_DIR / f"emb_{digest}.npz"
        self.bin_path = CACHE_DIR / f"emb_{digest}.bin"
        self.meta_path = CACHE_DIR / f"emb_{digest}.json"
        self.keys: dict[str, int] = {}
        self.vectors: list[np.ndarray] = []
        self.dim = 0
        self.saved_count = 0
        self.dirty = False
        self._load()

    def _reset(self) -> None:
        self.keys = {}
        self.vectors = []
        self.dim = 0
        self.saved_count = 0
        self.dirty = False

    def _load(self) -> None:
        # Новый формат: append-only .bin + JSON с ключами.
        if self.bin_path.exists() and self.meta_path.exists():
            try:
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                keys = {str(k): int(v) for k, v in meta["keys"].items()}
                dim = int(meta.get("dim", 0))
                count = int(meta.get("count", len(keys)))
                if dim <= 0 or count < 0:
                    raise ValueError("bad cache meta")
                raw = np.fromfile(self.bin_path, dtype=np.float32)
                rows = int(raw.size // dim) if dim else 0
                if rows < count:
                    raise ValueError("short cache file")
                vectors = raw[: count * dim].reshape(count, dim)
                self.keys = {
                    key: value
                    for key, value in keys.items()
                    if 0 <= value < count
                }
                self.vectors = [vectors[i] for i in range(count)]
                self.dim = dim
                self.saved_count = count
                if rows > count:
                    # Аварийное завершение между записью .bin и JSON:
                    # отбрасываем недописанный хвост.
                    try:
                        with open(self.bin_path, "r+b") as handle:
                            handle.truncate(count * dim * 4)
                    except OSError:
                        pass
                return
            except (OSError, ValueError, KeyError, TypeError):
                self._reset()

        # Старый формат: сжатый .npz.
        if self.npz_path.exists() and self.meta_path.exists():
            try:
                data = np.load(self.npz_path)
                vectors = np.asarray(data["v"], dtype=np.float32)
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                self.keys = {str(k): int(v) for k, v in meta["keys"].items()}
                if vectors.ndim != 2:
                    raise ValueError("bad cache shape")
                self.dim = int(vectors.shape[1])
                self.vectors = [vectors[i] for i in range(vectors.shape[0])]
                # Перенос в .bin произойдёт при первом save().
                self.saved_count = 0
                self.dirty = bool(self.vectors)
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                self._reset()

    def get(self, photo: Photo) -> np.ndarray | None:
        index = self.keys.get(photo.cache_key)
        if index is None or index >= len(self.vectors):
            return None
        return self.vectors[index]

    def put(self, photo: Photo, vector: np.ndarray) -> None:
        arr = np.asarray(vector, dtype=np.float32).reshape(-1)
        if self.dim == 0:
            self.dim = int(arr.shape[0])
        if arr.shape[0] != self.dim:
            raise ValueError("Размерность вектора не совпадает с кэшем")
        self.keys[photo.cache_key] = len(self.vectors)
        self.vectors.append(arr)
        self.dirty = True

    def save(self) -> None:
        if not self.dirty or not self.vectors or self.dim <= 0:
            return
        try:
            self.bin_path.parent.mkdir(parents=True, exist_ok=True)
            count = len(self.vectors)
            rewrite = (
                self.saved_count <= 0
                or self.saved_count > count
                or not self.bin_path.exists()
            )
            if not rewrite:
                try:
                    size = self.bin_path.stat().st_size
                except OSError:
                    size = -1
                rewrite = size != self.saved_count * self.dim * 4
            if rewrite:
                np.stack(self.vectors).astype(np.float32).tofile(self.bin_path)
            else:
                new_vectors = self.vectors[self.saved_count :]
                if new_vectors:
                    with open(self.bin_path, "ab") as handle:
                        np.stack(new_vectors).astype(np.float32).tofile(handle)
            meta = {
                "dim": int(self.dim),
                "count": int(count),
                "keys": self.keys,
            }
            tmp = self.meta_path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(meta, ensure_ascii=False), encoding="utf-8"
            )
            tmp.replace(self.meta_path)
            self.saved_count = count
            self.dirty = False
        except (OSError, ValueError, IndexError):
            pass


def _pick_device(pref: str):
    import torch

    if pref == "cpu":
        return torch.device("cpu")
    return (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )


def _is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text and ("cuda" in text or "gpu" in text)


def _auto_batch_size(
    device, per_item_bytes: int, default: int, maximum: int
) -> int:
    """Подбирает размер батча по свободной видеопамяти (с запасом)."""
    if device is None or getattr(device, "type", "") != "cuda":
        return max(1, int(default))
    try:
        import torch

        index = (
            device.index
            if getattr(device, "index", None) is not None
            else torch.cuda.current_device()
        )
        free, _total = torch.cuda.mem_get_info(index)
        budget = int(free * 0.55)
        auto = budget // max(1, int(per_item_bytes))
        return int(max(4, min(maximum, auto)))
    except Exception:
        return max(1, int(default))


class ClipEmbedder:
    """Семантический image-text эмбеддер.

    Основной режим — SigLIP (google/siglip-base-patch16-384), который заметно
    лучше CLIP ViT-B/32 различает стиль, объекты, эротику и сцены. Если весов
    SigLIP нет рядом с приложением, автоматически используется старый CLIP.
    Имя класса сохранено для совместимости с остальным кодом.
    """

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self.device = None
        self.dtype = None
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.tokenizer_pad_id = 1
        self.backend = "unloaded"  # siglip | clip
        self.cache_tag = "unloaded"
        self.dim = CLIP_DIM
        self.similarity_scale = 100.0
        self.describe()

    def describe(self) -> None:
        """Read model identity without importing torch or loading weights."""
        if self.loaded:
            return
        ref = local_model_dir(SIGLIP_LOCAL_NAME)
        self.backend = "siglip" if ref else "clip"
        self.cache_tag = SIGLIP_LOCAL_NAME if ref else CLIP_LOCAL_NAME
        self.dim = 768 if ref else CLIP_DIM
        self.similarity_scale = 118.0 if ref else 100.0
        if ref:
            try:
                config = json.loads((Path(ref) / "config.json").read_text(encoding="utf-8"))
                self.dim = int(config.get("text_config", {}).get("hidden_size", 768))
            except (OSError, ValueError, TypeError):
                pass
        try:
            meta = json.loads((CACHE_DIR / f"{self.cache_tag}_metadata.json").read_text(encoding="utf-8"))
            self.similarity_scale = float(meta["similarity_scale"])
        except (OSError, ValueError, TypeError, KeyError):
            pass

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def device_name(self) -> str:
        if self.device is None:
            return "не загружено"
        if self.device.type == "cuda":
            import torch

            return f"GPU: {torch.cuda.get_device_name(self.device)}"
        return "CPU"

    def load(self) -> None:
        if self.loaded:
            return
        import torch

        self.device = _pick_device(self.device_pref)
        siglip_ref = local_model_dir(SIGLIP_LOCAL_NAME)
        if siglip_ref:
            self._load_siglip(torch, siglip_ref)
        else:
            self._load_clip(torch)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            (CACHE_DIR / f"{self.cache_tag}_metadata.json").write_text(
                json.dumps({"similarity_scale": self.similarity_scale}), encoding="utf-8")
        except OSError:
            pass

    def _load_siglip(self, torch, ref: str) -> None:
        from tokenizers import Tokenizer
        from transformers import AutoImageProcessor, SiglipModel

        self.backend = "siglip"
        self.cache_tag = SIGLIP_LOCAL_NAME
        self.dtype = torch.float32
        self.processor = AutoImageProcessor.from_pretrained(ref)
        self.model = SiglipModel.from_pretrained(ref).to(self.device).eval()
        max_length = int(
            getattr(self.model.config.text_config, "max_position_embeddings", 64)
        )
        tokenizer = Tokenizer.from_file(str(Path(ref) / "tokenizer.json"))
        eos_id = tokenizer.token_to_id("</s>")
        self.tokenizer_pad_id = int(eos_id) if eos_id is not None else 1
        tokenizer.enable_truncation(max_length=max_length)
        tokenizer.enable_padding(
            length=max_length,
            pad_id=self.tokenizer_pad_id,
            pad_token="</s>",
        )
        self.tokenizer = tokenizer
        self.dim = int(
            getattr(self.model.config.text_config, "hidden_size", 768)
        )
        try:
            scale = float(self.model.logit_scale.exp().float().item())
            if np.isfinite(scale) and scale > 1.0:
                self.similarity_scale = scale
        except Exception:
            self.similarity_scale = 118.0

    def _load_clip(self, torch) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.backend = "clip"
        self.cache_tag = CLIP_LOCAL_NAME
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        ref = local_model_dir(CLIP_LOCAL_NAME) or CLIP_MODEL_ID
        self.processor = CLIPProcessor.from_pretrained(ref)
        try:
            model = CLIPModel.from_pretrained(ref, dtype=self.dtype)
        except TypeError:
            model = CLIPModel.from_pretrained(ref, torch_dtype=self.dtype)
        self.model = model.to(self.device).eval()
        self.dim = CLIP_DIM
        self.similarity_scale = 100.0

    def _autocast(self):
        import torch

        if self.device is not None and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _embed_chunk(self, chunk: list[Image.Image]) -> np.ndarray:
        import torch

        try:
            inputs = self.processor(images=chunk, return_tensors="pt")
            if self.backend == "siglip":
                pixel_values = inputs["pixel_values"].to(self.device)
                with torch.inference_mode(), self._autocast():
                    output = self.model.get_image_features(
                        pixel_values=pixel_values
                    )
            else:
                pixel_values = inputs["pixel_values"].to(
                    self.device, dtype=self.dtype
                )
                with torch.inference_mode():
                    output = self.model.get_image_features(
                        pixel_values=pixel_values
                    )
            features = _to_features(output).float()
            features = features / features.norm(dim=-1, keepdim=True)
            return features.cpu().numpy()
        except RuntimeError as exc:
            if (
                self.device is not None
                and self.device.type == "cuda"
                and _is_cuda_oom(exc)
                and len(chunk) > 1
            ):
                torch.cuda.empty_cache()
                mid = len(chunk) // 2
                return np.vstack(
                    [
                        self._embed_chunk(chunk[:mid]),
                        self._embed_chunk(chunk[mid:]),
                    ]
                )
            raise

    def _batch_size(self) -> int:
        if self.backend == "siglip":
            return _auto_batch_size(
                self.device, 64 * 1024 * 1024, 16, 48
            )
        return _auto_batch_size(
            self.device, 24 * 1024 * 1024, 16, 64
        )

    def embed_images(
        self,
        images: list[Image.Image],
        progress=None,
        should_cancel=None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.load()
        if batch_size is None:
            batch_size = self._batch_size()
        total = len(images)
        result = np.zeros((total, self.dim), dtype=np.float32)
        for start in range(0, total, batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = images[start : start + batch_size]
            result[start : start + len(chunk)] = self._embed_chunk(chunk)
            if progress:
                progress(min(start + len(chunk), total), total)
        return result

    def embed_photos(
        self,
        photos: list[Photo],
        progress=None,
        should_cancel=None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.load()
        if batch_size is None:
            batch_size = self._batch_size()
        total = len(photos)
        result = np.zeros((total, self.dim), dtype=np.float32)
        done = 0

        for start in range(0, total, batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")

            chunk = photos[start : start + batch_size]
            images = []
            valid: list[int] = []
            for offset, photo in enumerate(chunk):
                try:
                    images.append(load_rgb(photo.path))
                    valid.append(start + offset)
                except OSError:
                    continue

            if images:
                vectors = self._embed_chunk(images)
                for j, idx in enumerate(valid):
                    result[idx] = vectors[j]

            done += len(chunk)
            if progress:
                progress(min(done, total), total)

        return result

    def text_embeddings(self, labels: list[str]) -> np.ndarray:
        import torch

        self.load()
        if self.backend == "siglip":
            encodings = self.tokenizer.encode_batch(list(labels))
            input_ids = torch.tensor(
                [encoding.ids for encoding in encodings],
                dtype=torch.long,
                device=self.device,
            )
            attention_mask = torch.tensor(
                [encoding.attention_mask for encoding in encodings],
                dtype=torch.long,
                device=self.device,
            )
            with torch.inference_mode(), self._autocast():
                output = self.model.get_text_features(
                    input_ids=input_ids, attention_mask=attention_mask
                )
        else:
            inputs = self.processor(
                text=labels,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                output = self.model.get_text_features(**inputs)
        features = _to_features(output).float()
        features = features / features.norm(dim=-1, keepdim=True)
        return features.cpu().numpy()


class DinoEmbedder:
    """Визуальный эмбеддер DINOv2: лучше CLIP различает «то же место»."""

    def __init__(self, device_pref: str = "auto"):
        self.device_pref = device_pref
        self.device = None
        self.model = None
        self.processor = None

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.loaded:
            return
        import torch
        from transformers import AutoImageProcessor, Dinov2Model

        self.device = _pick_device(self.device_pref)
        ref = local_model_dir(DINO_LOCAL_NAME) or DINO_MODEL_ID
        self.processor = AutoImageProcessor.from_pretrained(ref)
        self.model = Dinov2Model.from_pretrained(ref).to(self.device).eval()

    def _forward(self, pixel_values):
        import torch

        if self.device is not None and self.device.type == "cuda":
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16)
        else:
            ctx = contextlib.nullcontext()
        with torch.inference_mode(), ctx:
            output = self.model(pixel_values=pixel_values)
        cls = output.last_hidden_state[:, 0].float()
        return cls / cls.norm(dim=-1, keepdim=True)

    def _embed_chunk(self, chunk: list[Image.Image]) -> np.ndarray:
        import torch

        try:
            inputs = self.processor(images=chunk, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(self.device)
            cls = self._forward(pixel_values)
            return cls.cpu().numpy()
        except RuntimeError as exc:
            if (
                self.device is not None
                and self.device.type == "cuda"
                and _is_cuda_oom(exc)
                and len(chunk) > 1
            ):
                torch.cuda.empty_cache()
                mid = len(chunk) // 2
                return np.vstack(
                    [
                        self._embed_chunk(chunk[:mid]),
                        self._embed_chunk(chunk[mid:]),
                    ]
                )
            raise

    def embed_images(
        self,
        images: list[Image.Image],
        progress=None,
        should_cancel=None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.load()
        if batch_size is None:
            batch_size = _auto_batch_size(
                self.device, 80 * 1024 * 1024, 16, 32
            )
        total = len(images)
        result = np.zeros((total, DINO_DIM), dtype=np.float32)
        for start in range(0, total, batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")
            chunk = images[start : start + batch_size]
            result[start : start + len(chunk)] = self._embed_chunk(chunk)
            if progress:
                progress(min(start + len(chunk), total), total)
        return result

    def embed_photos(
        self,
        photos: list[Photo],
        progress=None,
        should_cancel=None,
        batch_size: int | None = None,
    ) -> np.ndarray:
        self.load()
        if batch_size is None:
            batch_size = _auto_batch_size(
                self.device, 80 * 1024 * 1024, 16, 32
            )
        total = len(photos)
        result = np.zeros((total, DINO_DIM), dtype=np.float32)
        done = 0

        for start in range(0, total, batch_size):
            if should_cancel and should_cancel():
                raise InterruptedError("cancelled")

            chunk = photos[start : start + batch_size]
            images = []
            valid: list[int] = []
            for offset, photo in enumerate(chunk):
                try:
                    images.append(load_rgb(photo.path, 518))
                    valid.append(start + offset)
                except OSError:
                    continue

            if images:
                vectors = self._embed_chunk(images)
                for j, idx in enumerate(valid):
                    result[idx] = vectors[j]

            done += len(chunk)
            if progress:
                progress(min(done, total), total)

        return result
