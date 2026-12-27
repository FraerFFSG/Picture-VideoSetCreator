from __future__ import annotations

import os
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

os.environ.setdefault("HF_HOME", str(BASE / "Models" / "hf"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Явный запуск загрузчика должен иметь доступ к сети, даже если в окружении
# остался офлайн-флаг от приложения.
for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.pop(_name, None)

from huggingface_hub import snapshot_download  # noqa: E402

CLIP_ID = "openai/clip-vit-base-patch32"
BLIP_ID = "Salesforce/blip-image-captioning-base"

JOBS = [
    (
        "CLIP",
        CLIP_ID,
        "clip-vit-base-patch32",
        [
            "*.json", "*.txt", "*.safetensors", "*.bin", "*.model",
            "tokenizer*",
        ],
    ),
    (
        "BLIP",
        BLIP_ID,
        "blip-image-captioning-base",
        [
            "*.json", "*.txt", "*.safetensors", "*.model", "tokenizer*",
            "vocab.txt", "pytorch_model.bin",
        ],
    ),
    (
        "DINOv2",
        "facebook/dinov2-base",
        "dinov2-base",
        ["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"],
    ),
    (
        "YOLOS",
        "hustvl/yolos-tiny",
        "yolos-tiny",
        ["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"],
    ),
    (
        "SigLIP (стиль/сцены/NSFW-действия)",
        "google/siglip-base-patch16-384",
        "siglip-base-patch16-384",
        [
            "*.json", "*.txt", "*.model", "model.safetensors",
            "tokenizer*", "vocab*", "merges*",
        ],
    ),
    (
        "NSFW-классификатор",
        "Falconsai/nsfw_image_detection",
        "nsfw-image-detection",
        ["*.json", "model.safetensors"],
    ),
    (
        "X-CLIP (видео-действия)",
        "microsoft/xclip-base-patch32",
        "xclip-base-patch32",
        [
            "*.json", "*.txt", "model.safetensors", "tokenizer*",
            "vocab*", "merges*",
        ],
    ),
    (
        "Сегментация одежды", "mattmdjaga/segformer_b2_clothes", "segformer-b2-clothes",
        ["config.json", "preprocessor_config.json", "model.safetensors", "README.md"],
    ),

]


def _present(local_name: str) -> bool:
    folder = BASE / "Models" / local_name
    if not (folder / "config.json").exists():
        return False
    return (folder / "model.safetensors").exists() or (
        folder / "pytorch_model.bin"
    ).exists()


def main() -> int:
    errors: list[tuple[str, str]] = []
    for label, repo_id, local_name, patterns in JOBS:
        if _present(local_name):
            print(f"{label}: уже установлено, пропускаю")
            continue
        print(f"{label}: {repo_id}")
        try:
            snapshot_download(
                repo_id,
                local_dir=BASE / "Models" / local_name,
                allow_patterns=patterns,
                revision="584abc1e1d260e23c0fc627c5217a09b2b461046" if local_name=="segformer-b2-clothes" else None,
            )
            if not _present(local_name):
                raise RuntimeError("скачались не все файлы модели")
        except Exception as exc:  # noqa: BLE001
            print(f"  не удалось: {exc}")
            errors.append((label, str(exc)))
    if errors:
        print("\nНе удалось скачать:")
        for label, message in errors:
            print(f"  - {label}: {message}")
        print(
            "Если huggingface.co недоступен напрямую, задайте зеркало: "
            "set HF_ENDPOINT=https://hf-mirror.com"
        )
        return 1
    print("Готово:", BASE / "Models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
