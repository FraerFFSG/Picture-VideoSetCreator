from __future__ import annotations

import json
import logging
import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

# Корень портативной сборки: <root>/App/core/config.py
BASE_DIR = Path(__file__).resolve().parents[2]
APP_DIR = BASE_DIR / "App"
MODELS_DIR = BASE_DIR / "Models"
CONFIG_DIR = BASE_DIR / "Config"
CACHE_DIR = CONFIG_DIR / "cache"
TEMP_DIR = BASE_DIR / "temp"
SETTINGS_PATH = CONFIG_DIR / "settings.json"
ACTIONS_PATH = CONFIG_DIR / "actions.json"
NAME_WORDS_PATH = CONFIG_DIR / "name_words.json"
FACETS_PATH = CONFIG_DIR / "facets.json"
PROFILES_PATH = CONFIG_DIR / "profiles.json"
LOG_PATH = CONFIG_DIR / "app.log"

# Временные файлы (ffmpeg, библиотеки, tempfile) — только внутри папки приложения.
TEMP_DIR.mkdir(parents=True, exist_ok=True)
for _name in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_name] = str(TEMP_DIR)

# Все модели и кэши — только внутри папки приложения.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf"))
os.environ.setdefault("HF_HUB_CACHE", str(MODELS_DIR / "hf" / "hub"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# transformers 5 грузит веса в фоновом потоке; на Python 3.15 + Windows это
# приводит к access violation. Синхронная загрузка надёжнее и ненамного медленнее.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")


def local_model_dir(name: str) -> str | None:
    """Путь к локальной папке модели, если веса лежат рядом с приложением."""
    path = MODELS_DIR / name
    if not (path / "config.json").exists():
        return None
    if (path / "model.safetensors").exists() or (path / "pytorch_model.bin").exists():
        return str(path)
    return None


if (
    local_model_dir("clip-vit-base-patch32")
    and local_model_dir("dinov2-base")
    and local_model_dir("yolos-tiny")
    and local_model_dir("blip-image-captioning-base")
):
    # Модели лежат рядом с приложением: сеть при запуске не нужна.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v"}
MEDIA_EXTS = SUPPORTED_EXTS | VIDEO_EXTS

DEFAULT_THRESHOLD = 0.20
DEFAULT_MIN_SET = 7
DEFAULT_MIN_VIDEO_SET = 3
OLD_DEFAULT_MIN_SET = 9
DEFAULT_NAME_LEN = 15


@dataclass
class Settings:
    min_set_size: int = DEFAULT_MIN_SET
    min_video_set_size: int = DEFAULT_MIN_VIDEO_SET
    threshold: float = DEFAULT_THRESHOLD
    name_max_len: int = DEFAULT_NAME_LEN
    use_exif: bool = True
    exif_weight: float = 0.15
    use_themes: bool = True
    use_name_sets: bool = True
    device: str = "auto"  # auto | gpu | cpu
    use_videos: bool = True
    video_max_duration: int = 180
    video_frames: int = 10
    video_threshold: float = 0.20
    video_mix_penalty: float = 0.03
    name_template: str = ""
    path_template: str = "{name}"
    filter_bad_quality: bool = False
    quality_min_side: int = 480
    quality_blur: float = 35.0
    quality_dark: float = 35.0
    quality_bright: float = 230.0
    quality_detect_screenshots: bool = True
    split_by_clothing_color: bool = True
    split_by_text: bool = False
    find_duplicates_first: bool = True
    duplicate_max_distance: int = 6
    weight_semantic: float = 0.45
    weight_dino: float = 0.35
    weight_color: float = 0.12
    weight_pose: float = 0.08
    nsfw_threshold_photo: float = 0.50
    nsfw_threshold_video: float = 0.50
    nsfw_threshold_live: float = 0.50
    nsfw_threshold_anime: float = 0.50
    nsfw_threshold_cartoon: float = 0.50
    nsfw_threshold_cgi: float = 0.50
    vlm_enabled: bool = True
    vlm_verify_color: bool = True
    vlm_verify_action: bool = True
    vlm_extended_limit: int = 60
    vlm_model_path: str = str(
        MODELS_DIR / "vlm-qwen3.5-9b-uncensored"
        / "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
    )
    vlm_mmproj_path: str = str(
        MODELS_DIR / "vlm-qwen3.5-9b-uncensored"
        / "mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
    )
    vlm_server_path: str = str(
        BASE_DIR / "Runtime" / "llama" / "llama-server.exe"
    )
    vlm_nsfw_low: float = 0.25
    vlm_nsfw_high: float = 0.75
    vlm_gpu_layers: int = 99
    window_geometry: str = ""
    sets_splitter_state: str = ""
    leftovers_splitter_state: str = ""
    preview_tile_size: int = 84
    leftover_tile_size: int = 72
    last_folder: str = ""

    def clamp(self) -> "Settings":
        self.min_set_size = max(2, min(20, int(self.min_set_size)))
        self.min_video_set_size = max(
            2, min(20, int(self.min_video_set_size))
        )
        self.threshold = round(max(0.05, min(0.45, float(self.threshold))), 3)
        self.name_max_len = max(12, min(48, int(self.name_max_len)))
        self.exif_weight = round(max(0.0, min(0.3, float(self.exif_weight))), 2)
        self.video_max_duration = max(10, min(900, int(self.video_max_duration)))
        self.video_frames = max(3, min(24, int(self.video_frames)))
        self.video_threshold = round(
            max(0.05, min(0.45, float(self.video_threshold))), 3
        )
        self.video_mix_penalty = round(
            max(0.0, min(0.15, float(self.video_mix_penalty))), 3
        )
        self.name_template = str(self.name_template or "").strip()
        self.path_template = str(self.path_template or "{name}").strip()
        if not self.path_template:
            self.path_template = "{name}"
        self.filter_bad_quality = bool(self.filter_bad_quality)
        self.quality_min_side = max(100, min(4000, int(self.quality_min_side)))
        self.quality_blur = round(
            max(0.0, min(300.0, float(self.quality_blur))), 1
        )
        self.quality_dark = round(
            max(0.0, min(128.0, float(self.quality_dark))), 1
        )
        self.quality_bright = round(
            max(128.0, min(255.0, float(self.quality_bright))), 1
        )
        self.quality_detect_screenshots = bool(self.quality_detect_screenshots)
        self.split_by_clothing_color = bool(self.split_by_clothing_color)
        self.split_by_text = bool(self.split_by_text)
        self.find_duplicates_first = bool(self.find_duplicates_first)
        self.duplicate_max_distance = max(
            0, min(16, int(self.duplicate_max_distance or 0))
        )
        for name in (
            "weight_semantic",
            "weight_dino",
            "weight_color",
            "weight_pose",
        ):
            setattr(
                self,
                name,
                round(max(0.0, min(1.0, float(getattr(self, name)))), 3),
            )
        if self.weight_semantic + self.weight_dino <= 0.0:
            self.weight_semantic = 0.45
            self.weight_dino = 0.35
        for name in (
            "nsfw_threshold_photo",
            "nsfw_threshold_video",
            "nsfw_threshold_live",
            "nsfw_threshold_anime",
            "nsfw_threshold_cartoon",
            "nsfw_threshold_cgi",
        ):
            setattr(
                self,
                name,
                round(
                    max(0.05, min(0.95, float(getattr(self, name)))), 3
                ),
            )
        self.vlm_enabled = bool(self.vlm_enabled)
        self.vlm_verify_color = bool(self.vlm_verify_color)
        self.vlm_verify_action = bool(self.vlm_verify_action)
        self.vlm_extended_limit = max(
            0, min(1000, int(self.vlm_extended_limit))
        )
        self.vlm_model_path = str(self.vlm_model_path or "").strip()
        self.vlm_mmproj_path = str(self.vlm_mmproj_path or "").strip()
        self.vlm_server_path = str(self.vlm_server_path or "").strip()
        self.vlm_nsfw_low = round(
            max(0.0, min(0.95, float(self.vlm_nsfw_low))), 3
        )
        self.vlm_nsfw_high = round(
            max(0.05, min(1.0, float(self.vlm_nsfw_high))), 3
        )
        if self.vlm_nsfw_high <= self.vlm_nsfw_low:
            self.vlm_nsfw_high = min(1.0, self.vlm_nsfw_low + 0.05)
        self.vlm_gpu_layers = max(0, min(999, int(self.vlm_gpu_layers)))
        self.preview_tile_size = max(
            48, min(160, int(self.preview_tile_size or 84))
        )
        self.leftover_tile_size = max(
            44, min(140, int(self.leftover_tile_size or 72))
        )
        self.window_geometry = str(self.window_geometry or "")[:8192]
        self.sets_splitter_state = str(self.sets_splitter_state or "")[:8192]
        self.leftovers_splitter_state = str(self.leftovers_splitter_state or "")[:8192]
        if self.device not in ("auto", "gpu", "cpu"):
            self.device = "auto"
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Settings":
        """Recover valid fields independently when a settings file is damaged."""
        defaults = cls()
        values = {}
        for name, default in defaults.to_dict().items():
            if name not in data:
                continue
            value = data[name]
            try:
                if isinstance(default, bool):
                    if isinstance(value, str):
                        value = value.strip().lower()
                        if value not in ("true", "false", "yes", "no", "on", "off", "1", "0"):
                            raise ValueError("invalid boolean")
                        value = value in ("true", "yes", "on", "1")
                    elif value not in (True, False, 0, 1):
                        raise ValueError("invalid boolean")
                    else:
                        value = bool(value)
                elif isinstance(default, (int, float)):
                    if isinstance(value, bool) or not math.isfinite(float(value)):
                        raise ValueError("invalid number")
                    value = type(default)(value)
                elif isinstance(default, str):
                    if not isinstance(value, str):
                        raise ValueError("invalid string")
                values[name] = value
            except (TypeError, ValueError, OverflowError):
                log.warning("Некорректный параметр %s: использовано значение по умолчанию", name)
        return cls(**values).clamp()


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, CACHE_DIR, MODELS_DIR, TEMP_DIR):
        d.mkdir(parents=True, exist_ok=True)


def prepare_temp_dir() -> None:
    """Очищает временную папку от прошлого запуска и создаёт заново."""
    try:
        if TEMP_DIR.exists():
            shutil.rmtree(TEMP_DIR, ignore_errors=True)
    except OSError:
        pass
    TEMP_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_temp_dir() -> None:
    """Удаляет все временные файлы при закрытии приложения."""
    try:
        if TEMP_DIR.exists():
            shutil.rmtree(TEMP_DIR, ignore_errors=True)
    except OSError:
        pass


def load_settings() -> Settings:
    ensure_dirs()
    data = {}
    for path in (SETTINGS_PATH, SETTINGS_PATH.with_suffix(".json.bak")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict):
                raise ValueError("settings must be an object")
        except (OSError, ValueError):
            continue
        data = raw
        if path != SETTINGS_PATH:
            log.warning("Настройки восстановлены из %s", path.name)
        break
    settings = Settings.from_dict(data)
    if "min_video_set_size" not in data and settings.min_set_size == OLD_DEFAULT_MIN_SET:
        settings.min_set_size = DEFAULT_MIN_SET
    defaults = Settings()
    for name in ("vlm_model_path", "vlm_mmproj_path", "vlm_server_path"):
        value = getattr(settings, name)
        if not value or "llmmodel" in value.lower():
            setattr(settings, name, getattr(defaults, name))
    return settings


def _atomic_json(path: Path, data: dict) -> None:
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_settings(settings: Settings) -> None:
    ensure_dirs()
    data = settings.to_dict()
    try:
        previous = json.loads(SETTINGS_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        previous = None
    if previous == data:
        return
    if isinstance(previous, dict):
        try:
            _atomic_json(SETTINGS_PATH.with_suffix(".json.bak"), previous)
        except (OSError, ValueError):
            log.warning("Не удалось обновить резервную копию настроек", exc_info=True)
    _atomic_json(SETTINGS_PATH, data)
