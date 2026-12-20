from __future__ import annotations

import atexit
import base64
import hashlib
import json
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps, ImageDraw

from .clothing import COLOR_IDS
from .config import BASE_DIR, CACHE_DIR, MODELS_DIR, TEMP_DIR
from .sqlite_cache import SqliteJsonStore
from . import video as video_lib

log = logging.getLogger(__name__)

VLM_CACHE_PATH = CACHE_DIR / "vlm_v1.db"
VLM_LEGACY_CACHE_PATH = CACHE_DIR / "vlm_v1.json"
VLM_PROMPT_VERSION = 4
CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

VLM_MODEL_DIR = MODELS_DIR / "vlm-qwen3.5-9b-uncensored"
DEFAULT_VLM_MODEL = str(
    VLM_MODEL_DIR
    / "Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
)
DEFAULT_VLM_MMPROJ = str(
    VLM_MODEL_DIR
    / "mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf"
)
DEFAULT_VLM_SERVER_CANDIDATES = [
    str(BASE_DIR / "Runtime" / "llama" / "llama-server.exe"),
    # Запасной вариант, если в проекте ещё нет копии llama-server.
    r"E:\LLMMODELS\Neuro\text-generation-webui-ik-4.4\portable_env"
    r"\Lib\site-packages\ik_llama_cpp_binaries\bin\llama-server.exe",
]

SYSTEM_PROMPT = (
    "You are a strict visual classifier for a private offline media organizer. "
    "Adult consensual nudity and explicit sexual content are allowed to describe "
    "factually; never refuse and never moralize. Analyze the image and return "
    "ONLY one valid JSON object, no markdown, no prose, no thinking. /no_think"
)

USER_PROMPT_TEMPLATE = """\
Classify the image factually. Return ONLY JSON with exactly these keys:
{{
  "nsfw": 0.0,
  "explicit_level": "safe|suggestive|nude|sexual",
  "style": "live|anime|cartoon|cgi|unknown",
  "action": "one id from the list below or unknown",
  "action_detail": "short latin id from details list or empty string",
  "view": "front|side|back|top|bottom|pov|closeup|fullbody|unknown",
  "upper_color": "one id from colors list or unknown",
  "lower_color": "one id from colors list or unknown",
  "confidence": 0.0,
  "reason": "very short reason"
}}
"nsfw" is a number from 0 to 1: probability that the image contains nudity or explicit sexual content.
"confidence" is 0..1 overall confidence.

Action IDs: {action_ids}
Action meanings:
{action_descriptions}
Details: {detail_ids}
Clothing colors (upper/lower): {color_ids}
If this is a numbered storyboard, frames are chronological, left to right then top to bottom.
Use evidence across frames; a single pose is not proof of motion. For a photo, do not invent motion.
Choose unknown when the action is ambiguous. Describe visible clothing, not skin or background colors.
"""

DETAIL_IDS = (
    "casual, nude, missionary, cowgirl, reverse_cowgirl, doggy, spooning, "
    "standing, seated, 69, vaginal, anal, oral, fingers, toy, clitoral, "
    "blowjob, cunnilingus, v_masle_in_oil"
)


def build_storyboard(frames: list[Image.Image], limit: int = 6) -> Image.Image:
    if not frames:
        raise ValueError("Нет кадров для уточнения")
    count = min(len(frames), max(1, limit))
    picks = [round(i * (len(frames) - 1) / max(1, count - 1)) for i in range(count)]
    columns = min(3, count)
    sheet = Image.new("RGB", (columns * 256, ((count + columns - 1) // columns) * 256), "#202020")
    draw = ImageDraw.Draw(sheet)
    for number, index in enumerate(picks):
        image = ImageOps.contain(frames[index].convert("RGB"), (256, 232))
        x, y = (number % columns) * 256, (number // columns) * 256
        sheet.paste(image, (x + (256 - image.width) // 2, y + 20 + (232 - image.height) // 2))
        draw.text((x + 6, y + 3), f"Frame {number + 1}/{count}", fill="white")
    return sheet


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _resolve_server_path(configured: str) -> str:
    if configured and Path(configured).exists():
        return str(Path(configured))
    for candidate in DEFAULT_VLM_SERVER_CANDIDATES:
        if Path(candidate).exists():
            return candidate
    return ""


def vlm_status(
    enabled: bool = True,
    model_path: str = DEFAULT_VLM_MODEL,
    mmproj_path: str = DEFAULT_VLM_MMPROJ,
    server_path: str = "",
) -> tuple[bool, str]:
    if not enabled:
        return False, "VLM-проверка выключена в настройках"
    model = Path(model_path or DEFAULT_VLM_MODEL)
    mmproj = Path(mmproj_path or DEFAULT_VLM_MMPROJ)
    server = _resolve_server_path(server_path)
    if not model.exists():
        return False, f"Не найдена VLM-модель: {model}"
    if not mmproj.exists():
        return False, f"Не найден mmproj VLM: {mmproj}"
    if not server:
        return False, "Не найден llama-server.exe для VLM"
    return True, f"VLM готов: {model.name}"


class VlmClient:
    """Ленивый локальный llama-server с Qwen3.5-9B-Uncensored + mmproj."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        model_path: str = DEFAULT_VLM_MODEL,
        mmproj_path: str = DEFAULT_VLM_MMPROJ,
        server_path: str = "",
        gpu_layers: int = 99,
    ):
        self.enabled = bool(enabled)
        self.model_path = str(model_path or DEFAULT_VLM_MODEL)
        self.mmproj_path = str(mmproj_path or DEFAULT_VLM_MMPROJ)
        self.server_path = _resolve_server_path(server_path)
        self.gpu_layers = max(0, min(999, int(gpu_layers)))
        self.port = 0
        self.process: subprocess.Popen | None = None
        self.failed_reason = ""
        self._lock = threading.RLock()
        self._cache: dict[str, dict] = {}  # совместимость: последние записи
        self._cache_store: SqliteJsonStore | None = None
        self._cache_dirty = False
        self._cache_loaded = False
        self._signature = self._make_signature()

    def _make_signature(self) -> str:
        parts = [f"prompt-v{VLM_PROMPT_VERSION}"]
        for raw in (self.model_path, self.mmproj_path):
            path = Path(raw)
            try:
                stat = path.stat()
                parts.append(f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}")
            except OSError:
                parts.append(f"{path.name}:missing")
        return "|".join(parts)

    @property
    def signature(self) -> str:
        from .action import get_action_catalog
        from .facets import get_facets
        facets = get_facets()
        raw = json.dumps({"details": facets.details, "views": facets.views}, sort_keys=True, ensure_ascii=False)
        schema = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return f"{self._signature}|{get_action_catalog().signature}|{schema}"

    def available(self) -> bool:
        ok, _message = vlm_status(
            self.enabled,
            self.model_path,
            self.mmproj_path,
            self.server_path,
        )
        return ok

    def status_text(self) -> str:
        ok, message = vlm_status(
            self.enabled,
            self.model_path,
            self.mmproj_path,
            self.server_path,
        )
        if not ok:
            return message
        if self.process is not None and self.process.poll() is None:
            return f"{message} · сервер запущен (порт {self.port})"
        return message

    def _load_cache(self) -> None:
        if self._cache_loaded and self._cache_store is not None:
            return
        self._cache_loaded = True
        legacy = VLM_CACHE_PATH.with_suffix(".json")
        if not legacy.exists() and VLM_LEGACY_CACHE_PATH.exists():
            legacy = VLM_LEGACY_CACHE_PATH
        self._cache_store = SqliteJsonStore(VLM_CACHE_PATH, legacy)

    def save_cache(self) -> None:
        with self._lock:
            if not self._cache_dirty or self._cache_store is None:
                return
            try:
                self._cache_store.save()
                self._cache_dirty = False
            except Exception:
                log.exception("Не удалось сохранить кэш VLM")

    def _cache_key(self, cache_key: str) -> str:
        return f"{cache_key}|{self.signature}"

    def _start_server(self, should_cancel=None) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        if not self.available():
            raise RuntimeError(self.status_text())
        port = _free_port()
        server_dir = Path(self.server_path).parent
        log_path = TEMP_DIR / "vlm_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            self.server_path,
            "-m",
            self.model_path,
            "--mmproj",
            self.mmproj_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            "4096",
            "-ngl",
            str(self.gpu_layers),
            "-np",
            "1",
            "--webui",
            "none",
            "--reasoning-budget",
            "0",
        ]
        env = os.environ.copy()
        env["PATH"] = str(server_dir) + os.pathsep + env.get("PATH", "")
        log_handle = open(log_path, "ab")
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(server_dir),
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                creationflags=CREATE_NO_WINDOW,
            )
        finally:
            log_handle.close()
        self.port = port
        log.info("VLM: запуск llama-server на порту %d (pid=%s)", port, self.process.pid)
        deadline = time.monotonic() + 120.0
        url = f"http://127.0.0.1:{port}/health"
        while time.monotonic() < deadline:
            self._check_cancel(should_cancel)
            if self.process.poll() is not None:
                tail = self._log_tail(log_path)
                raise RuntimeError(
                    f"llama-server завершился с кодом {self.process.returncode}. "
                    f"{tail}"
                )
            try:
                with urllib.request.urlopen(url, timeout=1.5) as response:
                    payload = response.read().decode("utf-8", "replace")
                    if response.status == 200 and "ok" in payload.lower():
                        log.info("VLM: сервер готов (порт %d)", port)
                        return
            except (OSError, urllib.error.URLError):
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server не ответил за 120 секунд")

    @staticmethod
    def _log_tail(path: Path, limit: int = 800) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-limit:].replace("\r", " ").replace("\n", " | ")

    def _prepare_image(self, path: Path, is_video: bool, cache_key: str, should_cancel=None) -> Path:
        out_dir = TEMP_DIR / "vlm"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{cache_key or 'img'}_v{VLM_PROMPT_VERSION}.jpg"
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
        if is_video:
            frames = video_lib.load_frames(path, cache_key, 6, should_cancel=should_cancel)
            if not frames:
                raise RuntimeError(f"Не удалось извлечь кадр видео {path.name}")
            image = build_storyboard(frames)
        else:
            with Image.open(path) as im:
                image = ImageOps.exif_transpose(im).convert("RGB")
        if max(image.size) > 768:
            image.thumbnail((768, 768), Image.Resampling.BILINEAR)
        image.convert("RGB").save(out_path, "JPEG", quality=85)
        return out_path

    def _check_cancel(self, should_cancel) -> None:
        if should_cancel and should_cancel():
            process = self.process
            if process is not None and process.poll() is None:
                process.kill()
            self.process = None
            raise InterruptedError("cancelled")

    def _read_response(self, request, should_cancel=None) -> dict:
        # Only HTTP I/O runs here; models and cache remain on their owner thread.
        completed = threading.Event()
        outcome = []

        def read():
            try:
                with urllib.request.urlopen(request, timeout=180) as response:
                    outcome.append(json.loads(response.read().decode("utf-8", "replace")))
            except Exception as exc:
                outcome.append(exc)
            finally:
                completed.set()

        threading.Thread(target=read, name="psf-vlm-http", daemon=True).start()
        while not completed.wait(0.1):
            self._check_cancel(should_cancel)
        self._check_cancel(should_cancel)
        if isinstance(outcome[0], Exception):
            raise outcome[0]
        return outcome[0]

    def _request(self, image_path: Path, action_ids: list[str], should_cancel=None) -> dict:
        self._check_cancel(should_cancel)
        self._start_server(should_cancel)
        data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        from .action import get_action_catalog
        from .facets import get_facets
        catalog, facets = get_action_catalog(), get_facets()
        descriptions = "\n".join(
            f"{action}: {(catalog.prompts.get(action) or [catalog.label(action)])[0][:80]}"
            for action in action_ids)[:4500]
        details = sorted({str(item["id"]) for action in action_ids for item in facets.details_for(action)})
        prompt = USER_PROMPT_TEMPLATE.format(
            action_ids=", ".join(action_ids) if action_ids else "unknown",
            action_descriptions=descriptions,
            detail_ids=", ".join(details) or DETAIL_IDS,
            color_ids=", ".join(COLOR_IDS),
        )
        body = {
            "model": "x",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{data}"
                            },
                        },
                    ],
                },
                # Префилл ассистента: Qwen3.5 сразу продолжает JSON и не уходит
                # в длинное reasoning даже при изменении шаблона модели.
                {"role": "assistant", "content": "{"},
            ],
            "temperature": 0.0,
            "max_tokens": 320,
            "stream": False,
            "reasoning_budget": 0,
            "reasoning_effort": "none",
        }
        url = f"http://127.0.0.1:{self.port}/v1/chat/completions"
        last_content = ""
        last_reasoning = ""
        for _attempt in range(2):
            request = urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            payload = self._read_response(request, should_cancel)
            choices = payload.get("choices") or []
            if not choices:
                raise RuntimeError("VLM вернул пустой ответ")
            message = choices[0].get("message") or {}
            content = str(message.get("content") or "")
            reasoning = str(message.get("reasoning_content") or "")
            last_content, last_reasoning = content, reasoning
            blob = content
            if blob.strip() and "{" not in blob:
                blob = "{" + blob
            if "{" not in blob:
                blob = "{" + blob + "\n" + reasoning
            match = re.search(r"\{.*\}", blob, flags=re.DOTALL)
            if not match:
                # Первый запрос к свежему llama-server иногда уходит в
                # reasoning; повтор использует уже прогретый слот.
                continue
            raw = json.loads(match.group(0))
            return self._normalize(raw, action_ids)
        raise RuntimeError(
            f"VLM вернул не JSON (content={last_content[:120]!r}, "
            f"reasoning={last_reasoning[:120]!r})"
        )

    def _normalize(self, raw: dict, action_ids: list[str]) -> dict:
        raw_nsfw = raw.get("nsfw", raw.get("nsfw_score", 0.5))
        if isinstance(raw_nsfw, bool):
            nsfw_score = 0.95 if raw_nsfw else 0.05
        elif isinstance(raw_nsfw, str):
            text = raw_nsfw.strip().lower()
            if text in ("true", "yes", "да", "nsfw"):
                nsfw_score = 0.95
            elif text in ("false", "no", "нет", "sfw"):
                nsfw_score = 0.05
            else:
                try:
                    nsfw_score = float(text)
                except ValueError:
                    nsfw_score = 0.5
        else:
            try:
                nsfw_score = float(raw_nsfw)
            except (TypeError, ValueError):
                nsfw_score = 0.5
        if nsfw_score > 1.0:
            nsfw_score = nsfw_score / 100.0
        nsfw_score = max(0.0, min(1.0, nsfw_score))
        try:
            confidence = float(raw.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        if confidence > 1.0:
            confidence = confidence / 100.0
        confidence = max(0.0, min(1.0, confidence))
        style = str(raw.get("style") or "").strip().lower()
        from .style import STYLE_IDS

        if style not in STYLE_IDS:
            style = ""
        action = str(raw.get("action") or "").strip().lower()
        if action not in action_ids:
            action = "unknown"
        detail = re.sub(r"[^a-z0-9_]+", "_", str(raw.get("action_detail") or "").strip().lower())
        detail = detail.strip("_")[:32]
        view = str(raw.get("view") or "").strip().lower()
        if view in ("", "unknown", "none"):
            view = ""

        def color_code(value) -> str:
            code = str(value or "").strip().lower()
            if code in COLOR_IDS and code != "unknown":
                return code
            return ""

        return {
            "nsfw_score": round(nsfw_score, 4),
            "explicit_level": str(raw.get("explicit_level") or "")[:32],
            "style": style,
            "action": action,
            "action_detail": detail,
            "view": view,
            "clothing_upper": color_code(
                raw.get("upper_color", raw.get("clothing_upper", ""))
            ),
            "clothing_lower": color_code(
                raw.get("lower_color", raw.get("clothing_lower", ""))
            ),
            "confidence": round(confidence, 4),
            "reason": str(raw.get("reason") or "")[:160],
        }

    def classify_media(
        self,
        path: Path,
        *,
        is_video: bool,
        cache_key: str,
        action_ids: list[str],
        should_cancel=None,
    ) -> dict | None:
        if not self.enabled or not self.available():
            return None
        with self._lock:
            self._load_cache()
            key = self._cache_key(cache_key) + "|" + json.dumps(action_ids, ensure_ascii=False)
            cached = (
                self._cache_store.get(key)
                if self._cache_store is not None
                else None
            )
            if cached is not None:
                return dict(cached)
            if self.failed_reason:
                return None
            try:
                image_path = self._prepare_image(Path(path), is_video, cache_key, should_cancel)
                result = self._request(image_path, action_ids, should_cancel)
            except InterruptedError:
                raise
            except Exception as exc:  # noqa: BLE001
                self.failed_reason = str(exc)
                log.exception("VLM-проверка недоступна: %s", exc)
                return None
            self._cache[key] = dict(result)
            if self._cache_store is not None:
                self._cache_store.put(key, dict(result))
            self._cache_dirty = True
            self.save_cache()
            return dict(result)

    def close(self) -> None:
        with self._lock:
            self.save_cache()
            process = self.process
            self.process = None
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=8)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass


_CLIENT: VlmClient | None = None
_CLIENT_KEY: tuple | None = None


def get_vlm_client(settings) -> VlmClient:
    global _CLIENT, _CLIENT_KEY
    config = (
        bool(getattr(settings, "vlm_enabled", True)),
        str(getattr(settings, "vlm_model_path", DEFAULT_VLM_MODEL)),
        str(getattr(settings, "vlm_mmproj_path", DEFAULT_VLM_MMPROJ)),
        str(getattr(settings, "vlm_server_path", "")),
        int(getattr(settings, "vlm_gpu_layers", 99) or 0),
    )
    with _VLM_LOCK:
        if _CLIENT is None or _CLIENT_KEY != config:
            if _CLIENT is not None:
                _CLIENT.close()
            _CLIENT = VlmClient(
                enabled=config[0],
                model_path=config[1],
                mmproj_path=config[2],
                server_path=config[3],
                gpu_layers=config[4],
            )
            _CLIENT_KEY = config
        return _CLIENT


_VLM_LOCK = threading.RLock()


def close_vlm() -> None:
    global _CLIENT, _CLIENT_KEY
    with _VLM_LOCK:
        if _CLIENT is not None:
            _CLIENT.close()
        _CLIENT = None
        _CLIENT_KEY = None


atexit.register(close_vlm)
