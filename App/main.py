from __future__ import annotations

import faulthandler
import logging
import logging.handlers
import os
import sys
import threading
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

# Портируемость: все кэши моделей и токенизаторов живут внутри папки приложения.
os.environ.setdefault("HF_HOME", str(BASE_DIR / "Models" / "hf"))
os.environ.setdefault(
    "HF_HUB_CACHE", str(BASE_DIR / "Models" / "hf" / "hub")
)
os.environ.setdefault("TORCH_HOME", str(BASE_DIR / "Models" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from core.config import (
    BASE_DIR,
    CONFIG_DIR,
    LOG_PATH,
    cleanup_temp_dir,
    local_model_dir,
    prepare_temp_dir,
)  # noqa: E402

CONFIG_DIR.mkdir(parents=True, exist_ok=True)
CRASH_LOG = CONFIG_DIR / "crash.log"

# При нативном падении (Windows access violation) Python не успевает ничего
# записать в обычный лог — faulthandler пишет стек всех потоков в crash.log.
_crash_file = open(CRASH_LOG, "a", encoding="utf-8")
faulthandler.enable(file=_crash_file, all_threads=True)

_handlers: list[logging.Handler] = [
    logging.handlers.RotatingFileHandler(
        LOG_PATH, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
]
if sys.stderr is not None:
    _handlers.append(logging.StreamHandler(sys.stderr))

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=_handlers,
)
for _noisy in ("transformers", "huggingface_hub", "urllib3", "PIL", "httpx"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

log = logging.getLogger("psf")


def _exception_hook(exc_type, exc, tb) -> None:
    log.critical("Необработанное исключение", exc_info=(exc_type, exc, tb))


def _thread_hook(args) -> None:
    log.critical(
        "Необработанное исключение в потоке %s",
        args.thread.name if args.thread else "?",
        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
    )


sys.excepthook = _exception_hook
threading.excepthook = _thread_hook

CLIP_ID = "openai/clip-vit-base-patch32"
BLIP_ID = "Salesforce/blip-image-captioning-base"
SIGLIP_ID = "google/siglip-base-patch16-384"
NSFW_ID = "Falconsai/nsfw_image_detection"
XCLIP_ID = "microsoft/xclip-base-patch32"


def _models_present() -> bool:
    return bool(
        local_model_dir("clip-vit-base-patch32")
        and local_model_dir("siglip-base-patch16-384")
        and local_model_dir("nsfw-image-detection")
        and local_model_dir("dinov2-base")
        and local_model_dir("yolos-tiny")
        and local_model_dir("blip-image-captioning-base")
        and local_model_dir("xclip-base-patch32")
        and local_model_dir("segformer-b2-clothes")
    )


def _enable_model_download_network() -> None:
    """Снимает офлайн-режим HF на время явного скачивания моделей.

    core.config включает HF_HUB_OFFLINE=1, когда базовые модели уже лежат
    рядом с приложением. Без этого snapshot_download не идёт в сеть и просто
    возвращает старые локальные папки (а X-CLIP скачать не может).
    """
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(name, None)
    hub = sys.modules.get("huggingface_hub")
    if hub is not None:
        try:
            hub.constants.HF_HUB_OFFLINE = False
        except Exception:
            pass


def _model_download_jobs() -> list[tuple[str, str, str, list[str]]]:
    return [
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
            "DINOv2",
            "facebook/dinov2-base",
            "dinov2-base",
            ["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"],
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
            "детектор людей",
            "hustvl/yolos-tiny",
            "yolos-tiny",
            ["*.json", "*.txt", "*.safetensors", "*.bin", "*.model"],
        ),
        (
            "SigLIP для стиля, сцен и NSFW-действий",
            SIGLIP_ID,
            "siglip-base-patch16-384",
            [
                "*.json", "*.txt", "*.model", "model.safetensors",
                "tokenizer*", "vocab*", "merges*",
            ],
        ),
        (
            "NSFW-классификатор",
            NSFW_ID,
            "nsfw-image-detection",
            ["*.json", "model.safetensors"],
        ),
        (
            "X-CLIP для действий видео",
            XCLIP_ID,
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


def download_models(status=None) -> None:
    _enable_model_download_network()
    from huggingface_hub import snapshot_download

    errors: list[tuple[str, str]] = []
    for label, repo_id, local_name, patterns in _model_download_jobs():
        if local_model_dir(local_name):
            message = f"{label}: уже установлено, пропускаю"
            log.info(message)
            if status:
                status(message)
            continue
        if status:
            status(f"Скачивание {label}…")
        log.info("Скачивание модели %s (%s)", label, repo_id)
        try:
            snapshot_download(
                repo_id,
                local_dir=BASE_DIR / "Models" / local_name,
                allow_patterns=patterns,
                revision="584abc1e1d260e23c0fc627c5217a09b2b461046" if local_name=="segformer-b2-clothes" else None,
            )
            if local_model_dir(local_name) is None:
                raise RuntimeError("скачались не все файлы модели")
        except Exception as exc:  # noqa: BLE001 - сообщаем обо всех ошибках сразу
            log.warning("Не удалось скачать %s: %s", label, exc)
            errors.append((label, str(exc)))
            if status:
                status(f"Не удалось скачать {label}")
    if errors:
        details = "\n".join(f"— {label}: {message}" for label, message in errors)
        raise RuntimeError(
            "Не удалось скачать модели (нужен доступ к huggingface.co):\n"
            + details
            + "\nЕсли Hugging Face недоступен напрямую, задайте зеркало: "
            "set HF_ENDPOINT=https://hf-mirror.com"
        )


def _ensure_models_gui(window) -> bool:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMessageBox, QProgressDialog

    if _models_present():
        return True
    answer = QMessageBox.question(
        window,
        "Нужны модели",
        "Не найдены файлы моделей в папке Models.\n\n"
        "Скачать их сейчас? Потребуется интернет и около 3.8 ГБ.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes,
    )
    if answer != QMessageBox.StandardButton.Yes:
        return False
    dialog = QProgressDialog("Скачивание моделей…", None, 0, 0, window)
    dialog.setWindowTitle("Загрузка")
    dialog.setCancelButton(None)
    dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
    dialog.show()
    QApplication.processEvents()
    try:
        download_models(lambda text: dialog.setLabelText(text) or QApplication.processEvents())
        dialog.close()
        return True
    except Exception as exc:  # noqa: BLE001
        dialog.close()
        QMessageBox.critical(window, "Ошибка", f"Не удалось скачать модели:\n{exc}")
        return False


def _run_selftest(folder: Path) -> int:
    from core.config import Settings
    from core.pipeline import ModelHub, Reporter, analyze

    settings = Settings()
    hub = ModelHub()
    report = Reporter(
        status_cb=lambda text: print(f"[status] {text}"),
        progress_cb=lambda value: None,
        should_cancel=lambda: False,
    )
    analysis = analyze(folder, settings, hub, report)
    print(
        f"Фото: {analysis.total}, сетов: {len(analysis.sets)}, "
        f"вне сетов: {analysis.leftover_count}, "
        f"дубликатов: {analysis.duplicate_count}"
    )
    for photo_set in analysis.sets:
        print(f"  {photo_set.name:<16} {photo_set.size:>3} фото  "
              f"({analysis.photos[photo_set.medoid].path.name})")
    return 0


def _download_cli() -> int:
    print("Скачивание моделей в", BASE_DIR / "Models", flush=True)
    try:
        download_models(lambda text: print(text, flush=True))
    except Exception as exc:  # noqa: BLE001
        print("Ошибка:", exc, flush=True)
        if local_model_dir("xclip-base-patch32") is None:
            print(
                "X-CLIP не установлен — действия видео продолжат "
                "сортироваться через CLIP.",
                flush=True,
            )
        return 1
    print("Готово", flush=True)
    return 0


def main() -> int:
    prepare_temp_dir()
    if "--download-models" in sys.argv:
        code = _download_cli()
        cleanup_temp_dir()
        logging.shutdown()
        _hard_exit(code)
    if "--selftest" in sys.argv:
        index = sys.argv.index("--selftest")
        if index + 1 >= len(sys.argv):
            print("Укажите папку: --selftest <путь>")
            return 2
        code = _run_selftest(Path(sys.argv[index + 1]))
        try:
            from core.vlm import close_vlm

            close_vlm()
        except Exception:
            pass
        cleanup_temp_dir()
        logging.shutdown()
        _hard_exit(code)

    from PySide6.QtGui import QColor, QFont, QPalette
    from PySide6.QtWidgets import QApplication

    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("PictureSetFinder")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setPalette(_dark_palette())
    app.setStyleSheet(STYLESHEET)

    log.info("Запуск PictureSetFinder, Python %s", sys.version.split()[0])
    window = MainWindow()
    if not _models_present():
        if not _ensure_models_gui(window):
            cleanup_temp_dir()
            return 1
    window.show()
    exit_code = app.exec()
    log.info("Завершение работы")
    try:
        from core.vlm import close_vlm

        close_vlm()
    except Exception:
        pass
    cleanup_temp_dir()
    logging.shutdown()
    _hard_exit(exit_code)


def _hard_exit(code: int) -> None:
    """Аварийно завершает процесс, минуя выгрузку CUDA/torch на Windows."""
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
        return
    except Exception:
        pass
    os._exit(code)


def _dark_palette() -> "QPalette":
    from PySide6.QtGui import QColor, QPalette

    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: "#15171c",
        QPalette.ColorRole.WindowText: "#e8ebf2",
        QPalette.ColorRole.Base: "#1b1e25",
        QPalette.ColorRole.AlternateBase: "#191c22",
        QPalette.ColorRole.ToolTipBase: "#232833",
        QPalette.ColorRole.ToolTipText: "#e8ebf2",
        QPalette.ColorRole.Text: "#e8ebf2",
        QPalette.ColorRole.Button: "#232833",
        QPalette.ColorRole.ButtonText: "#e8ebf2",
        QPalette.ColorRole.BrightText: "#ff6b6b",
        QPalette.ColorRole.Link: "#6aa1ff",
        QPalette.ColorRole.Highlight: "#2f6fed",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.PlaceholderText: "#7f8798",
    }
    for role, color in roles.items():
        palette.setColor(role, QColor(color))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(
            QPalette.ColorGroup.Disabled, role, QColor("#6b7280")
        )
    return palette


STYLESHEET = """
QWidget { color: #e8ebf2; }
QMainWindow { background: #15171c; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background: #1b1e25;
    color: #e8ebf2;
    border: 1px solid #333a47;
    border-radius: 6px;
    padding: 4px 6px;
    selection-background-color: #2f6fed;
    selection-color: #ffffff;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 1px solid #4f8cff;
}
QSpinBox, QDoubleSpinBox { padding-right: 24px; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 18px;
    margin: 2px 2px 0 0;
    border: 1px solid #3a4150;
    border-bottom: none;
    border-top-right-radius: 5px;
    background: #262c37;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 18px;
    margin: 0 2px 2px 0;
    border: 1px solid #3a4150;
    border-top: none;
    border-bottom-right-radius: 5px;
    background: #262c37;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {
    background: #39414f;
}
QSpinBox::up-button:pressed, QDoubleSpinBox::up-button:pressed,
QSpinBox::down-button:pressed, QDoubleSpinBox::down-button:pressed {
    background: #3b7bf5;
}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {
    image: url("@ASSETS@/arrow_up.png");
    width: 9px;
    height: 6px;
}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {
    image: url("@ASSETS@/arrow_down.png");
    width: 9px;
    height: 6px;
}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled {
    image: url("@ASSETS@/arrow_up_disabled.png");
}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled {
    image: url("@ASSETS@/arrow_down_disabled.png");
}
QSpinBox:disabled, QDoubleSpinBox:disabled {
    color: #6b7280;
    border-color: #2b303a;
}
QComboBox QAbstractItemView {
    background: #1b1e25;
    color: #e8ebf2;
    border: 1px solid #333a47;
    selection-background-color: #24344f;
}
QPushButton {
    background: #232833;
    color: #e8ebf2;
    border: 1px solid #333a47;
    border-radius: 7px;
    padding: 5px 12px;
}
QPushButton:hover { background: #2c333f; }
QPushButton:disabled { color: #6b7280; background: #1b1e25; }
QPushButton#toolbar { padding: 2px 10px; font-size: 9pt; }
QPushButton#primary {
    background: #3b7bf5;
    color: #ffffff;
    border: none;
    font-weight: 600;
}
QPushButton#primary:hover { background: #5a92ff; }
QPushButton#primary:disabled { background: #2a3a5c; color: #8ea4c8; }
QWidget#settingsCard {
    background: #1b1e25;
    border: 1px solid #2b303a;
    border-radius: 10px;
}
QWidget#settingsCard QLabel { color: #c3c9d6; }
QLabel#cardTitle {
    color: #e8ebf2;
    font-size: 11pt;
    font-weight: 600;
}
QLabel#pageTitle {
    color: #e8ebf2;
    font-size: 14pt;
    font-weight: 600;
}
QGroupBox {
    background: #1b1e25;
    border: 1px solid #2b303a;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 2px;
}
QTabWidget::pane {
    border: 1px solid #2b303a;
    border-radius: 10px;
    background: #1b1e25;
    top: -1px;
}
QTabBar::tab {
    background: #232833;
    color: #9aa3b4;
    border: 1px solid #2b303a;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
    padding: 6px 14px;
    margin-right: 3px;
}
QTabBar::tab:selected {
    background: #1b1e25;
    color: #e8ebf2;
    border-bottom-color: #1b1e25;
}
QTabBar::tab:hover { color: #e8ebf2; }
QTableWidget {
    background: #1b1e25;
    border: 1px solid #2b303a;
    border-radius: 10px;
    alternate-background-color: #191c22;
    selection-background-color: #24344f;
    selection-color: #ffffff;
}
QTableWidget::item { padding: 2px; }
QHeaderView::section {
    background: #1b1e25;
    border: none;
    border-bottom: 1px solid #2b303a;
    padding: 6px;
    color: #9aa3b4;
    font-weight: 600;
}
QProgressBar {
    background: #2a2f38;
    border: none;
    border-radius: 3px;
}
QProgressBar::chunk { background: #4f8cff; border-radius: 3px; }
QLabel#hint { color: #8b94a7; font-size: 8pt; }
QLabel#summary { color: #c3c9d6; }
QLabel#status { color: #9aa3b4; }
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border: 1px solid #3a4150;
    border-radius: 4px;
    background: #1b1e25;
}
QCheckBox::indicator:checked {
    background: #3b7bf5;
    border-color: #3b7bf5;
}
QGroupBox::title {
    color: #9aa3b4;
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QListWidget {
    background: #161920;
    border: 1px solid #2b303a;
    border-radius: 8px;
}
QListWidget::item { border-radius: 6px; }
QListWidget::item:selected { background: #24344f; }
QSplitter::handle { background: #232833; }
QSplitter::handle:hover { background: #3b7bf5; }
QSplitter::handle:vertical { height: 6px; }
QScrollArea#preview {
    background: #1b1e25;
    border: 1px solid #2b303a;
    border-radius: 10px;
}
QScrollArea#preview > QWidget > QWidget { background: transparent; }
QScrollBar:horizontal { height: 10px; background: transparent; }
QScrollBar::handle:horizontal { background: #3a4150; border-radius: 5px; min-width: 30px; }
QScrollBar::handle:horizontal:hover { background: #4a5260; }
QToolTip {
    background: #232833;
    color: #e8ebf2;
    border: 1px solid #3a4150;
    padding: 4px;
}
""".replace("@ASSETS@", (APP_DIR / "assets").as_posix())


if __name__ == "__main__":
    raise SystemExit(main())
