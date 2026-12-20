from __future__ import annotations

import ctypes
import logging
import os
from ctypes import wintypes
from pathlib import Path

log = logging.getLogger(__name__)

FO_DELETE = 3
FOF_SILENT = 0x0004
FOF_NOCONFIRMATION = 0x0010
FOF_ALLOWUNDO = 0x0040
FOF_NOERRORUI = 0x0400


class _ShFileOpStructW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_ushort),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def recycle_files(paths: list[Path]) -> tuple[list[Path], list[str]]:
    """Переместить файлы в корзину Windows (с возможностью восстановления).

    Возвращает (успешно перемещённые пути, список ошибок).
    """
    unique: list[Path] = []
    seen: set[str] = set()
    errors: list[str] = []
    for raw in paths:
        path = Path(raw)
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        if not path.exists():
            errors.append(f"{path.name}: файл не найден")
            continue
        if not path.is_file():
            errors.append(f"{path.name}: это не файл")
            continue
        unique.append(path)
    if not unique:
        return [], errors
    if os.name != "nt":
        return [], ["Корзина Windows доступна только в Windows"]

    from_source = "\0".join(str(path.resolve()) for path in unique) + "\0\0"
    operation = _ShFileOpStructW()
    operation.hwnd = None
    operation.wFunc = FO_DELETE
    operation.pFrom = from_source
    operation.pTo = None
    operation.fFlags = (
        FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    )
    operation.fAnyOperationsAborted = False
    operation.hNameMappings = None
    operation.lpszProgressTitle = None
    try:
        shell32 = ctypes.windll.shell32
        shell32.SHFileOperationW.argtypes = [
            ctypes.POINTER(_ShFileOpStructW)
        ]
        shell32.SHFileOperationW.restype = ctypes.c_int
        result = int(shell32.SHFileOperationW(ctypes.byref(operation)))
    except Exception as exc:  # noqa: BLE001
        log.exception("Ошибка вызова корзины Windows")
        return [], [f"Не удалось обратиться к корзине: {exc}"]

    recycled: list[Path] = []
    for path in unique:
        if path.exists():
            # Операция могла быть прервана или файл занят.
            if result != 0 or operation.fAnyOperationsAborted:
                errors.append(f"{path.name}: не удалось удалить в корзину")
            continue
        recycled.append(path)
    if result != 0 and not recycled:
        errors.append(f"SHFileOperationW вернул код {result}")
    return recycled, errors
