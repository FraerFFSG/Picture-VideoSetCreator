"""Собирает установщик Windows: python Tools/build_release.py 1.0.0

Нужны только Python и .NET Framework 4 (есть в Windows). Результат: release/dist.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
TOOLS = BASE / "Tools"
OUT = BASE / "release"
NAME = "Picture-VideoSetCreator"
PYTHON_URL = "https://www.nuget.org/api/v2/package/python/3.15.2"
PYTHON_SHA256 = "294f5ed7ab97148fcbb57b8c06ba428f6d282c2bbaa266dbe3137284497998f0"
CSC = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
EXTRA_FILES = (
    "LICENSE", "README.md", "docs/MANUAL.md",
    "Tools/download_models.py", "Tools/requirements-lock.txt",
)
CONSOLE_BAT = (
    "@echo off\r\nchcp 65001 >nul\r\nset PYTHONNOUSERSITE=1\r\nset PYTHONUTF8=1\r\ncd /d \"%~dp0\"\r\n"
    "\"%~dp0Runtime\\python\\python.exe\" -s \"%~dp0App\\main.py\" %*\r\npause\r\n"
)


def python_package() -> bytes:
    cached = OUT / "python-3.15.2.nupkg"
    if not cached.exists():
        request = urllib.request.Request(PYTHON_URL, headers={"User-Agent": NAME})
        with urllib.request.urlopen(request, timeout=300) as response:
            cached.write_bytes(response.read())
    data = cached.read_bytes()
    if hashlib.sha256(data).hexdigest() != PYTHON_SHA256:
        cached.unlink()
        raise SystemExit("Контрольная сумма Python не совпала")
    return data


def compile_cs(target: Path, source: Path, *extra: str) -> None:
    subprocess.run([
        str(CSC), "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
        "/codepage:65001", f"/win32icon:{BASE / 'App/assets/app.ico'}",
        f"/out:{target}", "/r:System.Windows.Forms.dll", "/r:System.Drawing.dll",
        *extra, str(source),
    ], check=True)


def build(version: str) -> Path:
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise SystemExit("Версия нужна в виде 1.0.0")
    OUT.mkdir(exist_ok=True)
    dist, work = OUT / "dist", OUT / "work"
    for folder in (dist, work):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()

    # Только файлы из git: личные настройки и кэш в сборку попасть не могут.
    tracked = subprocess.run(
        ["git", "ls-files", "-z", "App"], cwd=BASE, capture_output=True, check=True
    ).stdout.decode("utf-8").split("\0")
    launcher = work / f"{NAME}.exe"
    compile_cs(launcher, TOOLS / "launcher.cs", "/define:PORTABLE")

    payload = work / "payload.zip"
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as target:
        with zipfile.ZipFile(io.BytesIO(python_package())) as source:
            for name in source.namelist():
                relative = name.removeprefix("tools/")
                if name == relative or name.endswith(("/", ".pdb", ".pyc")):
                    continue
                if relative.startswith(("include/", "libs/", "Lib/test/", "Lib/idlelib/")):
                    continue
                target.writestr(f"Runtime/python/{relative}", source.read(name))
        for name in (*filter(None, tracked), *EXTRA_FILES):
            target.write(BASE / name, name)
        target.write(launcher, launcher.name)
        target.writestr("Console.bat", CONSOLE_BAT)

    info = work / "version.cs"
    info.write_text(
        "using System.Reflection;\n"
        f'[assembly: AssemblyTitle("{NAME} Setup")]\n[assembly: AssemblyProduct("{NAME}")]\n'
        f'[assembly: AssemblyVersion("{version}.0")]\n[assembly: AssemblyFileVersion("{version}.0")]\n',
        encoding="utf-8",
    )
    result = dist / f"{NAME}-{version}-Setup.exe"
    compile_cs(
        result, TOOLS / "installer.cs", str(info),
        f"/win32manifest:{TOOLS / 'setup.manifest'}", f"/resource:{payload},payload.zip",
        "/r:System.Core.dll", "/r:Microsoft.CSharp.dll",
        "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
    )
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    (dist / f"{result.name}.sha256").write_text(f"{digest}  {result.name}\n", encoding="ascii")
    print(f"{result} {result.stat().st_size / 2**20:.1f} MB\nsha256 {digest}")
    return result


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    build(sys.argv[1] if len(sys.argv) > 1 else "0.0.0")
