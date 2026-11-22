"""Holt die neueste offizielle llama.cpp-Version für Windows mit CUDA von GitHub und legt sie neben die bisherige.

Die bisherige Version bleibt erhalten, damit man zurückwechseln kann. Heruntergeladen wird nur von den Releases von ggml-org,
jede Datei wird mit der Prüfsumme von GitHub verglichen.
"""

import hashlib
import json
import os
import re
import shutil
import urllib.request
import zipfile
from pathlib import Path

RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
USER_AGENT = "NoProbLlama-Updater"
MARKER = "noprobllama_build.json"  # Merkt sich, für welche CUDA-Version die Laufzeit-DLLs im Ordner sind.
MAIN_ASSET = re.compile(r"llama-b(\d+)-bin-win-cuda-(\d+)\.(\d+)-x64\.zip")
CUDART_ASSET = "cudart-llama-bin-win-cuda-{cuda}-x64.zip"
CUDA_DLLS = ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")
CHUNK = 1 << 20


class Cancelled(Exception):
    pass


def _get_json(url, timeout=20):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def cuda_major(folder):
    """CUDA-Hauptversion der Laufzeit im Ordner, etwa 13 bei cublas64_13.dll. None ohne CUDA."""
    for path in Path(folder).glob("cublas64_*.dll"):
        match = re.fullmatch(r"cublas64_(\d+)\.dll", path.name)
        if match:
            return int(match.group(1))
    return None


def latest_release(prefer_major=None, releases=None):
    """Neuestes Release mit einem Windows-CUDA-Paket. Bevorzugt die CUDA-Hauptversion, die schon installiert ist."""
    releases = _get_json(RELEASES_URL) if releases is None else releases
    for release in releases:
        if release.get("draft"):
            continue
        assets = {asset["name"]: asset for asset in release.get("assets", [])}
        variants = []
        for name, asset in assets.items():
            match = MAIN_ASSET.fullmatch(name)
            if match:
                variants.append((int(match.group(2)), int(match.group(3)), asset, match.group(1)))
        if not variants:
            continue
        matching = [variant for variant in variants if variant[0] == prefer_major] or variants
        major, minor, asset, build = max(matching, key=lambda variant: (variant[0], variant[1]))
        cuda = f"{major}.{minor}"
        return {"build": build, "tag": release.get("tag_name", f"b{build}"), "date": (release.get("published_at") or "")[:10],
                "cuda": cuda, "url": release.get("html_url", ""), "main": asset, "cudart": assets.get(CUDART_ASSET.format(cuda=cuda))}
    return None


def install_root(current_dir):
    """Neue Versionen landen neben der bisherigen, wenn diese schon so heißt, sonst unter %LOCALAPPDATA%\\Programs."""
    current = Path(current_dir) if current_dir else None
    if current and re.fullmatch(r"llama\.cpp-b\d+", current.name):
        return current.parent
    return Path(os.environ.get("LOCALAPPDATA", Path.home())) / "Programs"


def reusable_runtime(current_dir, cuda):
    """Die CUDA-DLLs der bisherigen Version passen, wenn sie für genau diese CUDA-Version heruntergeladen wurden."""
    try:
        marker = json.loads((Path(current_dir) / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    return marker.get("cuda") == cuda and all(list(Path(current_dir).glob(pattern)) for pattern in CUDA_DLLS)


def download_size(release, current_dir):
    size = release["main"].get("size", 0)
    if release.get("cudart") and not reusable_runtime(current_dir, release["cuda"]):
        size += release["cudart"].get("size", 0)
    return size


def _download(asset, target, progress, done, total, cancel):
    """Lädt eine Datei und prüft die SHA-256-Summe, die GitHub zum Release angibt."""
    request = urllib.request.Request(asset["browser_download_url"], headers={"User-Agent": USER_AGENT})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as handle:
        while True:
            if cancel and cancel():
                raise Cancelled()
            chunk = response.read(CHUNK)
            if not chunk:
                break
            handle.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            progress(done, total)
    expected = (asset.get("digest") or "").removeprefix("sha256:").lower()
    if expected and digest.hexdigest() != expected:
        raise ValueError(f"Prüfsumme von {asset['name']} stimmt nicht")
    return done


def _extract(archive, folder):
    """Entpackt ins Ziel. Liegt alles in einem gemeinsamen Unterordner, wird dieser übersprungen."""
    with zipfile.ZipFile(archive) as bundle:
        names = [name for name in bundle.namelist() if not name.endswith("/")]
        tops = {name.split("/", 1)[0] for name in names}
        strip = len(tops) == 1 and all("/" in name for name in names)
        root = folder.resolve()
        for info in bundle.infolist():
            if info.is_dir():
                continue
            name = info.filename.split("/", 1)[1] if strip else info.filename
            target = (folder / name).resolve()
            if root not in target.parents:  # Keine Pfade außerhalb des Ziels.
                raise ValueError(f"Unzulässiger Pfad im Archiv: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, open(target, "wb") as handle:
                shutil.copyfileobj(source, handle)


def install(release, current_dir, progress=lambda done, total: None, cancel=None, root=None):
    """Lädt und entpackt die Version. Liefert den neuen Ordner. Bei Fehler oder Abbruch bleibt nichts Halbes zurück."""
    root = Path(root) if root else install_root(current_dir)
    final = root / f"llama.cpp-b{release['build']}"
    if (final / "llama-server.exe").is_file():
        return final
    work = root / f"llama.cpp-b{release['build']}.download"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        folder = work / "files"
        folder.mkdir()
        total = download_size(release, current_dir)
        done = _download(release["main"], work / "main.zip", progress, 0, total, cancel)
        _extract(work / "main.zip", folder)
        if not cuda_major(folder):
            if reusable_runtime(current_dir, release["cuda"]):
                for pattern in CUDA_DLLS:
                    for path in Path(current_dir).glob(pattern):
                        shutil.copy2(path, folder / path.name)
            elif release.get("cudart"):
                _download(release["cudart"], work / "cudart.zip", progress, done, total, cancel)
                _extract(work / "cudart.zip", folder)
        if not (folder / "llama-server.exe").is_file():
            raise ValueError("llama-server.exe fehlt im Paket")
        (folder / MARKER).write_text(json.dumps({"build": release["build"], "cuda": release["cuda"]}), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        folder.rename(final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return final
