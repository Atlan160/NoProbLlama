"""Holt die neueste offizielle llama.cpp-Version für Windows von GitHub und legt sie neben die bisherige.

Welche Variante, hängt von der Grafikkarte ab: CUDA für NVIDIA, Vulkan für AMD und Intel, sonst die CPU-Version. Ist schon
eine Variante installiert (auch ROCm oder SYCL, selbst gewählt), bleibt es bei ihr.
Die bisherige Version bleibt erhalten, damit man zurückwechseln kann. Heruntergeladen wird nur von den Releases von ggml-org,
jede Datei wird mit der Prüfsumme von GitHub verglichen.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

RELEASES_URL = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=20"
USER_AGENT = "NoProbLlama-Updater"
MARKER = "noprobllama_build.json"  # Merkt sich Variante und, bei CUDA, für welche Version die Laufzeit-DLLs im Ordner sind.
MAIN_ASSET = re.compile(r"llama-b(\d+)-bin-win-(?:cuda-(\d+)\.(\d+)|(vulkan|cpu|sycl)|rocm-([\d.]+))-x64\.zip")
CUDART_ASSET = "cudart-llama-bin-win-cuda-{cuda}-x64.zip"
CUDA_DLLS = ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")
CHUNK = 1 << 20
VARIANTS = ("cuda", "rocm", "vulkan", "sycl", "cpu")
# Woran sich eine installierte Variante erkennen lässt: die Backend-DLL im Ordner.
VARIANT_DLLS = {"cuda": "ggml-cuda.dll", "rocm": "ggml-hip.dll", "vulkan": "ggml-vulkan.dll", "sycl": "ggml-sycl.dll"}
LABELS = {"cuda": "CUDA", "rocm": "ROCm", "vulkan": "Vulkan", "sycl": "SYCL", "cpu": "CPU"}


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


def installed_variant(folder):
    """Variante der llama.cpp-Version im Ordner: cuda, rocm, vulkan, sycl oder cpu. None, wenn dort keine liegt."""
    folder = Path(folder) if folder else None
    if not folder or not (folder / "llama-server.exe").is_file():
        return None
    try:
        marker = json.loads((folder / MARKER).read_text(encoding="utf-8")).get("variant")
        if marker in VARIANTS:
            return marker
    except (OSError, ValueError, AttributeError):
        pass
    for variant, dll in VARIANT_DLLS.items():
        if (folder / dll).is_file():
            return variant
    return "cpu"


def gpu_vendors():
    """Hersteller der Grafikkarten laut Windows: eine Menge aus "nvidia", "amd", "intel". Leer, wenn die Abfrage scheitert."""
    try:
        run = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              "Get-CimInstance Win32_VideoController | ForEach-Object { $_.AdapterCompatibility + ' | ' + $_.Name }"],
                             capture_output=True, text=True, errors="replace", timeout=30, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    return vendors_in(run.stdout)


def vendors_in(text):
    found = set()
    for line in text.lower().splitlines():
        if "nvidia" in line:
            found.add("nvidia")
        elif "advanced micro devices" in line or "amd" in line.split() or "radeon" in line:
            found.add("amd")
        elif "intel" in line:
            found.add("intel")
    return found


def choose_variant(current_dir, vendors=None):
    """Die installierte Variante bleibt. Sonst entscheidet die Grafikkarte, eine NVIDIA-Karte zuerst (oft neben Intel-Grafik im Prozessor)."""
    installed = installed_variant(current_dir)
    if installed:
        return installed
    vendors = gpu_vendors() if vendors is None else vendors
    if "nvidia" in vendors:
        return "cuda"
    if "amd" in vendors or "intel" in vendors:
        return "vulkan"  # Läuft auf allen AMD- und Intel-Karten. ROCm nur auf neueren Radeon, deshalb nur, wenn schon installiert.
    return "cpu"


def latest_release(prefer_major=None, releases=None, variant="cuda"):
    """Neuestes Release mit einem Windows-Paket dieser Variante. Bei CUDA bevorzugt die Hauptversion, die schon installiert ist."""
    releases = _get_json(RELEASES_URL) if releases is None else releases
    for release in releases:
        if release.get("draft"):
            continue
        assets = {asset["name"]: asset for asset in release.get("assets", [])}
        found = []  # (Sortierschlüssel, Paket, Build, CUDA-Version)
        for name, asset in assets.items():
            match = MAIN_ASSET.fullmatch(name)
            if not match:
                continue
            if variant == "cuda" and match.group(2):
                major, minor = int(match.group(2)), int(match.group(3))
                found.append(((major == prefer_major, major, minor), asset, match.group(1), f"{major}.{minor}"))
            elif variant == "rocm" and match.group(5):
                found.append(((tuple(int(part) for part in match.group(5).split(".")),), asset, match.group(1), None))
            elif match.group(4) == variant:
                found.append(((0,), asset, match.group(1), None))
        if not found:
            continue
        _, asset, build, cuda = max(found, key=lambda item: item[0])
        return {"build": build, "tag": release.get("tag_name", f"b{build}"), "date": (release.get("published_at") or "")[:10],
                "variant": variant, "cuda": cuda, "url": release.get("html_url", ""), "main": asset,
                "cudart": assets.get(CUDART_ASSET.format(cuda=cuda)) if cuda else None}
    return None


def label(release):
    """Kurzname der Variante für Meldungen, etwa „CUDA 13.5“ oder „Vulkan“."""
    text = LABELS.get(release.get("variant", "cuda"), release.get("variant", ""))
    return f"{text} {release['cuda']}" if release.get("cuda") else text


def folder_name(release):
    """CUDA-Versionen heißen wie bisher llama.cpp-bNNNN, die anderen bekommen die Variante dazu."""
    variant = release.get("variant", "cuda")
    return f"llama.cpp-b{release['build']}" + ("" if variant == "cuda" else f"-{variant}")


def install_root(current_dir):
    """Neue Versionen landen neben der bisherigen, wenn diese schon so heißt, sonst unter %LOCALAPPDATA%\\Programs."""
    current = Path(current_dir) if current_dir else None
    if current and re.fullmatch(r"llama\.cpp-b\d+(-[a-z]+)?", current.name):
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
    if release.get("cudart") and not reusable_runtime(current_dir, release.get("cuda")):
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
    final = root / folder_name(release)
    if (final / "llama-server.exe").is_file():
        return final
    work = root / f"{folder_name(release)}.download"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        folder = work / "files"
        folder.mkdir()
        total = download_size(release, current_dir)
        done = _download(release["main"], work / "main.zip", progress, 0, total, cancel)
        _extract(work / "main.zip", folder)
        if release.get("cuda") and not cuda_major(folder):
            if reusable_runtime(current_dir, release["cuda"]):
                for pattern in CUDA_DLLS:
                    for path in Path(current_dir).glob(pattern):
                        shutil.copy2(path, folder / path.name)
            elif release.get("cudart"):
                _download(release["cudart"], work / "cudart.zip", progress, done, total, cancel)
                _extract(work / "cudart.zip", folder)
        if not (folder / "llama-server.exe").is_file():
            raise ValueError("llama-server.exe fehlt im Paket")
        (folder / MARKER).write_text(json.dumps({"build": release["build"], "variant": release.get("variant", "cuda"),
                                                 "cuda": release.get("cuda")}), encoding="utf-8")
        shutil.rmtree(final, ignore_errors=True)
        folder.rename(final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return final
