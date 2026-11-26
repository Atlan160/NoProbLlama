"""Strata (github.com/Niko1221/Strata) aus NoProbLlama starten und beenden.

Gestartet wird das Startskript, das Strata selbst anlegt (run-<modell>.bat). Seine Einstellungen stehen in Stratas
eigener Konfiguration, NoProbLlama ändert daran nichts. Die Ausgabe landet im Log von NoProbLlama."""
import json
import os
import re
import subprocess
from pathlib import Path

DEFAULT_PORT = 8090


def _quoted_after(text, flag):
    """Der Wert nach `flag` in einer Befehlszeile, mit oder ohne Anführungszeichen."""
    match = re.search(re.escape(flag) + r'"?\s+(?:"([^"]*)"|(\S+))', text)
    return (match.group(1) or match.group(2)) if match else None


def script_port(script):
    """Der Port, auf dem Strata mit diesem Skript lauscht: --port im Skript, sonst "port" in seiner --config, sonst 8090."""
    try:
        text = Path(script).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return DEFAULT_PORT
    port = _quoted_after(text, "--port")
    if port and port.isdigit():
        return int(port)
    config = _quoted_after(text, "--config")
    if config:
        try:
            value = json.loads(Path(config).read_text(encoding="utf-8")).get("port")
            if isinstance(value, int):
                return value
        except (OSError, ValueError, AttributeError):
            pass
    return DEFAULT_PORT


def start(script):
    """Startet das Skript ohne eigenes Fenster. Die Ausgabe kommt über stdout, Python schreibt sie sofort statt gepuffert."""
    script = Path(script)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    return subprocess.Popen(
        ["cmd.exe", "/d", "/c", str(script)], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, cwd=str(script.parent), env=env,
        creationflags=subprocess.CREATE_NO_WINDOW)


def stop(proc):
    """Beendet das Skript samt allem, was es gestartet hat (Server und Engine). Betroffen ist nur der eigene Prozessbaum."""
    if proc.poll() is not None:
        return
    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)
