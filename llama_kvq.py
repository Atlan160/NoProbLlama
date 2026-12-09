"""KV-Qualität: Wie stark verändert ein kleinerer KV-Cache-Typ die Antworten des Modells?

Gemessen mit llama-perplexity und der KL-Divergenz: Zuerst rechnet das Modell einen festen Text mit K und V in f16 und speichert für
jedes Token die Wahrscheinlichkeiten aller möglichen nächsten Tokens. Danach rechnet es denselben Text mit jedem anderen Cache-Typ
und vergleicht die Wahrscheinlichkeiten mit der Referenz. 0 heißt identisch, je größer, desto stärker weicht das Modell ab.

bf16 läuft als Vergleichswert mit: Es quantisiert nicht, rundet aber etwas gröber als f16. Was darunter bleibt, ist nicht von
gewöhnlichem Rechenrauschen zu unterscheiden. Gemessen: Qwen4 0,0095 (q8_0 genauso), Nanbeige 4.3 0,016 (q8_0 0,020 bis 0,026).
"""

import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

CONTEXT = 16384  # Lang genug, dass sich Fehler im Cache über viele Tokens aufsummieren können.
CHUNKS = 3  # 3 Abschnitte à 16K: genug für eine stabile Messung, gemessen etwa 1,5 bis 3 Minuten pro Lauf.
BATCH = "2048"
UBATCH = "512"  # Klein, damit der Rechenpuffer neben dem Modell sicher in den VRAM passt. Am Ergebnis ändert er nichts.
TEXT_FILES = ("README.de.md", "README.md", "noprobllama.py", "llama_options.py")  # Deutscher und englischer Text sowie Code.
REFERENCE = ("f16", "f16")
NOISE = ("bf16", "bf16")
VARIANTS = (NOISE, ("q8_0", "f16"), ("f16", "q8_0"), ("q8_0", "q8_0"))
VARIANTS_Q4 = (("f16", "q4_0"), ("q8_0", "q4_0"), ("q4_0", "q4_0"))
FALLBACK_VOCAB = 262144
DISK_RESERVE = 2 * 1024 ** 3
# Felder, die bestimmen, wo das Modell rechnet. Alles andere (Server, Sampling, Spekulation) braucht llama-perplexity nicht.
MODEL_KEYS = ("ngl", "threads", "threads_batch", "cpu_moe", "n_cpu_moe", "n_cpu_ffn", "override_tensor", "op_offload", "kv_offload",
              "load_mode", "tensor_split", "device", "main_gpu", "split_mode", "numa", "extra")
PLACEMENT_KEYS = ("ngl", "cpu_moe", "n_cpu_moe", "override_tensor", "tensor_split", "device")

# Bewertung relativ zum bf16-Rauschen, mit festen Untergrenzen für Modelle, bei denen schon bf16 fast nichts ändert.
CALM_KLD = 0.005  # Darunter ist jede Abweichung unbedenklich.
SMALL_KLD = 0.01
LEVELS = (  # (höchstens so viel mal das Rauschen, Stufe)
    (1.5, "noise"),
    (3.0, "small"),
    (8.0, "visible"),
    (float("inf"), "strong"),
)


def perplexity_exe(server_exe):
    path = Path(server_exe).with_name("llama-perplexity.exe")
    return path if path.is_file() else None


def variants(with_q4):
    return [REFERENCE, *VARIANTS, *(VARIANTS_Q4 if with_q4 else ())]


def write_text(app_folder):
    """Der Testtext aus den Dateien des Programms: rund 90.000 Tokens Deutsch, Englisch und Python."""
    parts = []
    for name in TEXT_FILES:
        try:
            parts.append((Path(app_folder) / name).read_text(encoding="utf-8"))
        except OSError:
            continue
    path = Path(tempfile.gettempdir()) / "noprobllama_kv_qualitaet.txt"
    path.write_text("\n\n".join(parts), encoding="utf-8")
    return path


def base_bytes(vocab):
    """Größe der Referenzdatei: für jedes bewertete Token alle Wahrscheinlichkeiten, je etwa 2 Bytes."""
    return (vocab or FALLBACK_VOCAB) * 2 * CHUNKS * CONTEXT // 2


def disk_problem(folder, vocab):
    """Fehlertext, wenn für die Referenzdatei nicht genug Platz ist, sonst None."""
    need = base_bytes(vocab) + DISK_RESERVE
    free = shutil.disk_usage(folder).free
    if free < need:
        return need, free
    return None


def run_args(base_args, text, cache_k, cache_v, base_file, compare, fit_off):
    args = [*base_args, "-f", str(text), "-c", str(CONTEXT), "-b", BATCH, "-ub", UBATCH, "--chunks", str(CHUNKS),
            "-ctk", cache_k, "-ctv", cache_v, "--kl-divergence-base", str(base_file)]
    if compare:
        args.append("--kl-divergence")
    if fit_off:
        args += ["-fit", "off"]
    return args


def _number(pattern, text):
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def parse(text):
    """Kennzahlen aus der Ausgabe von llama-perplexity. Fehlt die KL-Divergenz, ist der Lauf gescheitert."""
    return {
        "kld": _number(r"Mean\s+KLD:\s+(-?[\d.]+)", text),
        "kld_error": _number(r"Mean\s+KLD:\s+-?[\d.]+\s+±\s+([\d.]+)", text),
        "kld_99": _number(r"99\.0%\s+KLD:\s+([\d.]+)", text),
        "kld_999": _number(r"99\.9%\s+KLD:\s+([\d.]+)", text),
        "same_top": _number(r"Same top p:\s+([\d.]+)", text),
        "ppl": _number(r"Final estimate: PPL = ([\d.]+)", text),
    }


def error_line(text):
    """Die aussagekräftigste Fehlerzeile aus der Ausgabe, damit man sieht, woran es lag."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for needle in ("error:", "invalid argument", "failed", "need at least", "out of memory", "unable"):
        found = [line for line in lines if needle in line.lower()]
        if found:
            return found[0][-240:]
    return lines[-1][-240:] if lines else ""


def level(kld, noise):
    """Stufe einer Abweichung: noise, small, visible oder strong."""
    if kld is None:
        return None
    if kld <= CALM_KLD:
        return "noise"
    ratio = kld / noise if noise and noise > 0 else float("inf")
    found = next(name for limit, name in LEVELS if ratio <= limit)
    if kld <= SMALL_KLD and found in ("visible", "strong"):
        return "small"
    return found


def recommend(points, noise, allowed=("noise",)):
    """Der sparsamste Typ, dessen Stufe erlaubt ist. Standard: nur „wie Rauschen“. Bei gleichem Speicher gewinnt die kleinere Abweichung."""
    fitting = [point for point in points if point.get("kld") is not None and (point["k"], point["v"]) not in (REFERENCE, NOISE)
               and level(point["kld"], noise) in allowed and point.get("kv_mib")]
    return min(fitting, key=lambda point: (point["kv_mib"], point["kld"])) if fitting else None


def run(args, cancel, on_process):
    """Startet einen Lauf und wartet. Liefert (Ausgabe, Rückgabewert) oder None nach Abbruch."""
    process = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                               creationflags=subprocess.CREATE_NO_WINDOW)
    on_process(process)
    chunks = []
    try:
        for line in process.stdout:
            chunks.append(line)
            if cancel.is_set():
                process.terminate()
                break
        process.wait()
    finally:
        on_process(None)
    if cancel.is_set():
        return None
    return "".join(chunks), process.returncode


def elapsed_since(started):
    return round(time.perf_counter() - started, 1)
