"""Assistent „Modell optimieren“: misst Kontext und weitere Parameter der Reihe nach und speichert das Ergebnis als Profil."""

import json
import os
import re
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import llama_kvq
import llama_loop
import llama_moecache
import llama_plot
from llama_lang import tr

CONTEXT_TOLERANCE = 0.95  # So viel vom besten Antworttempo muss eine Kontextgröße halten, damit sie als verlustfrei gilt.
CONTEXT_PROMPT_TOLERANCE = 0.85
MOE_TOLERANCE = 0.98  # Innerhalb davon gewinnt der Wert mit weniger VRAM.
MOE_PROMPT_TOLERANCE = 0.8  # Fast gleich schnelle Punkte, die den Prompt deutlich langsamer einlesen, scheiden aus.
UB_TOLERANCE = 0.97
SPEC_NEW_TEXT_TOLERANCE = 0.95  # So viel darf Spekulation bei neuem Text kosten, wenn sie wiederholten Text beschleunigt.
TIE_TOLERANCE = 0.98
MOE_STEP = 2
MOE_MAX_POINTS = 9
MOE_SAFE_STEP = 4  # Der erste Punkt liegt so viele Schichten über der Schätzung. Er soll sicher passen, damit sich aus ihm hochrechnen lässt.
MOE_FIT_MARGIN_MIB = 512  # So viel VRAM bleibt beim Hochrechnen frei. Kolibri lief mit 534 MiB Rest noch ohne Überlauf.
MOE_FULL_MIB = 768  # Näher an der Kartengröße meldet nvidia-smi auch Server, die schon in den RAM überlaufen. Solche Punkte taugen nicht zum Hochrechnen.
MOE_CACHE_MARGIN_MIB = 1024  # Kolibri: 7000 MiB Cache liefen, 8500 liefen über.
MOE_CACHE_MIN_MIB = 2048  # Kleinere Caches laden ständig Experten nach und bremsen mehr, als sie bringen.
MOE_CACHE_STEP = 256
OVERFLOW_PROMPT_SHARE = 0.5  # Ein übergelaufener Server liest den Prompt oft 20-mal langsamer ein.
CPU_MOE = "cmoe"  # Messpunkt mit allen Experten im RAM, „cmoe+7000“ zusätzlich mit 7000 MiB Experten-Cache.
NOOP = "-noop"  # „20-noop“: 20 Schichten im RAM, ihre Experten rechnet die CPU selbst (--no-op-offload). Nur bei Loop-Modellen.
UB_VALUES = ("256", "512", "1024", "2048", "4096")
UB_MIN = 32  # Läuft schon 256 über, halbiert der Schritt bis hierhin.
VRAM_MARGIN_MIB = 128  # Reserve beim Hochrechnen mit den Puffergrößen aus dem Log. Was CUDA selbst braucht, steckt schon im Bedarf.
MOE_CACHE_EXACT_MARGIN_MIB = 384
KV_VALUES = ("f16", "q8_0", "q4_0")
SPEC_VALUES = ("none", "ngram-simple", "ngram-mod")
SPEC_MTP_VALUES = ("draft-mtp", "draft-mtp,ngram-mod")
MOE_FIELDS = ("cpu_moe", "n_cpu_moe", "moe_cache", "override_tensor", "op_offload")
PANEL_BACKGROUND = "#fff4d6"
LIST_BACKGROUND = "#ffffff"
LIST_SELECTED = "#d9d8d3"
SIDE_WIDTH = 280
WINDOW_WIDTH = 1540
WINDOW_HEIGHT = 860
RANGE_POINTS = 7  # Vorgabe für die Zahl der Messpunkte beim Kontext. Einstellbar von RANGE_POINTS_MIN bis RANGE_POINTS_MAX.
RANGE_POINTS_MIN = 2
RANGE_POINTS_MAX = 15
RANGE_MIN_STEP = 1.05
MIN_CONTEXT = 1024
FULL_PROMPT_CONTEXT = 8448  # Ab hier passt der ganze Einlese-Prompt. Darunter wird er kürzer und das gemessene Tempo weniger vergleichbar.

TEXTS = {
    "context": (tr("Kontextgröße"), "-c", tr("Misst das Tempo bei verschiedenen Kontextgrößen. Wähle danach die Größe, die du nutzen möchtest.")),
    "range": (tr("Kontextgröße"), "-c", tr("Wähle den Bereich, in dem gemessen werden soll, und wie viele Messpunkte das Programm darin verteilt.")),
    "ncmoe": (tr("MoE-Experten"), "-ncmoe", tr("Rechnet aus einer ersten Messung aus, wie viele Experten höchstens in den VRAM passen, und misst dort. "
                                               "Passt das Modell nicht ganz in den VRAM, wird auch getestet, alle Experten in den RAM zu legen, mit und ohne "
                                               "Experten-Cache. Ist der Cache deutlich schneller, folgen etwa fünf bis acht Minuten Messung: wie oft er "
                                               "trifft und wie viel ein größerer Cache bringt. Bei Loop-Modellen wird zusätzlich getestet, ob die CPU die Experten im RAM selbst rechnet. "
                                               "Der beste Wert wird automatisch gewählt.")),
    "threads": (tr("CPU-Threads"), "-t", tr("Misst, mit wie vielen CPU-Threads der Teil des Modells im RAM am schnellsten rechnet. Automatisch bleibt, solange nichts merklich schneller ist.")),
    "ub": (tr("Micro-Batch"), "-ub", tr("Misst, wie schnell das Modell Prompts mit verschiedenen Micro-Batches einliest. Passt ein MoE-Modell nicht ganz in "
                                        "den VRAM, liegen dabei alle Experten im RAM, damit nichts überläuft. Größere Werte lesen schneller ein, brauchen "
                                        "aber mehr VRAM, und der Gewinn wird mit jedem Schritt kleiner. Die Empfehlung ist vorgewählt, du kannst einen "
                                        "anderen Wert anklicken oder einen eigenen messen.")),
    "spec": (tr("Spekulation"), "--spec-type", tr("Misst neuen und wiederholten Text. Gewählt wird das Schnellste bei wiederholtem Text, das neuen Text höchstens 5 % kostet.")),
    "gate": (tr("Qualität"), "", ""),
    "kvq": (tr("KV-Qualität"), "-ctk / -ctv", tr("Prüft, wie stark kleinere KV-Cache-Typen die Antworten verändern und wie viel VRAM sie sparen. "
                                                 "Um das Tempo geht es hier nicht.")),
    "ctk": (tr("KV-Cache K"), "-ctk", tr("Kann die Qualität beeinflussen. Wähle den Typ, den du nutzen möchtest. Neben jedem Wert steht die Bewertung "
                                         "aus dem Schritt KV-Qualität, falls du ihn gemessen hast.")),
    "ctv": (tr("KV-Cache V"), "-ctv", tr("Kann die Qualität beeinflussen. Wähle den Typ, den du nutzen möchtest. Neben jedem Wert steht die Bewertung "
                                         "aus dem Schritt KV-Qualität, falls du ihn gemessen hast.")),
    "result": (tr("Ergebnis"), "-c", tr("Misst alle Kontextgrößen mit den gewählten Einstellungen und vergleicht sie mit der Messung vom Anfang. Wähle rechts die Größe, die du nutzen möchtest.")),
}
MEANINGS = {
    "context": tr("Wie viel Text das Modell auf einmal im Blick behält: Verlauf, Dateien und die aktuelle Antwort."),
    "ncmoe": tr("Optimiert die Anzahl der Experten, die in den RAM ausgelagert werden."),
    "threads": tr("Wie viele Prozessorkerne mitrechnen. Wichtig nur, wenn ein Teil des Modells im RAM liegt."),
    "ub": tr("Wie viel Text auf einmal eingelesen wird. Größer liest lange Eingaben schneller, braucht aber mehr VRAM."),
    "spec": tr("Rät die nächsten Wörter voraus, das Modell prüft sie nur noch. Beschleunigt vor allem Text, der sich wiederholt, etwa Code."),
    "gate": tr("Freiwillig: Die folgenden Einstellungen können die Antworten verändern."),
    "kvq": tr("Wie stark ein kleinerer KV-Cache die Antworten verändert und wie viel VRAM er spart."),
    "ctk": tr("Wie genau der Kontext gespeichert wird, Teil K. Ungenauer spart VRAM, kann aber die Antworten verschlechtern."),
    "ctv": tr("Wie genau der Kontext gespeichert wird, Teil V. Ungenauer spart VRAM, kann aber die Antworten verschlechtern."),
    "result": tr("Misst noch einmal mit allen gewählten Einstellungen und zeigt, was sich gegenüber dem Anfang verbessert hat."),
}
KVQ_LEVELS = {  # Stufe: (Kurztext, Farbe, Erklärung)
    "noise": (tr("wie Rauschen"), "#1b7f3b", tr("Weicht nicht stärker ab als bloßes Runden mit bf16. Unbedenklich.")),
    "small": (tr("gering"), "#5c7f1b", tr("Etwas mehr als Rauschen. Im Alltag kaum zu merken, eher bei sehr langen Texten.")),
    "visible": (tr("spürbar möglich"), "#b35900", tr("Klar mehr als Rauschen. Bei Code, Zahlen und Fakten können häufiger Fehler auftreten.")),
    "strong": (tr("deutlich"), "#b3261e", tr("Das Modell rechnet merklich anders. Nur sinnvoll, wenn der gewünschte Kontext sonst nicht in den VRAM passt.")),
}
QUALITY_STEPS = ("kvq", "ctk", "ctv")
STEP_ORDER = ("context", "ub", "ncmoe", "threads", "spec", "gate", "result")
SWEEP_STEPS = ("context", "result")
CHOICE_STEPS = ("context", "ub", "ctk", "ctv", "result")


def ok_points(points):
    """Erfolgreich gemessene Punkte. Liefen alle in den VRAM-Überlauf, gelten diese, damit es überhaupt eine Wahl gibt."""
    good = [point for point in points if point.get("state") == "OK" and point.get("tps")]
    return good or [point for point in points if point.get("overflow") and point.get("tps")]


def recommend_context(points):
    """Der größte Kontext, bei dem Antwort und Einlesen noch etwa so schnell sind wie am besten Punkt."""
    measured = ok_points(points)
    if not measured:
        return None
    best = max(point["tps"] for point in measured)
    best_prompt = max((point.get("prompt_tps") or 0 for point in measured), default=0)
    fine = [point for point in measured if point["tps"] >= best * CONTEXT_TOLERANCE
            and (not best_prompt or (point.get("prompt_tps") or 0) >= best_prompt * CONTEXT_PROMPT_TOLERANCE)]
    return max(fine or measured, key=lambda point: point["ctx"])


def best_point(key, points):
    """Wendet die Regel des jeweiligen Schritts an. Liefert den besten gemessenen Punkt oder None."""
    measured = ok_points(points)
    if not measured:
        return None
    top = max(point["tps"] for point in measured)
    if key in SWEEP_STEPS:
        return recommend_context(points)
    if key == "ncmoe":
        fine = [point for point in measured if point["tps"] >= top * MOE_TOLERANCE]
        top_prompt = max(point.get("prompt_tps") or 0 for point in fine)
        if top_prompt:  # Ohne Op-Offload antwortet Inkling 2 gleich schnell, liest den Prompt aber nur halb so schnell ein.
            fine = [point for point in fine if (point.get("prompt_tps") or 0) >= top_prompt * MOE_PROMPT_TOLERANCE]
        # Fast gleich schnell: Der Punkt mit dem wenigsten VRAM lässt Platz für mehr Kontext. Ohne Messwert zählt, wie viel im RAM liegt.
        return min(fine, key=lambda point: (point.get("vram") is None, point.get("vram") or 0, -moe_count(point["value"], 10 ** 6)))
    if key == "ub":
        fine = [point for point in measured if point["tps"] >= top * UB_TOLERANCE]
        top_prompt = max(point.get("prompt_tps") or 0 for point in fine)
        fast = [point for point in fine if (point.get("prompt_tps") or 0) >= top_prompt * UB_TOLERANCE]
        return min(fast, key=lambda point: int(point["value"]))
    if key == "spec":
        fine = [point for point in measured if point["tps"] >= top * SPEC_NEW_TEXT_TOLERANCE]
        return max(fine, key=lambda point: point.get("repeat_tps") or point["tps"])
    # Die Liste beginnt beim genauesten Typ. Er bleibt, solange ein kleinerer kaum schneller ist.
    return next(point for point in measured if point["tps"] >= top * TIE_TOLERANCE)


def moe_plan(center, layers):
    values = (center + offset for offset in (-2 * MOE_STEP, -MOE_STEP, 0, MOE_STEP, 2 * MOE_STEP))
    return sorted({min(layers, max(0, value)) for value in values})


def moe_count(value, layers):
    """Zahl der Schichten, deren Experten im RAM liegen. -cmoe legt alle dorthin."""
    value = str(value)
    return layers if value.startswith(CPU_MOE) else int(value.removesuffix(NOOP))


def moe_noop(value):
    """Ob der Messpunkt ohne Op-Offload läuft."""
    return str(value).endswith(NOOP)


def moe_cache_of(value):
    value = str(value)
    return int(value.split("+", 1)[1]) if value.startswith(CPU_MOE + "+") else 0


def moe_label(value):
    value = str(value)
    if value == CPU_MOE:
        return tr("alle")
    if value.startswith(CPU_MOE + "+"):
        return tr("alle, Cache {mib} MiB", mib=moe_cache_of(value))
    if moe_noop(value):
        return tr("{count}, CPU rechnet", count=moe_count(value, 0))
    return value


def moe_sort_key(point):
    """Zahlen aufsteigend, danach -cmoe ohne und mit Cache."""
    value = str(point.get("value", ""))
    if value.isdigit() or moe_noop(value):
        return 0, moe_count(value, 0), int(moe_noop(value))
    return 1, 0, moe_cache_of(value)


def moe_values_text(values, info):
    """Die MoE-Verteilung als kurzer Text: „40“, „alle“ oder „alle, Cache 7000 MiB“."""
    if values.get("cpu_moe"):
        cache = str(values.get("moe_cache", "")).strip()
        return moe_label(CPU_MOE + (f"+{cache}" if cache.isdigit() and int(cache) > 0 else ""))
    if info.get("loop"):
        count = llama_loop.offload_count(info, values.get("override_tensor", ""))
        if count and values.get("op_offload", "").strip() == "aus":
            return moe_label(f"{count}{NOOP}")
        return str(count) if count else ""
    return str(values.get("n_cpu_moe", "")).strip()


def moe_layer_sizes(info):
    """MiB der Experten je Schicht in der Reihenfolge, in der sie in den RAM wandern."""
    by_layer = info.get("expert_by_layer") or {}
    average = info.get("expert_mib", 0) / max(1, info.get("expert_layers") or 1)
    return [by_layer.get(layer, by_layer.get(str(layer), average)) for layer in llama_loop.offload_order(info)]


def vram_room(point, total):
    """(belegt, Grenze) eines Punkts zum Hochrechnen, oder None, wenn er dafür nicht taugt.
    Mit den Puffergrößen aus dem Log genau: Bedarf gegen den freien VRAM vor dem Start. Sonst nvidia-smi gegen die Kartengröße,
    dann aber nur, wenn die Karte nicht voll ist, denn ein übergelaufener Server sieht dort genauso aus."""
    if point.get("vram_need") and point.get("vram_free"):
        return None if point.get("overflow") else (point["vram_need"], point["vram_free"] - VRAM_MARGIN_MIB)
    if point.get("vram") and total and point["vram"] < total - MOE_FULL_MIB:
        return point["vram"], total - MOE_FIT_MARGIN_MIB
    return None


def moe_fit_count(count, used, limit, sizes):
    """Kleinste Zahl Expertenschichten im RAM, bei der alles in den VRAM passt. Hochgerechnet aus einem gemessenen Punkt:
    count Schichten im RAM belegten used MiB. Jede Schicht, die auf die GPU wandert, kommt mit ihrer Größe dazu."""
    for candidate in range(len(sizes) + 1):
        if used + sum(sizes[candidate:count]) - sum(sizes[count:candidate]) <= limit:
            return candidate
    return len(sizes)


def mark_overflow(points, total):
    """Übergelaufene Punkte: nvidia-smi meldet die Karte voll, und der Prompt läuft viel langsamer als beim besten Punkt.
    Unter Windows legt der Treiber dann einen Teil in den RAM, ohne Fehler. Solche Punkte zählen nicht als Ergebnis."""
    if not total:
        return
    measured = ok_points(points)
    top_prompt = max((point.get("prompt_tps") or 0 for point in measured), default=0)
    for point in measured:
        if point.get("vram_need"):  # Mit Puffergrößen aus dem Log ist schon beim Messen entschieden, ob er überläuft.
            continue
        full = (point.get("vram") or 0) >= total - MOE_FULL_MIB
        if full and top_prompt and (point.get("prompt_tps") or 0) < top_prompt * OVERFLOW_PROMPT_SHARE:
            point["state"] = tr("VRAM übergelaufen")
            point["overflow"] = True


MOE_MIN_COST_SHARE = 0.25  # Untergrenze für die Kosten einer Schicht beim Nachsuchen, als Anteil ihrer Größe.


def moe_outer_count(info):
    """Zahl der äußeren, nur einmal gerechneten Expertenschichten eines Loop-Modells. 0 bei anderen Modellen."""
    loop = info.get("loop")
    if not loop:
        return 0
    return sum(1 for layer in llama_loop.offload_order(info) if not loop["start"] <= int(layer) < loop["end"])


def moe_refine(points, sizes, outer=0):
    """Nächster Punkt näher an der echten Grenze, oder None. Nur mit Puffergrößen aus dem Log.
    Nicht jede Schicht kostet auf der GPU ihre volle Größe: Bei Inkling 2 kopiert llama.cpp die Experten geloopter Schichten im RAM
    ohnehin in den Rechenpuffer, auf der GPU kosten sie dann nur rund ein Drittel. Deshalb wird die Steigung aus zwei Messungen genommen
    und so lange näher an die Grenze gegangen, bis die Nachbarschicht überläuft oder kein Platz mehr bleibt."""
    known = [point for point in points if str(point["value"]).isdigit() and point.get("vram_need") and point.get("vram_free")]
    safe = [point for point in known if not point.get("overflow")]
    if not safe:
        return None
    lowest = min(safe, key=lambda point: int(point["value"]))
    count = int(lowest["value"])
    below = [int(point["value"]) for point in known if point.get("overflow") and int(point["value"]) < count]
    floor = max(below) + 1 if below else 0
    if count <= floor:
        return None
    others = [point for point in known if point is not lowest]
    average = sum(sizes) / max(1, len(sizes))
    slope = 0.0
    if others:  # Ohne zweiten Punkt gilt die Untergrenze, dann wird vorsichtig ein Punkt weiter unten probiert.
        neighbour = min(others, key=lambda point: abs(int(point["value"]) - count))
        slope = abs(neighbour["vram_need"] - lowest["vram_need"]) / max(1, abs(int(neighbour["value"]) - count))
    slope = max(slope, average * MOE_MIN_COST_SHARE)
    limit = min(point["vram_free"] for point in known) - VRAM_MARGIN_MIB  # Der freie VRAM schwankt mit dem Desktop, der kleinste Wert gilt.
    steps = int((limit - lowest["vram_need"]) // slope)
    flat = not others or slope <= average * MOE_MIN_COST_SHARE
    if steps < 1 and outer and count > outer and flat:
        # Geloopte Schichten auf die GPU zu holen kostet fast nichts, weil ihr Platz im Rechenpuffer frei wird (Inkling 2: 18 bis 24
        # Schichten im RAM brauchten gleich viel VRAM). Deshalb weiter Richtung äußere Schichten, auch ohne rechnerischen Platz.
        steps = min(MOE_SAFE_STEP, count - outer)
    if steps < 1:
        return None
    tried = {int(point["value"]) for point in points if str(point["value"]).isdigit()}
    candidate = max(floor, count - steps)
    while candidate in tried and candidate < count:
        candidate += 1
    return candidate if candidate < count else None


def moe_start(estimate, layers, total):
    """Erste Messpunkte. Mit bekannter Kartengröße ein sicherer Punkt über der Schätzung, aus dem sich die Grenze hochrechnen lässt.
    Passt das Modell laut Schätzung nicht ganz in den VRAM, kommt -cmoe dazu. Ohne Kartengröße wie bisher um die Schätzung herum."""
    plan = [min(layers, estimate + MOE_SAFE_STEP)] if total else moe_plan(estimate, layers)
    return [str(value) for value in plan] + ([CPU_MOE] if estimate > 0 else [])


def moe_next(points, layers, sizes, total, cache_ok, outer=0):
    """Nächste Messpunkte nach den bisherigen. Leer, wenn die Suche fertig ist.
    Aus dem Punkt, der am knappsten sicher in den VRAM passt, wird die Grenze berechnet und dort sowie zwei Schichten darüber gemessen.
    Liegen Experten im RAM, kommt -cmoe mit einem Cache dazu, der den übrigen VRAM füllt."""
    tried = {str(point["value"]) for point in points}
    room = MOE_MAX_POINTS - len(points)
    if room <= 0:
        return []
    measured = ok_points(points)
    exact = any(point.get("vram_need") and point.get("vram_free") for point in points)
    if not (exact or total) or (measured and not any(point.get("vram") or point.get("vram_need") for point in measured)):
        # Ohne VRAM-Werte (etwa ohne NVIDIA-Karte und ohne Puffergrößen im Log) wie bisher.
        return [str(value) for value in moe_more([point for point in points if str(point["value"]).isdigit()], layers)][:room]
    numbers = [point for point in points if str(point["value"]).isdigit() and point.get("tps") and not point.get("overflow")]
    safe = [point for point in numbers if vram_room(point, total)]
    wanted = []
    fit = None
    if safe:
        base = min(safe, key=lambda point: int(point["value"]))  # Am nächsten an der Grenze, also am genauesten.
        fit = moe_fit_count(int(base["value"]), *vram_room(base, total), sizes)
        wanted += [fit, min(layers, fit + MOE_STEP)]
        ordered = sorted(int(point["value"]) for point in numbers)
        best = int(max(numbers, key=lambda point: point["tps"])["value"])
        if len(ordered) >= 2 and best == ordered[-1] and best >= fit + MOE_STEP and best < layers:  # Mehr im RAM war am schnellsten: weiter in diese Richtung.
            wanted.append(min(layers, best + MOE_STEP))
        if fit > 0:
            wanted.append(CPU_MOE)
        closer = moe_refine(points, sizes, outer) if str(fit) in tried else None  # Erst nach dem Punkt an der berechneten Grenze.
        if closer is not None:
            wanted.insert(0, closer)
    else:  # Noch kein Punkt passt sicher: weiter in Richtung RAM.
        highest = max((int(point["value"]) for point in points if str(point["value"]).isdigit()), default=-MOE_SAFE_STEP)
        if highest < layers:
            wanted.append(min(layers, highest + MOE_SAFE_STEP))
    cpu = next((point for point in points if str(point["value"]) == CPU_MOE and point.get("tps")), None)
    room_cpu = vram_room(cpu, total) if cpu else None
    if cache_ok and room_cpu and fit != 0:
        used, limit = room_cpu
        # Aus dem Log genau: kleine Reserve. Mit nvidia-smi bleibt es bei 1 GB Abstand zur Kartengröße wie bisher.
        margin = MOE_CACHE_EXACT_MARGIN_MIB if cpu.get("vram_need") else MOE_CACHE_MARGIN_MIB - MOE_FIT_MARGIN_MIB
        cache = int(limit - used - margin) // MOE_CACHE_STEP * MOE_CACHE_STEP
        for point in points:  # Lief ein Cache über, kommt ein kleinerer dran.
            if point.get("overflow") and moe_cache_of(point["value"]):
                cache = min(cache, int(moe_cache_of(point["value"]) * 0.75) // MOE_CACHE_STEP * MOE_CACHE_STEP)
        if cache >= MOE_CACHE_MIN_MIB:
            wanted.append(f"{CPU_MOE}+{cache}")
    fresh = [value for value in dict.fromkeys(str(value) for value in wanted) if value not in tried]
    if not fresh and outer and exact:
        fresh = [value for value in moe_noop_next(points, layers, sizes, outer) if value not in tried]
    return fresh[:room]


def moe_noop_next(points, layers, sizes, outer):
    """Messpunkte ohne Op-Offload für Loop-Modelle, deren geloopte Schichten nicht ganz auf die GPU passen. Nur mit Puffergrößen aus dem Log.
    Mit Op-Offload kopiert llama.cpp die Experten geloopter Schichten im RAM in den Rechenpuffer. Das kostet so viel VRAM wie die Schichten
    selbst (Caveling 2 bei 171K: 8,3 GB). Ohne Op-Offload rechnet die CPU diese Experten, der Platz geht an Loop-Schichten auf der GPU
    (Caveling: 24,7 statt 19,3 Token/s). Lange Prompts liest sie dann langsamer ein, deshalb nur, wenn es nötig ist."""
    if any(str(point["value"]).isdigit() and int(point["value"]) <= outer and point.get("tps") and not point.get("overflow") for point in points):
        return []  # Die geloopten Schichten passen ganz auf die GPU, es entstehen keine Kopien.
    tried = {str(point["value"]) for point in points}
    base_value = f"{layers}{NOOP}"
    if base_value not in tried:
        return [base_value]
    known = [point for point in points if moe_noop(point["value"]) and point.get("tps") and point.get("vram_need") and point.get("vram_free")]
    safe = [point for point in known if not point.get("overflow")]
    if not safe:
        return []  # Selbst mit allen Experten im RAM und ohne Kopien passt es nicht.
    base = min(safe, key=lambda point: moe_count(point["value"], layers))
    limit = min(point["vram_free"] for point in known) - VRAM_MARGIN_MIB
    fit = moe_fit_count(moe_count(base["value"], layers), base["vram_need"], limit, sizes)
    if fit <= outer:  # Ohne geloopte Schichten im RAM gibt es nichts zu kopieren, dann mit Op-Offload.
        return [str(outer)]
    over = [moe_count(point["value"], layers) for point in known if point.get("overflow")]
    if fit in over:
        fit = max(over) + 1
    return [f"{count}{NOOP}" for count in dict.fromkeys((fit, fit + 1)) if count <= layers]


def ub_more(points):
    """Lief schon der kleinste Micro-Batch über oder scheiterte er, kommt die Hälfte dran, bis hinunter zu UB_MIN.
    Bei manchen Modellen wächst der Rechenpuffer mit Micro-Batch mal Kontext, etwa bei Inkling 2 auf 56 GB mit 1024 und 256K."""
    tried = sorted(int(point["value"]) for point in points if str(point["value"]).isdigit())
    if not tried or tried[0] <= UB_MIN:
        return []
    smallest = next(point for point in points if str(point["value"]) == str(tried[0]))
    if not smallest.get("overflow") and smallest.get("tps"):
        return []
    if smallest.get("tps") and not ub_can_fit(points, smallest):
        return []
    return [str(tried[0] // 2)]


def ub_gains(points):
    """Für jeden Micro-Batch: wie viel VRAM er mehr braucht als der kleinste und wie viel schneller er pro 100 MiB mehr einliest
    als der nächstkleinere. Zeigt, ab wann ein größerer Wert den VRAM schlechter nutzt als etwa der Experten-Cache.
    Liefert {Wert: (VRAM mehr, Einlesen je 100 MiB)} als fertige Texte."""
    measured = sorted((point for point in ok_points(points) if str(point.get("value", "")).isdigit() and (point.get("vram_need") or point.get("vram"))),
                      key=lambda point: int(point["value"]))
    if not measured:
        return {}
    need = lambda point: point.get("vram_need") or point.get("vram")
    smallest = min(need(point) for point in measured)
    result = {}
    previous = None
    for point in measured:
        more = need(point) - smallest
        gain = ""
        if previous is not None and point.get("prompt_tps") and previous.get("prompt_tps") and need(point) > need(previous):
            value = (point["prompt_tps"] - previous["prompt_tps"]) / (need(point) - need(previous)) * 100
            gain = f"{value:+.0f}"
        result[str(point["value"])] = (f"{more:+.0f}" if more else "0", gain)
        previous = point
    return result


def ub_can_fit(points, smallest):
    """Ob ein kleinerer Micro-Batch den Überlauf beheben könnte. Nur mit Puffergrößen aus dem Log, sonst wird weiter halbiert.
    Der Bedarf sinkt mit dem Micro-Batch nur um den Rechenpuffer. Reicht selbst UB_MIN nach der gemessenen Steigung nicht, liegt der
    Überlauf an Gewichten, KV-Cache oder kopierten Experten (Caveling 2 bei 171K: 17,8 GB bei 256, 17,3 GB bei 32, frei 11,4 GB)."""
    need, free = smallest.get("vram_need"), smallest.get("vram_free")
    if not need or not free:
        return True
    value = int(smallest["value"])
    larger = [point for point in points if str(point["value"]).isdigit() and int(point["value"]) > value and point.get("vram_need")]
    if not larger:
        return True
    nearest = min(larger, key=lambda point: int(point["value"]))
    slope = max(0.0, (nearest["vram_need"] - need) / (int(nearest["value"]) - value))
    return need - slope * (value - UB_MIN) <= free - VRAM_MARGIN_MIB


def moe_more(points, layers):
    """Liegt das Beste am Rand der Messreihe, geht die Suche in dieser Richtung weiter."""
    measured = ok_points(points)
    tried = sorted(int(point["value"]) for point in points)
    if not measured or len(tried) >= MOE_MAX_POINTS:
        return []
    best = int(max(measured, key=lambda point: point["tps"])["value"])
    if best == tried[0] and best > 0:
        return [max(0, best - MOE_STEP)]
    if best == tried[-1] and best < layers:
        return [min(layers, best + MOE_STEP)]
    return []


def parse_tokens(text):
    """Liest eine Kontextgröße wie 32768, 32.768 oder 32k. Wirft ValueError, wenn das nicht geht."""
    match = re.fullmatch(r"(\d[\d.]*)\s*([kK]?)", text.strip())
    if not match:
        raise ValueError(tr("„{strip}“ ist keine Kontextgröße. Beispiele: 16k, 32768, 260k.", strip=text.strip()))
    return int(match.group(1).replace(".", "")) * (1024 if match.group(2) else 1)


def read_range(low_text, high_text, trained):
    """Prüft den Kontext-Bereich gegen das Modell. Liefert (von, bis, Hinweis). Liegt „bis“ darüber, gilt das Maximum des Modells."""
    low, high = parse_tokens(low_text), parse_tokens(high_text)
    if low < MIN_CONTEXT:
        raise ValueError(tr("Der Kontext muss mindestens {min_context} Tokens groß sein.", min_context=llama_plot.format_number(MIN_CONTEXT, 0)))
    if trained and low >= trained:
        raise ValueError(tr("„Von“ muss unter dem Maximum dieses Modells von {trained} Tokens liegen.", trained=llama_plot.format_number(trained, 0)))
    note = ""
    if trained and high > trained:
        high = trained
        note = tr("Das Modell unterstützt höchstens {trained} Tokens, deshalb wird nur bis dahin gemessen.", trained=llama_plot.format_number(trained, 0))
    if high <= low:
        raise ValueError(tr("„Bis“ muss größer sein als „Von“."))
    return low, high, note


def range_contexts(low, high, limit=None, count=RANGE_POINTS):
    """Verteilt die Messpunkte gleichmäßig auf der logarithmischen Achse. Die geschätzte VRAM-Grenze wird einer davon, denn dort knickt das Tempo meist ab."""
    count = max(RANGE_POINTS_MIN, int(count))
    ratio = (high / low) ** (1 / (count - 1))
    inner = [round(low * ratio ** number / 1024) * 1024 for number in range(1, count - 1)]
    inner = [value for value in inner if low < value < high]
    if limit and low < limit < high:
        if inner:
            inner.remove(min(inner, key=lambda value: abs(value - limit)))
        inner.append(limit)
    points = [low]
    for value in sorted(inner) + [high]:  # Sehr dicht beieinanderliegende Punkte zeigen nichts Neues und überdecken sich im Diagramm.
        if value >= points[-1] * RANGE_MIN_STEP or value == high:
            points.append(value)
    if len(points) > 2 and points[-1] < points[-2] * RANGE_MIN_STEP:
        del points[-2]
    return points


THREAD_SHARES = (1 / 4, 1 / 3, 1 / 2, 2 / 3, 1)  # Anteile der echten Kerne. Bei 8 schnellen und 16 langsamen Kernen sind das 6, 8, 12, 16 und 24.


def thread_plan(cores, current=""):
    """Messreihe für -t: zuerst automatisch als Ausgangspunkt, dann aufsteigend. So bleibt automatisch gewählt, wenn nichts merklich schneller ist."""
    counts = sorted({max(1, round(cores * share)) for share in THREAD_SHARES} | ({int(current)} if current.isdigit() and int(current) > 0 else set()))
    return ["auto"] + [str(count) for count in counts]


def with_current(values, current):
    """Der aktuelle Wert gehört immer zur Messreihe, damit der Ausgangspunkt vergleichbar bleibt."""
    return list(values) + ([current] if current and current not in values else [])


def phase_text(phases):
    """Sekunden je Abschnitt eines Messpunkts als „41 · 10 · 11+10“: Laden, Prompt, Antwort (+ wiederholter Text).
    Beenden und Warten auf freien VRAM stehen nicht dabei, sie kosten immer etwa gleich viel."""
    if not phases:
        return ""
    def part(main, extra=None):
        if main not in phases:
            return "–"
        text = str(round(phases[main]))
        return text + (f"+{round(phases[extra])}" if extra and phases.get(extra, 0) >= 0.5 else "")
    return " · ".join((part("load"), part("prompt"), part("answer", "repeat")))


def repeat_lines(target):
    """Immer derselbe Code. Abschreiben zeigt, was Spekulation bei wiederholtem Text bringt."""
    return "\n".join(f"def funktion_{number}(wert):\n    return wert * {number} + {number % 7}\n" for number in range(max(target, 400) // 22))


class OptimizeWindow(tk.Toplevel):
    def __init__(self, app, exe, model, info, values, free, folder, resume=None):
        super().__init__(app)
        self.app = app
        self.exe = exe
        self.model = model
        self.info = info
        self.start_values = dict(values)
        self.current = dict(values)
        self.free = free
        self.folder = Path(folder)
        self.stamp = time.strftime(tr("%d.%m.%Y %H:%M"))
        self.cancel = None
        self.running = False
        self.steps = []
        self.step = None
        self.shown = None
        self.base_point = None
        self.saved_profile = ""
        self.closed = False
        self.figure = None
        self.canvas = None
        self.measure_total = 0
        self.aborted = False
        self.final_changed = False
        self.final_backup = None
        self.range = None
        self.kvq_proc = None
        self.range_default = app.optimize_range_default(self.current)
        self.title(tr("Modell optimieren: {stem}", stem=model.stem))
        self.geometry(f"{min(WINDOW_WIDTH, self.winfo_screenwidth() - 40)}x{min(WINDOW_HEIGHT, self.winfo_screenheight() - 80)}")  # So breit, dass die Balkenbeschriftungen lesbar sind.
        self.minsize(1000, 780)  # Darunter passen nicht mehr alle Schritte samt Erklärung in die linke Liste.
        self.transient(app)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._build()
        if resume:
            self._restore(resume)
            return
        # Der Micro-Batch kommt vor den Experten: Er bestimmt die Größe des Rechenpuffers im VRAM, und mit dem fertigen Wert lässt sich
        # die Grenze für die Experten genau berechnen. Umgekehrt könnte ein größerer Micro-Batch die gewählte Verteilung überlaufen lassen.
        for key in STEP_ORDER:
            if key != "ncmoe" or info.get("experts"):  # Normale Modelle haben keine Experten, die sich verteilen ließen.
                self.steps.append(self._new_step(key))
        self._refresh_list()
        self._begin(self.steps[0])

    def _restore(self, report):
        """Setzt einen gespeicherten Lauf fort. Fertige Schritte bleiben, ein abgebrochener Schritt beginnt von vorn.
        Ältere Läufe enthalten noch „Kontext erneut“ und das alte Ergebnis. Beides misst das neue Ergebnis ohnehin neu."""
        saved = {step["key"]: step for step in report.get("steps", [])}
        self.start_values.update(report.get("start") or {})
        self.current.update(report.get("current") or {})
        self.stamp = report.get("time") or self.stamp
        self.saved_profile = report.get("profile") or ""
        later = any(key in saved for key in ("kvq", "ctk", "ctv", "c", "final", "result"))
        for key in STEP_ORDER[:-1] + QUALITY_STEPS + ("result",):
            if key == "ncmoe" and not self.info.get("experts"):
                continue
            if key == "threads" and key not in saved and "spec" in saved:
                # Ältere Läufe kennen den Schritt nicht. Nachträglich messen hieße, alles danach zu wiederholen.
                step = self._new_step(key)
                step.update(done=True, skipped=True)
                self.steps.append(step)
                continue
            if key in QUALITY_STEPS and key not in saved:
                continue
            step = self._new_step(key)
            data = saved.get(key)
            if data:
                step.update({name: data[name] for name in ("points", "selected", "done", "skipped", "image", "with_q4", "error", "cache_check") if name in data})
            elif key == "gate" and later:  # Der Qualitätsschritt hat selbst keine Messwerte und steht in älteren Läufen nicht in der Datei.
                step["done"] = True
                step["skipped"] = not any(name in saved for name in QUALITY_STEPS)
            self.steps.append(step)
        context = self.steps[0]
        requested = [point["requested"] for point in context["points"]]
        self.range = (min(requested), max(requested))
        sweeps = self.app._saved_sweeps()
        for step in self.steps:
            if step["key"] not in SWEEP_STEPS or not step["points"]:
                continue
            sweep = next((item for item in sweeps if item.get("image") == step["image"]), None)
            if sweep is None:
                sweep = {"time": self.stamp, "model": self.model.stem, "settings": self.app.optimize_describe(self.current), "fit_limit": self.app.optimize_limit(self.current),
                         "free": self.free, "contexts": sorted(point["requested"] for point in step["points"]), "complete": True, "image": step["image"]}
            sweep["points"] = step["points"]  # Dieselbe Liste wie im Schritt, damit Nachmessungen in beiden erscheinen.
            if step["key"] == "result":
                sweep["baseline"] = context["points"]
            step["sweep"] = sweep
        self.app._log_app(tr("Optimieren: Lauf vom {time} wird fortgesetzt.", time=self.stamp))
        self._refresh_list()
        waiting = next((step for step in self.steps if not step["done"]), None)
        if waiting is None:  # Alles war schon fertig gemessen: Es geht beim Ergebnis weiter, dort lässt sich wählen und speichern.
            self.step = self.steps[-1]
            self._finish_context(self.steps[-1])
            return
        waiting.update(points=[], selected=None, skipped=False)
        waiting.pop("sweep", None)
        for later in self.steps[self.steps.index(waiting) + 1:]:
            # Nur bei Läufen aus älteren Versionen, die den Micro-Batch erst nach den Experten maßen: Was danach kommt, hängt vom
            # neu gemessenen Schritt ab und wird wiederholt.
            if later["done"]:
                later.update(points=[], selected=None, done=False, skipped=False)
                later.pop("sweep", None)
        self.status_var.set(tr("Lauf vom {time} fortgesetzt. Die gemessenen Schritte bleiben.", time=self.stamp))
        self._begin(waiting)

    # ---------- Aufbau ----------

    def _build(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        side = ttk.Frame(self, padding=(10, 10, 6, 10))
        side.grid(row=0, column=0, sticky="ns")
        ttk.Label(side, text=tr("Schritte"), style="Head.TLabel").pack(anchor="w")
        self.step_list = tk.Frame(side, background=LIST_BACKGROUND, width=SIDE_WIDTH)
        self.step_list.pack(fill="y", expand=True, pady=(4, 0))
        self.step_list.pack_propagate(False)

        main = ttk.Frame(self, padding=(4, 10, 10, 10))
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)
        main.bind("<Configure>", lambda event: self._fit_text(event.width), add="+")
        self.head_var = tk.StringVar()
        ttk.Label(main, textvariable=self.head_var, font=("Segoe UI", 13, "bold")).grid(row=0, column=0, sticky="w")
        self.explain_var = tk.StringVar()
        self.explain = ttk.Label(main, textvariable=self.explain_var, wraplength=650, justify="left")
        self.explain.grid(row=1, column=0, sticky="w", pady=(2, 6))

        self.body = ttk.Frame(main)
        self.body.grid(row=2, column=0, sticky="nsew")
        self.body.columnconfigure(0, weight=1)
        self.body.rowconfigure(0, weight=1)
        self._build_range_page()
        self._build_measure_page()
        self._build_gate_page()
        self._build_kvq_page()
        self._build_finish(main)

        status = ttk.Frame(main)
        status.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.bar = ttk.Progressbar(status, length=170)
        self.bar.pack(side="left")
        self.status_var = tk.StringVar()
        ttk.Label(status, textvariable=self.status_var).pack(side="left", padx=(10, 0))

        nav = ttk.Frame(main)
        nav.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.abort_button = ttk.Button(nav, text=tr("Abbrechen"), style="Big.TButton", command=self.abort)
        self.abort_button.pack(side="left")
        ttk.Button(nav, text=tr("Diagramme öffnen"), style="Big.TButton", command=self.open_folder).pack(side="left", padx=(6, 0))
        self.next_button = ttk.Button(nav, text=tr("Weiter"), style="Big.TButton", command=self.next_step, state="disabled")
        self.next_button.pack(side="right")

    def _fit_text(self, width):
        """Die langen Texte nutzen die Breite, die das Fenster gerade hat."""
        wrap = max(400, width - 30)
        self.explain.configure(wraplength=wrap)
        self.final_note_label.configure(wraplength=wrap)
        self.gate_warning.configure(wraplength=wrap - 30)
        self.range_note.configure(wraplength=wrap)
        for label in self.kvq_wrapped:
            label.configure(wraplength=wrap - 30)

    def _build_range_page(self):
        self.range_page = page = ttk.Frame(self.body)
        low, high, _limit, trained = self.range_default
        maximum = tr("Dieses Modell unterstützt bis zu {trained} Tokens Kontext.", trained=llama_plot.format_number(trained, 0)) if trained else tr("Die Modelldatei nennt keine Obergrenze für den Kontext.")
        ttk.Label(page, text=maximum, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        row = ttk.Frame(page)
        row.pack(anchor="w", pady=(10, 0))
        self.range_low_var = tk.StringVar(value=str(low))
        self.range_high_var = tk.StringVar(value=str(high))
        for label, var in ((tr("Von"), self.range_low_var), (tr("Bis"), self.range_high_var)):
            ttk.Label(row, text=label).pack(side="left", padx=(0, 6))
            ttk.Entry(row, textvariable=var, width=12, font=("Segoe UI", 11)).pack(side="left", padx=(0, 16))
            var.trace_add("write", lambda *_: self._update_range())
        ttk.Label(row, text=tr("zum Beispiel 16k, 32768 oder 260k"), style="Hint.TLabel").pack(side="left")
        count_row = ttk.Frame(page)
        count_row.pack(anchor="w", pady=(8, 0))
        ttk.Label(count_row, text=tr("Anzahl Messpunkte")).pack(side="left", padx=(0, 6))
        saved = str(self.app.config_data.get("optimize_points", RANGE_POINTS))
        self.range_count_var = tk.StringVar(value=saved if saved.isdigit() else str(RANGE_POINTS))
        ttk.Spinbox(count_row, from_=RANGE_POINTS_MIN, to=RANGE_POINTS_MAX, textvariable=self.range_count_var, width=5,
                    font=("Segoe UI", 11)).pack(side="left", padx=(0, 16))
        self.range_count_var.trace_add("write", lambda *_: self._update_range())
        ttk.Label(count_row, text=tr("mehr Punkte zeigen genauer, wo das Tempo einbricht, kosten aber je etwa eine Minute"),
                  style="Hint.TLabel").pack(side="left")
        self.range_points_var = tk.StringVar()
        ttk.Label(page, textvariable=self.range_points_var, justify="left").pack(anchor="w", pady=(12, 0))
        self.range_note_var = tk.StringVar()
        self.range_note = ttk.Label(page, textvariable=self.range_note_var, justify="left", wraplength=800)
        self.range_note.pack(anchor="w", pady=(6, 0))
        # Bei MoE-Modellen brachte der Schritt in den Messungen wenig, bei normalen Modellen mit CPU-Anteil eher. Deshalb dort vorgewählt.
        self.threads_var = tk.BooleanVar(value=not self.info.get("experts"))
        ttk.Checkbutton(page, text=tr("CPU-Threads mitmessen (lohnt sich vor allem bei normalen Modellen, die nicht ganz in den VRAM passen)"),
                        variable=self.threads_var).pack(anchor="w", pady=(12, 0))
        self.start_button = ttk.Button(page, text=tr("Messung starten"), style="Big.TButton", command=self.start_range)
        self.start_button.pack(anchor="w", pady=(14, 0))
        self._update_range()

    def _update_range(self):
        """Zeigt beim Tippen, was gemessen würde und ob das Modell den Bereich unterstützt."""
        _low, _high, limit, trained = self.range_default
        try:
            low, high, note = read_range(self.range_low_var.get(), self.range_high_var.get(), trained)
            count = self.range_count_var.get().strip()
            if not count.isdigit() or not RANGE_POINTS_MIN <= int(count) <= RANGE_POINTS_MAX:
                raise ValueError(tr("Die Zahl der Messpunkte muss zwischen {low} und {high} liegen.", low=RANGE_POINTS_MIN, high=RANGE_POINTS_MAX))
        except ValueError as err:
            self.range_points_var.set("")
            self.range_note_var.set(str(err))
            self.range_note.configure(foreground="#b3261e")
            self.start_button.configure(state="disabled")
            return None
        self.range_count = int(count)
        points = range_contexts(low, high, limit, self.range_count)
        self.range_points_var.set(tr("Messpunkte: ") + ", ".join(llama_plot.compact_tokens(value) for value in points))
        notes = [note] if note else []
        if limit and low < limit < high:
            notes.append(tr("Laut Schätzung passt alles bis etwa {limit} in den VRAM. Dieser Wert ist als Messpunkt dabei.", limit=llama_plot.compact_tokens(limit)))
        elif limit and limit >= high:
            notes.append(tr("Laut Schätzung passt der ganze Bereich in den VRAM."))
        elif limit is not None:
            notes.append(tr("Laut Schätzung passt schon der kleinste Wert nicht ganz in den VRAM."))
        if low < FULL_PROMPT_CONTEXT:
            notes.append(tr("Unter {full_prompt_context} Tokens wird der Prompt beim Einlesen kürzer. Diese Werte sind nicht "
                "ganz vergleichbar.", full_prompt_context=llama_plot.format_number(FULL_PROMPT_CONTEXT, 0)))
        self.range_note_var.set("\n".join(notes))
        self.range_note.configure(foreground="#b35900" if note else "")
        self.start_button.configure(state="normal")
        return low, high

    def start_range(self):
        chosen = self._update_range()
        if chosen:
            self.range = chosen
            self.app.config_data["optimize_points"] = self.range_count  # Gilt beim nächsten Mal als Vorgabe.
            self._begin(self.steps[0])

    def _build_measure_page(self):
        self.measure_page = page = ttk.Frame(self.body)
        page.columnconfigure(0, weight=1)
        page.rowconfigure(0, weight=1)
        self.plot = ttk.Frame(page)
        self.plot.grid(row=0, column=0, sticky="nsew")
        columns = {"value": (tr("Wert"), 160), "prompt_tps": (tr("Prompt Tok/s"), 84), "tps": ("Tok/s", 52), "repeat_tps": (tr("Wiederholt"), 72), "vram": (tr("VRAM MiB"), 66),
                   "vram_more": (tr("VRAM mehr"), 74), "gain": (tr("Prompt je 100 MiB"), 112),
                   "phases": (tr("Laden · Prompt · Antwort s"), 168), "state": (tr("Status"), 54)}
        self.table_columns = list(columns)
        self.ub_columns = ("vram_more", "gain")  # Nur beim Micro-Batch: was jeder Schritt an VRAM kostet und beim Einlesen bringt.
        table = ttk.Frame(page)
        table.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        table.rowconfigure(1, weight=1)
        self.pick_var = tk.StringVar()
        self.table = ttk.Treeview(table, columns=list(columns), show="headings", selectmode="browse", height=14)
        for key, (title, width) in columns.items():
            self.table.heading(key, text=title)
            self.table.column(key, width=width, anchor="center", stretch=False)
        self.table.grid(row=1, column=0, sticky="ns")
        self.table.bind("<<TreeviewSelect>>", lambda _: self._on_table_pick())
        self.table.tag_configure("best", font=("Segoe UI", 9, "bold"))
        ttk.Label(table, textvariable=self.pick_var, wraplength=440, justify="left").grid(row=2, column=0, sticky="w", pady=(6, 0))
        self.redo_button = ttk.Button(table, text=tr("Ab hier neu messen"), style="Big.TButton", command=self.redo_from_shown)
        self.redo_button.grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.redo_button.grid_remove()
        self.params = ttk.Frame(table)
        self.params.grid(row=4, column=0, sticky="w", pady=(14, 0))
        self.params.grid_remove()
        # Eigener Micro-Batch: ein Wert zwischen den gemessenen, etwa 640 oder 768, wird nachgemessen und reiht sich in die Tabelle ein.
        self.ub_custom = row = ttk.Frame(table)
        row.grid(row=5, column=0, sticky="w", pady=(10, 0))
        ttk.Label(row, text=tr("Eigenen Wert messen:")).pack(side="left")
        self.ub_custom_var = tk.StringVar()
        entry = ttk.Entry(row, textvariable=self.ub_custom_var, width=7, font=("Segoe UI", 10))
        entry.pack(side="left", padx=(6, 6))
        entry.bind("<Return>", lambda _: self.measure_custom_ub())
        ttk.Button(row, text=tr("Messen"), command=self.measure_custom_ub).pack(side="left")
        self.ub_custom_hint = tr("am besten ein Vielfaches von 64, etwa 640 oder 768")
        self.ub_custom_note = tk.StringVar(value=self.ub_custom_hint)
        ttk.Label(row, textvariable=self.ub_custom_note, style="Hint.TLabel", wraplength=260, justify="left").pack(side="left", padx=(8, 0))
        row.grid_remove()
        # Trefferquote des Experten-Caches, nur im MoE-Schritt.
        self.cache_note_var = tk.StringVar()
        self.cache_note = ttk.Label(table, textvariable=self.cache_note_var, wraplength=440, justify="left")
        self.cache_note.grid(row=6, column=0, sticky="w", pady=(10, 0))
        self.cache_note.grid_remove()
        self._ensure_canvas()

    def _build_gate_page(self):
        self.gate_page = page = ttk.Frame(self.body)
        self.gate_warning = warning = tk.Label(page, background=PANEL_BACKGROUND, justify="left", anchor="w", wraplength=640, padx=12, pady=10, font=("Segoe UI", 10),
                                               text=tr("Achtung: Die folgenden Einstellungen können die Antworten verändern. Ein kleinerer KV-Cache-Typ speichert den "
                                "Kontext ungenauer, belegt dafür aber weniger VRAM. Den frei gewordenen VRAM kannst du für mehr Kontext nutzen, oder mehr "
                                "vom Modell passt auf die Grafikkarte, was schneller ist. Der Schritt KV-Qualität zeigt, wie stark sich die Typen bei "
                                "diesem Modell auswirken und wie viel VRAM du sparst. Die Schritte für K und V messen danach nur das Tempo."))
        warning.pack(fill="x")
        ttk.Label(page, text=tr("Was soll gemessen werden?"), style="Head.TLabel").pack(anchor="w", pady=(12, 4))
        self.gate_vars = {}
        for key, text in (("kvq", tr("KV-Qualität: Wie stark verändern q8_0 und q4_0 die Antworten? (empfohlen, dauert etwa 10 bis 25 Minuten)")),
                          ("ctk", tr("-ctk: Tempo mit KV-Cache-Typ K")), ("ctv", tr("-ctv: Tempo mit KV-Cache-Typ V"))):
            self.gate_vars[key] = tk.BooleanVar(value=True)
            ttk.Checkbutton(page, text=text, variable=self.gate_vars[key]).pack(anchor="w", pady=2)
            if key == "kvq":  # Gehört zur KV-Qualität, deshalb eingerückt direkt darunter.
                self.kvq_q4_var = tk.BooleanVar(value=True)
                ttk.Checkbutton(page, text=tr("Auch q4_0 prüfen (drei Durchgänge mehr)"),
                                variable=self.kvq_q4_var).pack(anchor="w", padx=(22, 0), pady=2)
        row = ttk.Frame(page)
        row.pack(anchor="w", pady=(12, 0))
        ttk.Button(row, text=tr("Ausgewählte messen"), style="Big.TButton", command=self._gate_measure).pack(side="left")
        ttk.Button(row, text=tr("Überspringen"), style="Big.TButton", command=self._gate_skip).pack(side="left", padx=(6, 0))

    def _build_kvq_page(self):
        """Seite des Schritts KV-Qualität: Erklärung, Tabelle mit Bewertung, Empfehlung und wie man die Zahlen liest."""
        self.kvq_page = page = ttk.Frame(self.body)
        page.columnconfigure(0, weight=1)
        self.kvq_wrapped = []
        intro = tk.Label(page, background=PANEL_BACKGROUND, justify="left", anchor="w", wraplength=900, padx=12, pady=10, font=("Segoe UI", 10), text=tr(
            "Warum ein kleinerer KV-Cache? Im KV-Cache liegt der Kontext, und er belegt VRAM. Mit q8_0 braucht er etwa halb so viel Platz wie mit f16, "
            "mit q4_0 etwa ein Viertel. Am Tempo selbst ändert das kaum etwas, das zeigen auch die Schritte für K und V. Der Gewinn ist der frei "
            "gewordene VRAM: Du kannst einen größeren Kontext einstellen, oder mehr vom Modell passt auf die Grafikkarte. Bei MoE-Modellen sind das "
            "zusätzliche Experten, und dann antwortet das Modell oft deutlich schneller.\n\n"
            "So funktioniert der Test: Das Modell liest einen festen Text mit {chunks} Abschnitten zu je {context} Tokens. Er stammt aus der Anleitung "
            "und dem Code dieses Programms, enthält also Deutsch, Englisch und Python. Im ersten Durchgang stehen K und V auf f16, das ist die volle "
            "Genauigkeit. Dabei wird für jedes Token festgehalten, wie wahrscheinlich das Modell jedes mögliche nächste Token findet. Danach liest es "
            "denselben Text mit den anderen Cache-Typen, und die Wahrscheinlichkeiten werden mit dem ersten Durchgang verglichen.\n\n"
            "Das Ergebnis ist die KL-Divergenz: 0 heißt identisch, größere Werte bedeuten mehr Abweichung. Als Maßstab dient bf16. Es quantisiert nicht, "
            "sondern rundet nur etwas gröber als f16. Weicht ein Typ nicht stärker ab als bf16, verändert er die Antworten nicht mehr als gewöhnliches "
            "Rechenrauschen.",
            chunks=llama_kvq.CHUNKS, context=llama_plot.format_number(llama_kvq.CONTEXT, 0)))
        intro.grid(row=0, column=0, sticky="ew")
        self.kvq_wrapped.append(intro)
        columns = {"variant": (tr("K / V"), 130), "kv": (tr("KV-Cache MiB"), 100), "saved": (tr("spart MiB"), 80), "kld": (tr("KL-Divergenz"), 110),
                   "kld99": (tr("99 % darunter"), 100), "top": (tr("gleiches Top-Token"), 130), "verdict": (tr("Bewertung"), 150), "time": (tr("Dauer s"), 70)}
        frame = ttk.Frame(page)
        frame.grid(row=1, column=0, sticky="w", pady=(10, 0))
        self.kvq_table = ttk.Treeview(frame, columns=list(columns), show="headings", selectmode="none", height=9)
        for key, (title, width) in columns.items():
            self.kvq_table.heading(key, text=title)
            self.kvq_table.column(key, width=width, anchor="center", stretch=False)
        self.kvq_table.pack(side="left", anchor="n")
        for name, (_text, color, _long) in KVQ_LEVELS.items():
            self.kvq_table.tag_configure(name, foreground=color)
        # Die Stufen stehen neben der Tabelle, in derselben Farbe wie dort. Darunter wäre die Seite für kleinere Bildschirme zu hoch.
        legend = ttk.Frame(frame)
        legend.pack(side="left", anchor="n", padx=(14, 0))
        ttk.Label(legend, text=tr("Bewertung"), style="Head.TLabel").pack(anchor="w")
        for text, color, long in KVQ_LEVELS.values():
            ttk.Label(legend, text=text, foreground=color, font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(4, 0))
            ttk.Label(legend, text=long, wraplength=300, justify="left").pack(anchor="w")
        self.kvq_table.tag_configure("best", font=("Segoe UI", 9, "bold"))
        self.kvq_result_var = tk.StringVar()
        result = ttk.Label(page, textvariable=self.kvq_result_var, justify="left", font=("Segoe UI", 10, "bold"), wraplength=900)
        result.grid(row=2, column=0, sticky="w", pady=(10, 0))
        self.kvq_wrapped.append(result)
        how = ttk.Label(page, justify="left", wraplength=900, text=tr(
            "So liest du die Tabelle:\n"
            "•  KL-Divergenz: die durchschnittliche Abweichung über alle Tokens. Vergleiche sie nur innerhalb eines Modells.\n"
            "•  99 % darunter: Bei 99 von 100 Tokens ist die Abweichung kleiner. Der Wert zeigt seltene, aber große Ausreißer.\n"
            "•  gleiches Top-Token: Wie oft das wahrscheinlichste nächste Token dasselbe bleibt wie mit f16. Auch bf16 kommt nicht auf 100 %. "
            "Meist sind das Stellen, an denen zwei Wörter fast gleich wahrscheinlich sind.\n"
            "•  KV-Cache und spart: geschätzt für die gewählte Kontextgröße.\n"
            "So nutzt du den gesparten VRAM: Stelle die gewählten Typen im Hauptfenster ein und starte „Modell optimieren“ noch einmal. Dann rechnen "
            "Kontextgröße und Experten-Verteilung mit dem kleineren Cache, und du siehst, wie viel schneller es wird oder wie viel mehr Kontext passt.\n"
            "Grenzen: Geprüft wird ein fester Text mit {context} Tokens. In viel längeren Gesprächen können sich kleine Fehler stärker aufsummieren. "
            "Deine eigenen Aufgaben ersetzt der Test nicht. Er zeigt aber verlässlich, ob ein Typ für dieses Modell grundsätzlich unbedenklich ist. "
            "Die Werte stehen auch in kv_qualitaet.txt im Ordner der Diagramme.",
            context=llama_plot.format_number(llama_kvq.CONTEXT, 0)))
        how.grid(row=3, column=0, sticky="w", pady=(10, 0))
        self.kvq_wrapped.append(how)

    def _build_finish(self, main):
        """Hinweis, Startbefehl und Profil unter dem fertigen Ergebnis."""
        self.finish = page = ttk.Frame(main)
        page.grid(row=3, column=0, sticky="ew")
        page.columnconfigure(0, weight=1)
        page.grid_remove()
        self.final_note = tk.StringVar()
        self.final_note_label = ttk.Label(page, textvariable=self.final_note, wraplength=650, justify="left")
        self.final_note_label.grid(row=0, column=0, sticky="w", pady=(6, 0))
        self.command_text = tk.Text(page, height=3, wrap="word", font=("Consolas", 9), state="disabled", background="#f4f4f4", relief="flat", padx=6, pady=4)
        self.command_text.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        row = ttk.Frame(page)
        row.grid(row=2, column=0, sticky="w", pady=(8, 0))
        ttk.Label(row, text=tr("Profilname")).pack(side="left", padx=(0, 6))
        self.profile_var = tk.StringVar(value=self.model.stem)
        ttk.Entry(row, textvariable=self.profile_var, width=46).pack(side="left")
        self.save_button = ttk.Button(row, text=tr("Als Profil speichern"), style="Big.TButton", command=self.save_profile)
        self.save_button.pack(side="left", padx=(8, 0))
        self.remeasure_button = ttk.Button(row, text=tr("Ergebnis neu messen"), style="Big.TButton", command=self.remeasure_final)
        self.remeasure_button.pack(side="left", padx=(8, 0))

    def _ensure_canvas(self):
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except ImportError:
            ttk.Label(self.plot, justify="left", text=tr("Für die Diagramme fehlt matplotlib: py -m pip install matplotlib\nDie Messwerte stehen trotzdem in der Tabelle.")).pack(anchor="nw")
            return
        self.figure = Figure(layout="constrained", dpi=96)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    # ---------- Schritte ----------

    def _new_step(self, key):
        title, flag, _ = TEXTS[key]
        if key == "ncmoe" and self.info.get("loop"):
            flag = "-ot"  # Loop-Modelle verteilen die Experten über -ot, erst die äußeren Schichten.
        return {"key": key, "title": title, "flag": flag, "quality": key in QUALITY_STEPS, "model": self.model.stem, "time": self.stamp, "points": [],
                "selected": None, "done": False, "skipped": False, "image": str(self.folder / f"{len(self.steps) + 1:02d}_{key}.png")}

    def _refresh_list(self):
        for child in self.step_list.winfo_children():
            child.destroy()
        for step in self.steps:
            mark = "✓" if step["done"] and not step["skipped"] else "–" if step["skipped"] else "▸" if step is self.step else " "
            color = LIST_SELECTED if step is self.shown else LIST_BACKGROUND
            row = tk.Frame(self.step_list, background=color, padx=6, pady=3)
            row.pack(fill="x")
            title = tk.Label(row, text=f"{mark}  {step['title']}", background=color, anchor="w", font=("Segoe UI", 10, "bold"), foreground="#b35900" if step["quality"] else "#1a1a1a")
            title.pack(fill="x")
            meaning = tk.Label(row, text=MEANINGS[step["key"]], background=color, anchor="w", justify="left", wraplength=SIDE_WIDTH - 20, font=("Segoe UI", 8), foreground="#52514e")
            meaning.pack(fill="x")
            if step["points"] or step is self.step:  # Der aktuelle Schritt bleibt immer erreichbar, auch ohne Messwerte.
                for widget in (row, title, meaning):
                    widget.configure(cursor="hand2")
                    widget.bind("<Button-1>", lambda _event, target=step: self._open_step(target))

    def _open_step(self, step):
        """Wer nach einer Änderung zum Ergebnis zurückkehrt, bekommt es gleich neu gemessen."""
        if step is self.steps[-1] and step["done"] and self.final_changed and self.shown is not step and not self.running:
            self.remeasure_final()
        else:
            self._show(step)

    def _show_page(self, page):
        for candidate in (self.range_page, self.measure_page, self.gate_page, self.kvq_page):
            if candidate is page:
                candidate.grid(row=0, column=0, sticky="nsew")
            else:
                candidate.grid_remove()

    def _last_done(self, step):
        """Das Ergebnis ist fertig. Dann gibt es Befehl und Profil."""
        return step is self.steps[-1] and step["done"] and step["key"] == "result" and bool(step["points"])

    def _show(self, step):
        self.shown = step
        self._refresh_list()
        if self._last_done(step) and not self.running:
            self.finish.grid()
        else:
            self.finish.grid_remove()
        title, flag, text = TEXTS[step["key"]]
        self.head_var.set(f"{title}" + (f"   ({flag})" if flag else ""))
        self.explain_var.set(text)
        self.explain.configure(foreground="#b35900" if step["quality"] else "")
        self._update_nav()
        if self.range is None:
            self.explain_var.set(TEXTS["range"][2])
            self._show_page(self.range_page)
            return
        if step["key"] == "gate":
            self.head_var.set(tr("Parameter, die die Qualität beeinflussen können"))
            self.explain_var.set(tr("Dieser Teil ist freiwillig."))
            self._show_page(self.gate_page)
            return
        if step["key"] == "kvq":
            self._show_page(self.kvq_page)
            self._fill_kvq(step)
            return
        if step["key"] == "result" and step.get("sweep", {}).get("baseline"):
            self.explain_var.set(tr("Gestrichelt: die Messung vom Anfang mit den Ausgangswerten. Durchgezogen: mit den gewählten Einstellungen. "
                                    "Wähle rechts die Kontextgröße, die du nutzen möchtest."))
        self._show_page(self.measure_page)
        self._fill_table(step)
        self._draw(step)
        self._show_params(step)

    def _show_params(self, step):
        """Vorher und gewählt für jeden gemessenen Parameter. Nur im fertigen Ergebnis, dort gilt die Auswahl."""
        for child in self.params.winfo_children():
            child.destroy()
        if not self._last_done(step):
            self.params.grid_remove()
            return
        self.params.grid()
        for column, title in enumerate((tr("Parameter"), tr("Vorher"), tr("Gewählt"))):
            ttk.Label(self.params, text=title, style="Head.TLabel").grid(row=0, column=column, sticky="w", padx=(0, 14), pady=(0, 4))
        rows = [("-c", "ctx_size")] + [(other["flag"], self._start_value(other["key"])) for other in self.steps
                                       if other["points"] and other["key"] not in ("context", "gate", "kvq", "result")]
        for number, (flag, name) in enumerate(rows, start=1):
            if name == "n_cpu_moe":  # Das Ergebnis kann auch -cmoe mit Cache sein, das steht in anderen Feldern.
                flag = tr("MoE-Experten")
                before = moe_values_text(self.start_values, self.info) or tr("Standard")
                chosen = moe_values_text(self.current, self.info) or tr("Standard")
            else:
                before = str(self.start_values.get(name, "")).strip() or tr("Standard")
                chosen = str(self.current.get(name, "")).strip() or tr("Standard")
            ttk.Label(self.params, text=flag, style="Flag.TLabel").grid(row=number, column=0, sticky="w", padx=(0, 14), pady=1)
            ttk.Label(self.params, text=before).grid(row=number, column=1, sticky="w", padx=(0, 14))
            ttk.Label(self.params, text=chosen, font=("Segoe UI", 9, "bold") if chosen != before else None).grid(row=number, column=2, sticky="w")

    def _update_nav(self):
        """Der Knopf rechts führt weiter oder, beim Blick auf einen anderen Schritt, zurück zum aktuellen."""
        step, button = self.step, self.next_button
        if step is None:
            return
        if self._can_redo():
            self.redo_button.grid()
        else:
            self.redo_button.grid_remove()
        # Eigene Micro-Batches nur im aktuellen Schritt: Später würde ein neuer Wert die Messungen danach entwerten.
        if step["key"] == "ub" and self.shown is step and step["done"] and not self.running and not self.aborted:
            self.ub_custom.grid()
        else:
            self.ub_custom.grid_remove()
        if self.shown is not step:
            button.pack(side="right")
            button.configure(text=tr("Zurück zum aktuellen Schritt"), state="normal")
            return
        if step is self.steps[-1] and step["done"]:
            button.pack_forget()
            return
        button.pack(side="right")
        if step["key"] == "kvq":  # Kein Wert zu wählen: Nach dem Lesen geht es zu den Tempo-Schritten.
            ready = step["done"] and not self.running and not self.aborted
            button.configure(text=tr("Weiter"), state="normal" if ready else "disabled")
            return
        waiting = step["key"] in CHOICE_STEPS and step["done"] and not self.running and not self.aborted
        best = best_point(step["key"], step["points"]) if waiting else None
        if best:
            button.configure(text=tr("Auswahl übernehmen und weiter"), state="normal")
        elif waiting and step["key"] != "context":
            button.configure(text=tr("Weiter ohne Änderung"), state="normal")
        else:
            button.configure(text=tr("Weiter"), state="disabled")

    def _fill_table(self, step):
        self.table.delete(*self.table.get_children())
        is_ub = step["key"] == "ub"
        self.table.configure(displaycolumns=[name for name in self.table_columns if is_ub or name not in self.ub_columns])
        gains = ub_gains(step["points"]) if is_ub else {}
        best = best_point(step["key"], step["points"])
        for index, point in enumerate(step["points"]):
            tags = ("best",) if point is best else ()
            star = "★ " if point is best else ""
            quality = self._kvq_verdict(step["key"], point.get("value"))
            more, gain = gains.get(str(point.get("value")), ("", ""))
            self.table.insert("", "end", iid=str(index), tags=tags, values=(
                star + str(point.get("label", point.get("value", ""))) + (f" · {quality}" if quality else ""),
                point.get("prompt_tps", ""), point.get("tps", ""), point.get("repeat_tps", ""),
                point.get("vram") or "", more, gain, phase_text(point.get("phases")), point.get("state", "")))
        selected = next((index for index, point in enumerate(step["points"]) if str(point.get("value")) == str(step["selected"])), None)
        if selected is not None:
            self.table.selection_set(str(selected))
        else:
            self.table.selection_remove(*self.table.selection())
        self.pick_var.set(self._pick_text(step, best))
        note = self._cache_text(step) if step["key"] == "ncmoe" else ""
        self.cache_note_var.set(note)
        if note:
            self.cache_note.grid()
        else:
            self.cache_note.grid_remove()

    def _pick_text(self, step, best):
        if not step["points"]:
            return ""
        lines = []
        if best:
            lines.append(tr("★ Empfehlung: {get}", get=best.get('label', best.get('value'))))
        if step["selected"] is not None:
            lines.append(tr("Gewählt: {label}", label=self._label(step, step['selected'])))
        if step["key"] != "gate" and step["done"] and not self.running:
            lines.append(tr("Zum Ändern eine Zeile anklicken."))
            later = self.steps[self.steps.index(step) + 1:]
            if any(other["points"] for other in later):
                lines.append(tr("Die späteren Schritte stammen noch vom vorherigen Wert. „Ab hier neu messen“ wiederholt sie."))
        return "\n".join(lines)

    @staticmethod
    def _label(step, value):
        return next((point.get("label", point.get("value")) for point in step["points"] if str(point.get("value")) == str(value)), value)

    def _draw(self, step):
        if not self.canvas:
            return
        self._draw_into(self.figure, step)
        self.canvas.draw_idle()

    @staticmethod
    def _draw_into(figure, step, compact=True):
        if step["key"] in SWEEP_STEPS:
            llama_plot.draw_sweep(figure, step["sweep"], compact=compact)
        else:
            llama_plot.draw_param(figure, step, compact=compact)

    def _settings(self, step, value):
        """Liefert (Einstellungen, Kontext, wiederholten Text messen) für einen Messpunkt."""
        settings = dict(self.current)
        key = step["key"]
        context = int(value) if key in SWEEP_STEPS else int(self.current["ctx_size"])
        if key == "context":
            settings.update(self._moe_settings(settings, context))
        elif key == "ncmoe":
            settings.update(self._moe_value_fields(value))
        elif key == "threads":
            settings["threads"] = "" if value == "auto" else str(value)
        elif key == "ub":
            settings["ubatch"] = str(value)
            if self._moe_needed():  # Alle Experten im RAM: So läuft kein Micro-Batch in den VRAM-Überlauf, und der Vergleich bleibt fair.
                settings.update(self._moe_value_fields(CPU_MOE))
            batch = settings.get("batch", "").strip()
            # llama.cpp kappt -ub auf -b, und -b steht ohne Angabe auf 2048. Ohne Anheben wäre 4096 nur eine zweite Messung von 2048.
            if (batch.isdigit() and int(batch) < int(value)) or (not batch and int(value) > 2048):
                settings["batch"] = str(value)
        elif key == "spec":
            settings["spec_type"] = str(value)
        elif key == "ctk":
            settings["cache_k"] = str(value)
        elif key == "ctv":
            settings["cache_v"] = str(value)
        return settings, context, key == "spec"

    def _moe_value_fields(self, value):
        """Felder für einen Messpunkt des MoE-Schritts: eine Zahl Schichten im RAM, -cmoe oder -cmoe mit Cache."""
        value = str(value)
        if value.startswith(CPU_MOE):
            cache = moe_cache_of(value)
            return {"ngl": "all", "cpu_moe": "1", "n_cpu_moe": "", "override_tensor": "", "moe_cache": str(cache) if cache else "", "op_offload": ""}
        return {**self.app.optimize_moe_fields(moe_count(value, 0)), "moe_cache": "", "op_offload": "aus" if moe_noop(value) else ""}

    def _ub_cpu_point(self):
        """Der gewählte Punkt des Micro-Batch-Schritts, wenn er mit allen Experten im RAM gemessen wurde. Als Punkt „alle“ für den MoE-Schritt."""
        ub = next((other for other in self.steps if other["key"] == "ub" and other["done"] and not other["skipped"]), None)
        point = next((p for p in ub["points"] if str(p.get("value")) == str(ub["selected"])), None) if ub else None
        if not point or point.get("state") != "OK" or point.get("settings", {}).get("cpu_moe") != "1":
            return None
        return {**point, "value": CPU_MOE, "label": moe_label(CPU_MOE), "reused": True}

    def _moe_needed(self):
        """Passt das MoE-Modell laut Schätzung nicht ganz in den VRAM? Dann müssen Experten in den RAM."""
        if not self.info.get("expert_layers"):
            return False
        suggestion = self.app.optimize_moe_suggestion(self.current, int(self.current["ctx_size"]), self.free)
        return bool(suggestion and suggestion["n_cpu_moe"] > 0)

    def _moe_more(self, step):
        """Markiert übergelaufene Punkte und liefert die nächsten Messpunkte des MoE-Schritts."""
        total = self.app.optimize_vram_total()
        mark_overflow(step["points"], total)
        # Kein Experten-Cache bei Loop-Modellen: Caveling 2 lief mit 1792 MiB Cache langsamer als ohne (13,2 statt 18,3 Token/s).
        cache_ok = self.app.optimize_single_gpu() and not self.info.get("loop")
        return moe_next(step["points"], self.info["expert_layers"], moe_layer_sizes(self.info), total, cache_ok, moe_outer_count(self.info))

    def _moe_settings(self, settings, context):
        """Ohne eigene MoE-Felder bekommt jede Kontextgröße die passende Verteilung, sonst würde --fit das Modell ausbremsen."""
        if not self.info.get("expert_layers") or any(settings.get(key, "").strip() for key in MOE_FIELDS):
            return {}
        suggestion = self.app.optimize_moe_suggestion(settings, context, self.free)
        return self.app.optimize_moe_fields(suggestion["n_cpu_moe"]) if suggestion else {}

    def _plan(self, step):
        key = step["key"]
        if key == "context":
            return range_contexts(*self.range, self.app.optimize_limit(self.current), getattr(self, "range_count", RANGE_POINTS))
        if key == "ncmoe":
            # Die Messreihe richtet sich nach Modell, Kontext und freiem VRAM, nicht nach dem bisherigen Wert. Der lag oft schon im Überlauf.
            layers = self.info["expert_layers"]
            suggestion = self.app.optimize_moe_suggestion(self.current, int(self.current["ctx_size"]), self.free)
            estimate = suggestion["n_cpu_moe"] if suggestion else layers // 2
            return moe_start(estimate, layers, self.app.optimize_vram_total())
        if key == "threads":
            return thread_plan(self.app.optimize_cores(), self.current.get("threads", "").strip())
        if key == "ub":
            return with_current(UB_VALUES, self.current.get("ubatch", "").strip() or "512")
        if key == "spec":
            if self.app.optimize_mtp_head(self.current):  # Mit einem MTP-Kopf als Draft-Modell geht nur draft-mtp, allein oder mit N-Gram.
                return ["none", *SPEC_MTP_VALUES, "draft-mtp,ngram-simple"]
            values = list(SPEC_VALUES) + (list(SPEC_MTP_VALUES) if self.info.get("mtp_layers") else [])
            return with_current(values, self.current.get("spec_type", "").strip() or "none")
        if key == "ctk":
            return with_current(KV_VALUES, self.current.get("cache_k", "").strip() or "f16")
        if key == "ctv":
            return with_current(KV_VALUES, self.current.get("cache_v", "").strip() or "f16")
        if key == "result":
            # Dieselben Kontexte wie am Anfang, damit sich jede Größe direkt vergleichen lässt.
            chosen = int(self.current["ctx_size"])
            planned = {point["requested"] for point in self.steps[0]["points"]} | {chosen}
            limit = self.app.optimize_limit(self.current)  # Kleinere KV-Typen verschieben die VRAM-Grenze, dort knickt das Tempo meist ab.
            low, high = self.range
            if limit and low < limit < high and all(max(limit, value) > min(limit, value) * RANGE_MIN_STEP for value in planned):
                planned.add(limit)
            return sorted(planned)
        raise ValueError(key)

    def _start_value(self, key):
        return {"ncmoe": "n_cpu_moe", "threads": "threads", "ub": "ubatch", "spec": "spec_type", "ctk": "cache_k", "ctv": "cache_v"}.get(key)

    def _begin(self, step):
        self.step = step
        if self.range is None:
            self.status_var.set(tr("Wähle den Bereich und starte die Messung."))
            self._show(step)
            return
        if step["key"] == "gate":
            self.status_var.set(tr("Wähle, was gemessen werden soll, oder überspringe den Schritt."))
            self._show(step)
            return
        if step["key"] == "kvq":
            self._kvq_start(step)
            return
        if step["key"] == "threads" and not self.threads_var.get():
            step.update(done=True, skipped=True)
            self.app._log_app(tr("Optimieren: -t übersprungen, der Schritt ist abgewählt."))
            self._go_on(step)
            return
        if step["key"] == "threads" and not self._cpu_share():
            # Liegt alles im VRAM, rechnet die CPU nicht mit. Dann ändern Threads nichts am Tempo.
            step.update(done=True, skipped=True)
            self.app._log_app(tr("Optimieren: -t übersprungen, das Modell rechnet ganz auf der Grafikkarte."))
            self._go_on(step)
            return
        if step["key"] in SWEEP_STEPS:
            step["sweep"] = {"time": self.stamp, "model": self.model.stem, "settings": self.app.optimize_describe(self.current), "fit_limit": self.app.optimize_limit(self.current),
                             "free": self.free, "contexts": [], "points": step["points"], "complete": False, "image": step["image"]}
            if step["key"] == "result":
                step["sweep"]["baseline"] = self.steps[0]["points"]  # Dieselbe Liste: Nachgemessene Vergleichspunkte erscheinen sofort im Diagramm.
        values = self._plan(step)
        if step["key"] == "ncmoe":
            reused = self._ub_cpu_point()
            if reused:  # Dieselben Einstellungen wurden beim Micro-Batch schon gemessen.
                step["points"].append(reused)
                values = [value for value in values if value != CPU_MOE]
        self._measure(step, values)

    def _cpu_share(self):
        """Rechnet bei der gewählten Kontextgröße ein Teil des Modells auf der CPU? Experten im RAM oder ein Modell, das nicht ganz in den VRAM passt."""
        current = self.current
        if current.get("cpu_moe") or current.get("n_cpu_moe", "").strip() not in ("", "0") or current.get("override_tensor", "").strip():
            return True
        if current.get("ngl", "").strip() == "0":
            return True
        limit = self.app.optimize_limit(current)
        return limit is not None and int(current["ctx_size"]) > limit

    def _measure(self, step, values):
        jobs = []
        if step["key"] == "result":
            # Fehlt am Anfang eine Kontextgröße, etwa die neue VRAM-Grenze, wird sie mit den Ausgangswerten nachgemessen. Sonst gäbe es dort keinen Vergleich.
            base = self.steps[0]
            known = {point["requested"] for point in base["points"]}
            for value in values:
                if value not in known:
                    settings = dict(self.start_values)
                    settings.update(self._moe_settings(settings, value))
                    jobs.append((value, settings, value, False, base))
        for value in values:
            settings, context, repeat = self._settings(step, value)
            jobs.append((value, settings, context, repeat, step))
        if step["key"] in SWEEP_STEPS:
            step["sweep"]["contexts"] = sorted(set(step["sweep"]["contexts"]) | {job[0] for job in jobs if job[4] is step})
        self.running = True
        self.cancel = threading.Event()
        done = len(step["points"])
        self.measure_total = done + len(jobs)
        self.bar.configure(value=done, maximum=max(self.measure_total, 1))
        self.abort_button.configure(text=tr("Abbrechen"))
        self._show(step)
        threading.Thread(target=self._worker, args=(step, jobs, done, self.cancel), daemon=True).start()

    def _worker(self, step, jobs, done, cancel):
        for index, (value, settings, context, repeat, target) in enumerate(jobs):
            if cancel.is_set():
                break
            started = time.perf_counter()
            position = done + index + 1

            def announce(phase, shown=tr(value) if isinstance(value, str) else value, at=position):
                self.app.events.put(lambda: self._on_phase(target, shown, at, phase))

            point = self.app._measure_context(self.exe, self.model, settings, context, cancel, announce, repeat)
            if cancel.is_set():
                break
            point["value"] = str(value)
            point["label"] = (llama_plot.compact_tokens(int(value)) if target["key"] in SWEEP_STEPS else moe_label(value) if target["key"] == "ncmoe"
                              else tr(str(value)))
            point["settings"] = {key: settings.get(key, "") for key in ("ngl", "cpu_moe", "n_cpu_moe", "override_tensor", "moe_cache", "op_offload", "threads",
                                                                         "ubatch", "batch", "spec_type", "cache_k", "cache_v")}
            point["seconds"] = round(time.perf_counter() - started, 1)
            self.app.events.put(lambda p=point, at=position, into=target: self._on_point(into, p, at))
        self.app.events.put(lambda: self._on_measured(step, cancel.is_set()))

    def _alive(self):
        return not self.closed and self.winfo_exists()

    def _on_phase(self, step, value, at, phase):
        if not self._alive() or not self.running or self.cancel.is_set():
            return
        finished = [point["seconds"] for point in step["points"] if point.get("seconds")]
        remaining = ""
        if finished:
            minutes = sum(finished) / len(finished) * (self.measure_total - at + 1) / 60
            remaining = tr("   ·   noch etwa {value} Min. in diesem Schritt", value=max(1, round(minutes)))
        shown = llama_plot.compact_tokens(int(value)) if step["key"] in SWEEP_STEPS else value
        self.status_var.set(tr("{texts}, Punkt {at} von {measure_total}: {shown}, {phase}{remaining}", texts=TEXTS[step['key']][0], at=at, measure_total=self.measure_total, shown=shown, phase=phase, remaining=remaining))

    def _on_point(self, step, point, at):
        if not self._alive():
            return
        step["points"].append(point)
        if step["key"] in SWEEP_STEPS:  # Nachgemessene Punkte reihen sich nach der Größe ein, sonst springt die Linie im Diagramm.
            step["points"].sort(key=lambda item: item["requested"])
        elif step["key"] == "ncmoe":  # Die Grenze steht erst nach dem ersten Punkt fest, die Reihenfolge der Messung ist also zufällig.
            step["points"].sort(key=moe_sort_key)
        elif step["key"] == "ub":  # Eigene Werte reihen sich ein, damit der Zugewinn zum nächstkleineren Wert stimmt.
            step["points"].sort(key=lambda item: int(item["value"]))
        self.bar.configure(value=at)
        if point.get("error"):
            self.app._log_app(tr("Optimieren, {flag} {value}: {error}", flag=step['flag'], value=point['value'], error=point['error']))
        elif point.get("overflow") and point.get("vram_need"):
            self.app._log_app(tr("Optimieren, {flag} {value}: braucht etwa {need} MiB VRAM, frei sind {free}. Der Rest liegt im RAM und bremst.",
                                 flag=step['flag'], value=point.get('label', point['value']), need=llama_plot.format_number(point['vram_need'], 0),
                                 free=llama_plot.format_number(point['vram_free'], 0)))
        self._persist(step)
        if self.shown is step:
            self._fill_table(step)
            self._draw(step)

    def _persist(self, step):
        """Jeder Punkt wird sofort gesichert: Messwerte, Diagramm und bei Kontext-Schritten auch der Eintrag im Kontext-Test."""
        self.folder.mkdir(parents=True, exist_ok=True)
        if step["key"] in SWEEP_STEPS:
            step["sweep"]["complete"] = len(step["points"]) >= len(step["sweep"]["contexts"])
            self.app._store_sweep(step["sweep"])
        elif step["key"] == "kvq":
            self._save_kvq_text(step)
        else:
            self._save_image(step)
        self._save_report()

    def _save_image(self, step):
        try:
            llama_plot.save_param_png(step, step["image"])
        except ImportError:
            self.app._log_app(tr("Für das Diagramm fehlt matplotlib: py -m pip install matplotlib."))
        except (OSError, ValueError) as err:
            self.app._log_app(tr("Diagramm nicht gespeichert: {err}", err=err))

    def _save_report(self):
        report = {"model": self.model.stem, "time": self.stamp, "start": self.start_values, "current": self.current, "profile": self.saved_profile,
                  "steps": [{key: value for key, value in step.items() if key != "sweep"} for step in self.steps if step["points"] or step["done"]]}
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "ergebnis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as err:
            self.app._log_app(tr("Ergebnis nicht gespeichert: {err}", err=err))

    def _on_measured(self, step, cancelled):
        if self.closed:  # Erst jetzt ist der Testserver weg und sein VRAM frei.
            self.app.on_optimizer_closed()
            return
        self.running = False
        if cancelled and step is self.steps[-1] and self.final_backup:
            # Das letzte fertige Ergebnis bleibt, es passt nur nicht mehr zur Auswahl.
            self._forget_sweep(step)
            step.update(self.final_backup, done=True)
            if step.get("sweep"):
                self.app._store_sweep(step["sweep"])
            self.final_backup = None
            self.final_changed = True
            self.abort_button.configure(text=tr("Schließen"))
            self._update_final_note()
            self._show(step)
            self.status_var.set(tr("Neue Messung abgebrochen. Das Diagramm zeigt noch das vorherige Ergebnis."))
            return
        if cancelled:
            self.status_var.set(tr("Abgebrochen. Die fertigen Messpunkte und Diagramme bleiben gespeichert."))
            self.abort_button.configure(text=tr("Schließen"))
            self.aborted = True
            self._update_nav()
            return
        key = step["key"]
        if key == "ub":
            mark_overflow(step["points"], self.app.optimize_vram_total())
            more = ub_more(step["points"])
            if more:  # Schon der kleinste lief über: kleinere Micro-Batches.
                self._measure(step, more)
                return
        if key == "ncmoe":
            more = self._moe_more(step)
            if more:  # Nach dem ersten Punkt steht die Grenze fest, danach folgen -cmoe und der Cache.
                self._measure(step, more)
                return
            if "cache_check" not in step and self._cache_point(step):
                self._cache_start(step)
                return
        best = best_point(key, step["points"])
        step["done"] = True
        if key in CHOICE_STEPS:
            self._await_choice(step, best)
            return
        if best is None:
            self.status_var.set(tr("{texts}: Kein Messpunkt war erfolgreich, der bisherige Wert bleibt.", texts=TEXTS[key][0]))
            self.app._log_app(tr("Optimieren: {flag} ohne Ergebnis, der bisherige Wert bleibt.", flag=step['flag']))
        else:
            step["selected"] = best["value"]
            self.current.update({name: best["settings"].get(name, "") for name in self._fields(key)})
            self.app._log_app(tr("Optimieren: {flag} {value} gewählt.", flag=step['flag'], value=best['value']))
        self._persist(step)
        self._fill_table(step)
        self._go_on(step)

    @staticmethod
    def _fields(key):
        return {"ncmoe": ("ngl", "cpu_moe", "n_cpu_moe", "override_tensor", "moe_cache", "op_offload"), "threads": ("threads",), "ub": ("ubatch", "batch"), "spec": ("spec_type",), "ctk": ("cache_k",), "ctv": ("cache_v",)}.get(key, ())

    def _await_choice(self, step, best):
        """Bei den Kontextgrößen ist die Empfehlung vorgewählt. Bei KV-Typen bleibt der bisherige Wert, weil sie die Qualität berühren."""
        key = step["key"]
        keep = self.current.get(self._start_value(key) or "", "").strip() or "f16" if key in ("ctk", "ctv") else self.current.get("ctx_size", "") if key == "result" else None
        measured = {point["value"] for point in ok_points(step["points"])}
        if key == "ub":  # Ein eigener Wert ist gewählt, sobald er sauber gemessen ist. Sonst bleibt eine frühere Wahl, beim ersten Mal die Empfehlung.
            pending = step.pop("pending_pick", None)
            keep = pending if pending in measured else step.get("selected")
            if pending and pending not in measured:
                self.ub_custom_note.set(tr("{value} ließ sich nicht sauber messen, die bisherige Wahl bleibt.", value=pending))
            else:
                self.ub_custom_note.set(self.ub_custom_hint)
        if keep in measured:
            step["selected"] = keep
        else:
            step["selected"] = best["value"] if best else None
        self._fill_table(step)
        if self.shown is step:  # Die Linie „gewählt“ im Diagramm folgt der Auswahl, etwa nach einem eigenen Micro-Batch.
            self._draw(step)
        self._update_nav()
        if best is None:
            self.status_var.set(tr("Kein Messpunkt war erfolgreich. Prüfe das Server-Log und die Einstellungen."))
            if key == "context":
                self.abort_button.configure(text=tr("Schließen"))
            return
        if step is self.steps[-1]:
            self._finish_context(step)
            return
        self.status_var.set(tr("Fertig gemessen. Wähle in der Tabelle den gewünschten Wert und gehe weiter."))

    def _on_table_pick(self):
        """Eine Zeile wählt den Wert. Im aktuellen Schritt gilt er beim Weitergehen, in einem früheren sofort."""
        step = self.shown
        picked = self.table.selection()
        # Die Tabelle gehört zur Messseite. Steht gerade die KV-Qualität im Fenster, kommt die Auswahl von einem anderen Schritt.
        if not picked or step is None or step["key"] in ("gate", "kvq") or not step["done"]:
            return
        point = step["points"][int(picked[0])]
        if str(point.get("value")) == str(step["selected"]):
            return
        if self.running or (point.get("state") != "OK" and not point.get("overflow")):  # Während einer Messung stehen die Einstellungen der nächsten Punkte schon fest.
            self._fill_table(step)
            return
        step["selected"] = point["value"]
        if step is not self.step:
            self._apply_selection(step, point)
            self._persist(step)
            self.status_var.set(tr("{flag} ist jetzt {get}.", flag=step['flag'], get=point.get('label', point['value'])))
        elif step is self.steps[-1]:  # Nach dem letzten Kontext kommt nichts mehr, die Wahl gilt sofort.
            self._apply_choice(step)
            self._persist(step)
            self._update_command()
            self._update_final_note()
            self._show_params(step)
        self.pick_var.set(self._pick_text(step, best_point(step["key"], step["points"])))
        self._draw(step)

    def measure_custom_ub(self):
        """Misst einen selbst eingetragenen Micro-Batch nach. Er reiht sich in die Tabelle ein und ist danach gewählt."""
        step = self.step
        if step is None or step["key"] != "ub" or self.shown is not step or not step["done"] or self.running:
            return
        text = self.ub_custom_var.get().strip()
        if not text.isdigit() or not UB_MIN <= int(text) <= int(UB_VALUES[-1]) * 2:
            self.ub_custom_note.set(tr("Bitte eine ganze Zahl von {low} bis {high} eintragen.", low=UB_MIN, high=int(UB_VALUES[-1]) * 2))
            return
        value = str(int(text))
        if any(str(point.get("value")) == value for point in step["points"]):
            self.ub_custom_note.set(tr("{value} ist schon gemessen. Klicke die Zeile in der Tabelle an, um ihn zu wählen.", value=value))
            return
        hint = "" if int(value) % 64 == 0 else tr(" Kein Vielfaches von 64, das kann etwas Tempo kosten.")
        self.ub_custom_note.set(tr("{value} wird gemessen.", value=value) + hint)
        self.ub_custom_var.set("")
        step["pending_pick"] = value
        self.app._log_app(tr("Optimieren: -ub {value} wird nachgemessen.", value=value))
        self._measure(step, [value])

    def next_step(self):
        step = self.step
        if step is None:
            return
        if self.shown is not step:
            self._open_step(step)
            return
        if step["key"] == "kvq" and step["done"] and not self.running:
            self._go_on(step)
            return
        if self.running or step["key"] not in CHOICE_STEPS:
            return
        self._apply_choice(step)
        self._persist(step)
        self._go_on(step)

    def _can_redo(self):
        shown = self.shown
        return shown is not None and shown is not self.step and shown["done"] and shown["key"] not in ("gate", "result") and not self.running

    def redo_from_shown(self):
        """Misst alle Schritte nach dem gezeigten neu. Nötig, wenn eine Änderung den freien VRAM verschiebt und damit die späteren Empfehlungen."""
        if not self._can_redo():
            return
        step = self.shown
        index = self.steps.index(step)
        later = self.steps[index + 1:]
        seconds = sum(point.get("seconds") or 0 for other in later for point in other["points"])
        duration = tr("Beim letzten Mal dauerte das etwa {value} Min. ", value=max(1, round(seconds / 60))) if seconds else ""
        if not messagebox.askokcancel(tr("Ab hier neu messen"), tr("Alle Schritte nach diesem werden noch einmal gemessen, ihre bisherigen Werte und Diagramme fallen "
            "weg. {duration}Deine Wahl in den Schritten bis hier bleibt.", duration=duration), parent=self):
            return
        gate = next((other for other in later if other["key"] == "gate"), None)
        removed = []
        if gate:  # Der freiwillige Teil beginnt von vorn: Du entscheidest neu, was gemessen wird.
            removed = [other for other in later if other["quality"]]
            self.steps = [other for other in self.steps if other not in removed]
        for other in later:
            sweep = other.pop("sweep", None)
            if sweep in self.app._saved_sweeps():
                self.app._saved_sweeps().remove(sweep)
            try:
                Path(other["image"]).unlink(missing_ok=True)
            except OSError as err:
                self.app._log_app(tr("Altes Diagramm nicht gelöscht: {err}", err=err))
            other.update(points=[], selected=None, done=False, skipped=False)
            other.pop("cache_check", None)
        self.final_changed = False
        self.final_backup = None
        self.aborted = False
        self.abort_button.configure(text=tr("Abbrechen"))
        self.bar.configure(value=0)
        self.app._log_app(tr("Optimieren: Ab {flag} wird neu gemessen.", flag=step['flag']))
        self._save_report()
        self._begin(self.steps[index + 1])

    def _apply_selection(self, step, point):
        """Übernimmt einen nachträglich geänderten Wert. Das Ergebnis zeigt danach, dass er nicht mitgemessen wurde."""
        if step["key"] in CHOICE_STEPS:
            self._apply_choice(step)
        else:
            self.current.update({name: point["settings"].get(name, "") for name in self._fields(step["key"])})
            self.app._log_app(tr("Optimieren: {flag} {value} gewählt.", flag=step['flag'], value=point['value']))
        if self.steps[-1]["done"]:
            self.final_changed = True
            self._update_command()
            self._update_final_note()

    def _apply_choice(self, step):
        key = step["key"]
        point = next((p for p in step["points"] if p["value"] == step["selected"]), None)
        if point is None:
            return
        if key in SWEEP_STEPS:
            self.current["ctx_size"] = point["value"]
            if key == "result":  # Die Titel der Diagramme nennen den Unterschied bei dieser Größe.
                step["sweep"]["focus"] = point["ctx"]
            if key == "context":
                # Ein später gemessenes -ncmoe bleibt, auch wenn der Kontext nachträglich wechselt.
                if not any(other["key"] == "ncmoe" and other["done"] for other in self.steps):
                    self.current.update({name: point["settings"].get(name, "") for name in ("ngl", "n_cpu_moe", "override_tensor")})
                self.base_point = point
        elif key == "ub":  # Mit -ub kann auch -b angehoben worden sein, sonst kappt llama.cpp den Micro-Batch.
            self.current.update({name: point["settings"].get(name, "") for name in self._fields(key)})
        else:
            self.current[self._start_value(key)] = point["value"]
        self.app._log_app(tr("Optimieren: {flag} {value} gewählt.", flag=step['flag'], value=point['value']))

    # ---------- Trefferquote des Experten-Caches ----------

    @staticmethod
    def _cache_pair(step):
        """(-cmoe ohne Cache, schnellster -cmoe mit Cache) aus dem MoE-Schritt, jeweils None, wenn nicht sauber gemessen."""
        usable = [point for point in step["points"] if point.get("tps") and point.get("state") == "OK" and not point.get("overflow")]
        plain = next((point for point in usable if str(point["value"]) == CPU_MOE), None)
        cached = [point for point in usable if str(point["value"]).startswith(CPU_MOE) and moe_cache_of(point["value"])]
        return plain, max(cached, key=lambda point: point["tps"], default=None)

    def _cache_point(self, step):
        """Der Cache-Punkt, dessen Trefferquote sich zu messen lohnt: mindestens GAIN_MIN schneller als ohne Cache."""
        plain, cached = self._cache_pair(step)
        if plain and cached and cached["tps"] >= plain["tps"] * llama_moecache.GAIN_MIN:
            return cached
        return None

    def _cache_start(self, step):
        point = self._cache_point(step)
        settings, context, _ = self._settings(step, point["value"])
        self.running = True
        self.cancel = threading.Event()
        self.abort_button.configure(text=tr("Abbrechen"))
        self.status_var.set(tr("Experten-Cache: Trefferquote und größere Caches werden gemessen, etwa fünf bis acht Minuten."))
        self._show(step)
        threading.Thread(target=self._cache_worker, args=(step, point["value"], settings, context, self.cancel), daemon=True).start()

    def _cache_worker(self, step, value, settings, context, cancel):
        """Erst die Grundmessung mit der gewählten Cache-Größe und Aufzeichnung, daraus die Trefferquote für alle Größen. Danach bis zu
        zwei echte Messungen mit größerem Cache. Alle bei kleinem Kontext, damit größere Caches Platz haben. Am Ergebnis ändert das nichts,
        die Aufgaben sind kurz. Die Kontextwahl des Nutzers bleibt, sie gilt nur hier nicht."""
        mib = moe_cache_of(value)
        small = min(context, llama_moecache.SMALL_CONTEXT)
        result = {"value": str(value), "measured_mib": mib, "context": small, "runs": []}

        def say(text):
            self.app.events.put(lambda: self._alive() and self.running and self.status_var.set(text))

        def run(size, trace, label):
            fields = {**settings, "moe_cache": str(size)}
            return self.app._measure_context(self.exe, self.model, fields, small, cancel,
                                             lambda phase: say(tr("Experten-Cache {label}, {mib} MiB: {phase}", label=label, mib=size, phase=phase)), trace=trace)

        traces = []
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            trace = self.folder / f"experten_cache_{mib}.trace"
            traces.append(trace)
            point = run(mib, trace, tr("Grundmessung"))
            if cancel.is_set():
                raise InterruptedError
            if point.get("error") or not trace.is_file():
                result["error"] = point.get("error") or tr("llama.cpp hat keine Aufzeichnung geschrieben.")
                raise InterruptedError
            analysis = llama_moecache.analyze(trace, mib, lambda done, total: say(tr("Experten-Cache: Trefferquote wird gerechnet, Größe {done} von {total}",
                                                                                      done=done + 1, total=total)), cancel)
            if not analysis:
                raise InterruptedError
            result.update(analysis)
            result["runs"].append({"mib": mib, "tps": llama_moecache.warm_tps(point), "hit": analysis["measured_hit"]})
            if not (point.get("vram_need") and point.get("vram_free")):
                result["note"] = tr("Ohne genaue VRAM-Werte aus dem Log wurden keine größeren Caches gemessen.")
                raise InterruptedError
            room = point["vram_free"] - VRAM_MARGIN_MIB - point["vram_need"] - MOE_CACHE_EXACT_MARGIN_MIB
            largest = min((mib + room) // MOE_CACHE_STEP * MOE_CACHE_STEP, -(-analysis["full_mib"] // MOE_CACHE_STEP) * MOE_CACHE_STEP)
            sizes = llama_moecache.bigger_sizes(mib, largest, analysis["needed"].get("90"), MOE_CACHE_STEP)
            for number, size in enumerate(sizes, 1):
                trace = self.folder / f"experten_cache_{size}.trace"
                traces.append(trace)
                point = run(size, trace, tr("{number} von {total}", number=number, total=len(sizes)))
                if cancel.is_set():
                    raise InterruptedError
                entry = {"mib": size, "tps": llama_moecache.warm_tps(point)}
                if point.get("overflow"):
                    entry["overflow"] = True
                if point.get("error"):
                    entry["error"] = point["error"]
                elif trace.is_file():
                    say(tr("Experten-Cache: Trefferquote wird gerechnet"))
                    hit = llama_moecache.hit_rate(llama_moecache.read_trace(trace), size)
                    entry["hit"] = round(hit, 1) if hit is not None else None
                result["runs"].append(entry)
        except InterruptedError:
            pass
        except (OSError, ValueError) as err:
            result["error"] = str(err)[:300]
        finally:
            for trace in traces:  # Einige MB je Lauf, die Auswertung steht danach in experten_cache.txt.
                try:
                    trace.unlink(missing_ok=True)
                except OSError:
                    pass
        self.app.events.put(lambda: self._cache_done(step, result, cancel.is_set()))

    def _cache_done(self, step, result, cancelled):
        if cancelled or self.closed:
            self._on_measured(step, True)
            return
        step["cache_check"] = result
        if result.get("error"):
            self.app._log_app(tr("Optimieren: Trefferquote des Experten-Caches nicht gemessen. {error}", error=result["error"]))
        else:
            self._save_cache_text(result)
            self.app._log_app(tr("Optimieren: Experten-Cache mit {mib} MiB trifft {hit} %.", mib=result["measured_mib"], hit=result["measured_hit"]))
        self._on_measured(step, False)  # Jetzt ohne weitere Messung: Der beste Punkt wird gewählt, und es geht weiter.

    @staticmethod
    def _cache_gain(check):
        """(Lauf mit dem größten Zugewinn, Zugewinn als Anteil) gegenüber der Grundmessung, oder (None, None)."""
        runs = [run for run in check.get("runs", []) if run.get("tps") and not run.get("overflow") and not run.get("error")]
        if len(runs) < 2 or runs[0]["mib"] != check["measured_mib"]:
            return None, None
        best = max(runs[1:], key=lambda run: run["tps"])
        return best, best["tps"] / runs[0]["tps"] - 1

    def _cache_text(self, step):
        """Was Trefferquote und Messungen für den Cache bedeuten. Leer, solange es nichts zu sagen gibt."""
        check = step.get("cache_check")
        if check is None:
            plain, cached = self._cache_pair(step)
            if step["done"] and plain and cached:
                return tr("Der Experten-Cache war nicht deutlich schneller als ohne, seine Trefferquote wurde deshalb nicht gemessen.")
            return ""
        if check.get("error"):
            return tr("Trefferquote des Experten-Caches nicht gemessen: {error}", error=check["error"])
        number = lambda value: llama_plot.format_number(value, 0)
        hit, mib, full = check["measured_hit"], check["measured_mib"], check["full_mib"]
        need90, need95 = check["needed"].get("90"), check["needed"].get("95")
        lines = [tr("Experten-Cache: Mit {mib} MiB findet die Grafikkarte {hit} % der gebrauchten Experten schon im Cache.", mib=number(mib), hit=f"{hit:.0f}")]
        if hit < 90 and need90:
            lines.append(tr("Für 90 % bräuchte er etwa {need} MiB, für 95 % etwa {need95} MiB. Alle Experten zusammen sind {full} MiB groß.",
                            need=number(need90), need95=number(need95 or full), full=number(full)))
        runs = [run for run in check.get("runs", []) if run.get("tps")]
        if runs:
            measured = " · ".join(tr("{mib} MiB: {tps} Tok/s", mib=number(run["mib"]), tps=llama_plot.format_number(run["tps"], 1))
                                  + (tr(" ({hit} % Treffer)", hit=f"{run['hit']:.0f}") if run.get("hit") is not None else "") for run in runs)
            lines.append(tr("Gemessen bei {context} Kontext, damit größere Caches Platz haben, mit warmem Cache: {measured}",
                            context=llama_plot.compact_tokens(check["context"]), measured=measured))
        best, gain = self._cache_gain(check)
        if best is not None and gain < llama_moecache.MIN_GAIN:
            lines.append(tr("Ein größerer Cache bringt hier kaum Tempo, auch wenn er öfter trifft. Freien VRAM steckst du besser in Kontext oder Micro-Batch."))
        elif best is not None:
            lines.append(tr("Ein größerer Cache lohnt sich: Mit {mib} MiB war es {gain} % schneller. Den VRAM dafür bekommst du mit weniger "
                            "Kontext, q8_0 im KV-Cache oder einer kleineren Quantisierung.", mib=number(best["mib"]), gain=f"{100 * gain:.0f}"))
        elif hit >= llama_moecache.GOOD_HIT:
            lines.append(tr("Das reicht. Ein größerer Cache bringt kaum noch Tempo, freien VRAM steckst du besser in Kontext oder Micro-Batch."))
        elif hit <= llama_moecache.POOR_HIT:
            lines.append(tr("Bei so wenigen Treffern lädt der Cache fast ständig nach. Mehr bringt eine kleinere Quantisierung, dann passen mehr "
                            "Experten hinein. Oder du machst VRAM frei, etwa mit q8_0 im KV-Cache oder weniger Kontext."))
        else:
            lines.append(tr("Ein größerer Cache dürfte hier noch Tempo bringen, nachmessen ließ er sich mangels Platz nicht. VRAM dafür wird frei "
                            "mit weniger Kontext, q8_0 im KV-Cache oder einer kleineren Quantisierung."))
        if check.get("note"):
            lines.append(check["note"])
        lines.append(tr("Gemessen mit vier gemischten Aufgaben aus Code, Deutsch und Englisch, bei deiner eigenen Arbeit kann die Quote etwas "
                        "anders liegen. Alle Größen stehen in experten_cache.txt."))
        return "\n".join(lines)

    def _save_cache_text(self, check):
        number = lambda value: llama_plot.format_number(value, 0)
        lines = [tr("Experten-Cache (--moe-cache-mib) für {model}", model=self.model.stem), "",
                 tr("Trefferquote: wie oft die Grafikkarte einen gebrauchten Experten schon im Cache findet. Gerechnet aus der Aufzeichnung der "
                    "Grundmessung mit {mib} MiB, {tokens} erzeugte Tokens. Das erste knappe Drittel zählt nicht, da füllt sich der Cache erst.",
                    mib=number(check["measured_mib"]), tokens=number(check["tokens"])), "",
                 f"{tr('Cache MiB'):>10}  {tr('Treffer'):>8}"]
        for point in check["points"]:
            mark = "  " + tr("Grundmessung") if point["mib"] == check["measured_mib"] else "  " + tr("alle Experten") if point["mib"] == check["full_mib"] else ""
            lines.append(f"{point['mib']:>10}  {point['hit']:>7.1f} %{mark}")
        lines += ["", tr("Für 90 %: etwa {need90} MiB. Für 95 %: etwa {need95} MiB.",
                         need90=number(check["needed"]["90"]) if check["needed"].get("90") else "-",
                         need95=number(check["needed"]["95"]) if check["needed"].get("95") else "-")]
        if check.get("runs"):
            lines += ["", tr("Echte Messungen bei {context} Kontext, Tempo mit warmem Cache:", context=llama_plot.compact_tokens(check["context"])),
                      f"{tr('Cache MiB'):>10}  {tr('Tok/s'):>7}  {tr('Treffer'):>8}"]
            for run in check["runs"]:
                tps = f"{run['tps']:>7.1f}" if run.get("tps") else f"{'-':>7}"
                hit = f"{run['hit']:>7.1f} %" if run.get("hit") is not None else f"{'-':>8}"
                extra = "  " + tr("VRAM übergelaufen") if run.get("overflow") else "  " + run["error"] if run.get("error") else ""
                lines.append(f"{run['mib']:>10}  {tps}  {hit}{extra}")
        try:
            (self.folder / "experten_cache.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as err:
            self.app._log_app(tr("Ergebnis nicht gespeichert: {err}", err=err))

    def _go_on(self, step):
        index = self.steps.index(step)
        self._begin(self.steps[index + 1])

    def _gate_measure(self):
        chosen = [key for key in QUALITY_STEPS if self.gate_vars[key].get()]
        if not chosen:
            self._gate_skip()
            return
        gate = self.step
        gate["done"] = True
        position = self.steps.index(gate) + 1
        for offset, key in enumerate(chosen):
            step = self._new_step(key)
            if key == "kvq":
                step["with_q4"] = self.kvq_q4_var.get()
            step["image"] = str(self.folder / f"{position + offset + 1:02d}_{key}.png")
            self.steps.insert(position + offset, step)
        self.steps[-1]["image"] = str(self.folder / f"{len(self.steps):02d}_result.png")
        self._go_on(gate)

    def _gate_skip(self):
        gate = self.step
        gate["done"] = gate["skipped"] = True
        self._go_on(gate)

    # ---------- KV-Qualität ----------

    def _kvq_skip(self, step, text):
        step.update(done=True, skipped=True, error=text)
        self.app._log_app(tr("Optimieren: KV-Qualität übersprungen. {text}", text=text))
        self.status_var.set(text)
        self._persist(step)
        self._show(step)
        self._update_nav()

    def _kvq_start(self, step):
        """Startet die Läufe mit llama-perplexity: erst die Referenz f16/f16, dann jeden anderen Typ gegen sie."""
        exe = llama_kvq.perplexity_exe(self.exe)
        if exe is None:
            self._kvq_skip(step, tr("Im llama.cpp-Ordner fehlt llama-perplexity.exe. Ein vollständiges Paket über „Aktualisieren…“ bringt es mit."))
            return
        temp = Path(tempfile.gettempdir())
        short = llama_kvq.disk_problem(temp, self.info.get("vocab"))
        if short:
            need, free = short
            self._kvq_skip(step, tr("Auf dem Laufwerk von {folder} ist zu wenig Platz für die Vergleichsdatei. Nötig sind etwa {need} GB, frei sind {free} GB.",
                                    folder=temp, need=llama_plot.format_number(need / 1024 ** 3, 1), free=llama_plot.format_number(free / 1024 ** 3, 1)))
            return
        plan = llama_kvq.variants(step.get("with_q4", True))
        kv = {pair: self.app.optimize_kv_mib({**self.current, "cache_k": pair[0], "cache_v": pair[1]}) for pair in plan}
        base_args = self.app.optimize_kvq_args(exe, self.model, self.current)
        fit_off = any(str(self.current.get(key, "")).strip() for key in llama_kvq.PLACEMENT_KEYS)
        text = llama_kvq.write_text(Path(__file__).resolve().parent)
        base_file = temp / "noprobllama_kv_referenz.bin"
        step.update(points=[], done=False, skipped=False, error="")
        self.running = True
        self.cancel = threading.Event()
        self.measure_total = len(plan)
        self.bar.configure(value=0, maximum=len(plan))
        self.abort_button.configure(text=tr("Abbrechen"))
        self._show(step)
        self.app._log_app(tr("Optimieren: KV-Qualität, {count} Durchgänge mit llama-perplexity bei {context} Tokens Kontext.",
                             count=len(plan), context=llama_plot.format_number(llama_kvq.CONTEXT, 0)))
        threading.Thread(target=self._kvq_worker, args=(step, plan, kv, base_args, text, base_file, fit_off, self.cancel), daemon=True).start()

    def _kvq_set_proc(self, process):
        self.kvq_proc = process

    def _kvq_worker(self, step, plan, kv, base_args, text, base_file, fit_off, cancel):
        error = ""
        try:
            for index, (cache_k, cache_v) in enumerate(plan):
                if cancel.is_set():
                    break
                self.app.events.put(lambda at=index + 1, k=cache_k, v=cache_v: self._kvq_status(step, at, k, v))
                started = time.perf_counter()
                reference = index == 0
                outcome = llama_kvq.run(llama_kvq.run_args(base_args, text, cache_k, cache_v, base_file, not reference, fit_off), cancel, self._kvq_set_proc)
                if outcome is None:
                    break
                output, code = outcome
                point = {"k": cache_k, "v": cache_v, "value": f"{cache_k}/{cache_v}", "kv_mib": kv.get((cache_k, cache_v)),
                         "seconds": llama_kvq.elapsed_since(started), **llama_kvq.parse(output)}
                if reference:
                    point["kld"] = 0.0
                    if code != 0 or point.get("ppl") is None:
                        error = llama_kvq.error_line(output)
                        break
                elif point.get("kld") is None:
                    point["error"] = llama_kvq.error_line(output)
                self.app.events.put(lambda p=point, at=index + 1: self._kvq_point(step, p, at))
        except OSError as err:
            error = str(err)
        finally:
            try:
                base_file.unlink(missing_ok=True)  # Mehrere GB, nur für diesen Vergleich nötig.
            except OSError:
                pass
        self.app.events.put(lambda: self._kvq_done(step, cancel.is_set(), error))

    def _kvq_status(self, step, at, cache_k, cache_v):
        if not self._alive() or not self.running or self.cancel.is_set():
            return
        finished = [point["seconds"] for point in step["points"] if point.get("seconds")]
        remaining = ""
        if finished:
            minutes = sum(finished) / len(finished) * (self.measure_total - at + 1) / 60
            remaining = tr("   ·   noch etwa {value} Min. in diesem Schritt", value=max(1, round(minutes)))
        what = tr("Referenz") if at == 1 else tr("Vergleich")
        self.status_var.set(tr("KV-Qualität, Durchgang {at} von {total}: K {k} / V {v} ({what}){remaining}",
                               at=at, total=self.measure_total, k=cache_k, v=cache_v, what=what, remaining=remaining))

    def _kvq_point(self, step, point, at):
        if not self._alive():
            return
        step["points"].append(point)
        self.bar.configure(value=at)
        if point.get("error"):
            self.app._log_app(tr("Optimieren, KV-Qualität K {k} / V {v}: {error}", k=point["k"], v=point["v"], error=point["error"]))
        self._persist(step)
        if self.shown is step:
            self._fill_kvq(step)

    def _kvq_done(self, step, cancelled, error):
        if self.closed:
            self.app.on_optimizer_closed()
            return
        self.running = False
        if cancelled:
            self.status_var.set(tr("Abgebrochen. Die fertigen Messpunkte und Diagramme bleiben gespeichert."))
            self.abort_button.configure(text=tr("Schließen"))
            self.aborted = True
            self._update_nav()
            return
        step["done"] = True
        if error:
            step["error"] = tr("Der Durchgang mit f16 ist gescheitert: {error}", error=error)
            self.status_var.set(tr("KV-Qualität ohne Ergebnis. Der Grund steht unter der Tabelle. Du kannst trotzdem weitergehen."))
            self.app._log_app(tr("Optimieren: {error}", error=step["error"]))
        else:
            best = llama_kvq.recommend(step["points"], self._kvq_noise(step))
            self.status_var.set(tr("KV-Qualität gemessen. Sieh dir die Bewertung an und gehe dann weiter."))
            self.app._log_app(tr("Optimieren: KV-Qualität fertig. Sparsamster Typ ohne Qualitätsverlust: {best}.",
                                 best=f"K {best['k']} / V {best['v']}" if best else tr("keiner")))
        self._persist(step)
        if self.shown is step:
            self._fill_kvq(step)
        self._update_nav()

    def _kvq_step(self):
        return next((step for step in self.steps if step["key"] == "kvq" and step["points"]), None)

    @staticmethod
    def _kvq_noise(step):
        noise = next((point for point in step["points"] if (point["k"], point["v"]) == llama_kvq.NOISE), None)
        return noise.get("kld") if noise else None

    @staticmethod
    def _kvq_name(point):
        pair = (point["k"], point["v"])
        suffix = tr(" (Referenz)") if pair == llama_kvq.REFERENCE else tr(" (Rauschen)") if pair == llama_kvq.NOISE else ""
        return f"{point['k']} / {point['v']}{suffix}"

    def _kvq_verdict(self, key, value):
        """Kurze Bewertung aus dem Schritt KV-Qualität für eine Zeile der Tempo-Schritte K und V. Leer ohne passende Messung."""
        if key not in ("ctk", "ctv") or value is None:
            return ""
        step = self._kvq_step()
        if step is None:
            return ""
        if key == "ctk":
            pair = (str(value), self.current.get("cache_v", "").strip() or "f16")
        else:
            pair = (self.current.get("cache_k", "").strip() or "f16", str(value))
        if pair == llama_kvq.REFERENCE:
            return tr("Referenz")
        point = next((p for p in step["points"] if (p["k"], p["v"]) == pair), None)
        found = llama_kvq.level(point.get("kld"), self._kvq_noise(step)) if point else None
        return KVQ_LEVELS[found][0] if found else ""

    def _fill_kvq(self, step):
        table = self.kvq_table
        table.delete(*table.get_children())
        noise = self._kvq_noise(step)
        best = llama_kvq.recommend(step["points"], noise)
        reference = next((point for point in step["points"] if (point["k"], point["v"]) == llama_kvq.REFERENCE), None)
        full = reference.get("kv_mib") if reference else None
        for index, point in enumerate(step["points"]):
            pair = (point["k"], point["v"])
            found = None if pair == llama_kvq.REFERENCE else llama_kvq.level(point.get("kld"), noise)
            if point.get("error"):
                verdict = tr("Fehler")
            elif pair == llama_kvq.REFERENCE:
                verdict = tr("Referenz")
            elif pair == llama_kvq.NOISE:
                verdict = tr("Maßstab")
            else:
                verdict = KVQ_LEVELS[found][0] if found else ""
            kv = point.get("kv_mib")
            saved = full - kv if full is not None and kv is not None and pair != llama_kvq.REFERENCE else None
            tags = tuple(name for name in (found if pair not in (llama_kvq.REFERENCE, llama_kvq.NOISE) else None, "best" if point is best else None) if name)
            kld = point.get("kld")
            table.insert("", "end", iid=str(index), tags=tags, values=(
                ("★ " if point is best else "") + self._kvq_name(point),
                llama_plot.format_number(kv, 0) if kv is not None else "",
                llama_plot.format_number(saved, 0) if saved else "",
                "0" if pair == llama_kvq.REFERENCE else (f"{kld:.4f}" if kld is not None else ""),
                f"{point['kld_99']:.3f}" if point.get("kld_99") is not None else "",
                "100 %" if pair == llama_kvq.REFERENCE else (f"{point['same_top']:.1f} %" if point.get("same_top") is not None else ""),
                verdict, point.get("seconds", "")))
        self.kvq_result_var.set(self._kvq_summary(step, best, noise, full))

    def _kvq_summary(self, step, best, noise, full):
        if step.get("error"):
            return step["error"]
        if self.running and not step["done"]:
            return tr("Die Messung läuft. Jede Zeile erscheint, sobald ihr Durchgang fertig ist.")
        if not step["points"]:
            return ""
        if noise is None:
            return tr("Der Durchgang mit bf16 fehlt. Ohne diesen Maßstab ist die Bewertung unsicher.")
        context = llama_plot.format_number(int(self.current.get("ctx_size") or 0), 0)
        # Noch sparsamer mit geringer Abweichung: als zweite Möglichkeit, wenn der VRAM knapp ist.
        small = llama_kvq.recommend(step["points"], noise, ("noise", "small"))
        if best is not None and small is not None and small["kv_mib"] >= best["kv_mib"]:
            small = None
        lines = []
        if best is None:
            lines.append(tr("Jeder kleinere Typ weicht stärker ab als das Rauschen. Bleib bei f16, solange der VRAM reicht."))
        else:
            saved = full - best["kv_mib"] if full is not None and best.get("kv_mib") is not None else None
            text = tr("★ Empfehlung: K {k} / V {v}. Verändert die Antworten nicht stärker als Rundungsrauschen", k=best["k"], v=best["v"])
            text += tr(" und spart bei {context} Tokens Kontext etwa {saved} MiB VRAM.", context=context,
                       saved=llama_plot.format_number(saved, 0)) if saved else "."
            lines.append(text)
        if small is not None:
            saved = full - small["kv_mib"] if full is not None else None
            lines.append(tr("Noch sparsamer ist K {k} / V {v} mit etwa {saved} MiB Ersparnis. Die Abweichung ist etwas größer als das Rauschen, aber gering. "
                            "Das lohnt sich, wenn du den VRAM für mehr Kontext oder Experten brauchst.",
                            k=small["k"], v=small["v"], saved=llama_plot.format_number(saved or 0, 0)))
        lines.append(tr("Die Schritte für K und V messen gleich das Tempo. Erwarte dort keinen großen Unterschied: Schneller wird es erst, "
                        "wenn du den gesparten VRAM nutzt."))
        return "\n".join(lines)

    def _save_kvq_text(self, step):
        """Die Tabelle als Textdatei neben den Diagrammen, damit man später nachsehen kann."""
        noise = self._kvq_noise(step)
        lines = [tr("KV-Qualität für {model}, {time}", model=self.model.stem, time=self.stamp),
                 tr("KL-Divergenz gegenüber K f16 / V f16, {chunks} Abschnitte zu je {context} Tokens. bf16 ist der Maßstab für Rechenrauschen.",
                    chunks=llama_kvq.CHUNKS, context=llama_kvq.CONTEXT), ""]
        for point in step["points"]:
            pair = (point["k"], point["v"])
            found = None if pair in (llama_kvq.REFERENCE, llama_kvq.NOISE) else llama_kvq.level(point.get("kld"), noise)
            parts = [f"{self._kvq_name(point):<28}", f"KV {point.get('kv_mib') or 0:>7.0f} MiB"]
            if point.get("kld") is not None and pair != llama_kvq.REFERENCE:
                parts.append(f"KLD {point['kld']:.4f}")
            if point.get("kld_99") is not None:
                parts.append(f"99 % {point['kld_99']:.3f}")
            if point.get("same_top") is not None:
                parts.append(tr("Top-Token {value} %", value=f"{point['same_top']:.1f}"))
            if found:
                parts.append(KVQ_LEVELS[found][0])
            if point.get("error"):
                parts.append(point["error"])
            lines.append("   ".join(parts))
        if step.get("error"):
            lines += ["", step["error"]]
        try:
            (self.folder / "kv_qualitaet.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError as err:
            self.app._log_app(tr("Ergebnis nicht gespeichert: {err}", err=err))

    # ---------- Ergebnis ----------

    def remeasure_final(self):
        """Misst die aktuelle Auswahl neu. Nur das Ergebnis, die früheren Schritte bleiben, wie sie sind."""
        final = self.steps[-1]
        if self.running or not final["done"]:
            return
        self.final_backup = {"points": final["points"], "selected": final["selected"], "sweep": final["sweep"]}
        self._forget_sweep(final)
        final.update(points=[], selected=None, done=False)
        self.final_changed = False
        self.step = final
        self._begin(final)

    def _forget_sweep(self, step):
        """Nimmt eine überholte Kontextmessung aus dem Verlauf des Kontext-Tests."""
        sweep = step.get("sweep")
        saved = self.app._saved_sweeps()
        if sweep in saved:
            saved.remove(sweep)

    def _finish_context(self, step):
        """Im Ergebnis gilt die Auswahl sofort, es kommt kein Schritt mehr. Darunter stehen Befehl und Profil."""
        self.final_backup = None
        self.final_changed = False
        self._apply_choice(step)
        self._persist(step)
        self._update_command()
        self._update_final_note()
        self.status_var.set(tr("Fertig. Wähle rechts die Kontextgröße und speichere sie als Profil."))
        self.bar.configure(value=self.bar["maximum"])
        self.abort_button.configure(text=tr("Schließen"))
        self._show(step)

    def _context_note(self, step):
        """Vergleich bei der gewählten Kontextgröße, sofern sie auch am Anfang gemessen wurde."""
        result = next((point for point in ok_points(step["points"]) if point["value"] == step["selected"]), None)
        if result is None:
            return []
        base = next((point for point in ok_points(self.steps[0]["points"]) if point["ctx"] == result["ctx"]), None)
        size = llama_plot.compact_tokens(result["ctx"])
        if base is None:
            return [tr("Für {ctx} gibt es keine Messung mit den Ausgangswerten. Das Diagramm zeigt die Werte daneben.", ctx=size)]
        parts = [tr("Vergleich bei gleichem Kontext von {ctx}.", ctx=size),
                 tr("Antwort: {tps} → {tps2} Tok/s.", tps=llama_plot.format_number(base['tps']), tps2=llama_plot.format_number(result['tps']))]
        if base.get("prompt_tps") and result.get("prompt_tps"):
            parts.append(tr("Einlesen: {prompt_tps} → {prompt_tps2} Tok/s.", prompt_tps=llama_plot.format_number(base['prompt_tps'], 0),
                            prompt_tps2=llama_plot.format_number(result['prompt_tps'], 0)))
        return parts

    def _update_final_note(self):
        parts = self._context_note(self.steps[-1])
        if self.final_changed:
            parts.append(tr("Eine frühere Auswahl hat sich geändert, das Diagramm zeigt noch die vorherige. Drücke „Ergebnis neu messen“."))
        if any(step["quality"] and step["points"] for step in self.steps):
            parts.append(tr("Du hast Parameter gemessen, die die Qualität beeinflussen können. Das Tempo sagt darüber nichts aus."))
        changed = any((self.current.get(name, "").strip() or "f16") != (self.start_values.get(name, "").strip() or "f16") for name in ("cache_k", "cache_v"))
        if changed and self.info.get("experts"):
            # Die Experten wurden vor den KV-Schritten verteilt, also noch mit dem größeren Cache.
            parts.append(tr("Der KV-Cache-Typ hat sich geändert, die Verteilung der Experten stammt aber noch aus der Messung davor. Speichere das Profil "
                            "und starte damit „Modell optimieren“ noch einmal. Dann nutzt die Verteilung den gesparten VRAM, und das Modell wird oft schneller."))
        self.final_note.set("   ".join(parts))

    def _update_command(self):
        self.command_text.configure(state="normal")
        self.command_text.delete("1.0", "end")
        self.command_text.insert("1.0", self.app.optimize_command(self.exe, self.model, self.current))
        self.command_text.configure(state="disabled")

    def save_profile(self):
        name = self.profile_var.get().strip()
        if not name:
            messagebox.showinfo(tr("Profil"), tr("Bitte einen Profilnamen eintragen."), parent=self)
            return
        if self.app.profile_exists(name) and not messagebox.askokcancel(tr("Profil"), tr("Das Profil „{name}“ gibt es schon. Überschreiben?", name=name), parent=self):
            return
        self.app.save_optimized_profile(name, self.current, self.model)
        self.saved_profile = name
        self._save_report()
        self.status_var.set(tr("Als Profil „{name}“ gespeichert und ins Hauptfenster übernommen.", name=name))
        self.app._log_app(tr("Optimieren: Profil „{name}“ gespeichert.", name=name))

    # ---------- Ende ----------

    def open_folder(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        os.startfile(self.folder)

    def abort(self):
        if self.running:
            self.cancel.set()
            self.status_var.set(tr("Wird abgebrochen…"))
            for process in (self.app.sweep_proc, self.kvq_proc):
                if process and process.poll() is None:
                    process.terminate()
            return
        self.close()

    def close(self, force=False):
        if self.closed:
            return
        finished = self.steps[-1]["done"]
        if self.running and not force and not messagebox.askokcancel(tr("Modell optimieren"), tr("Die Messung läuft noch. Fertige Punkte und Diagramme bleiben gespeichert."), parent=self):
            return
        if finished and not self.saved_profile and not force and not messagebox.askokcancel(tr("Modell optimieren"), tr("Das Ergebnis ist noch nicht als Profil gespeichert. Trotzdem schließen?"), parent=self):
            return
        waiting = self.running
        if waiting:
            self.cancel.set()
            for process in (self.app.sweep_proc, self.kvq_proc):
                if process and process.poll() is None:
                    process.terminate()
        self.closed = True
        self._save_report()
        self.destroy()
        if not waiting:
            self.app.on_optimizer_closed()
