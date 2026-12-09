"""Loop-Modelle wie Inkling 2: Ein Teil der Schichten läuft pro Token mehrmals mit denselben Gewichten.

Reicht der VRAM nicht für alle Experten, sollen zuerst die Experten der äußeren, nur einmal gerechneten Schichten in den RAM.
-ncmoe zählt stur ab Schicht 0 und würde früh auch geloopte Schichten auslagern. Deshalb gibt es hier einen -ot-Ausdruck.
"""

import re

EXPERT_NAMES = ("ffn_gate_up_exps", "ffn_down_exps", "ffn_up_exps", "ffn_gate_exps")


def read_loop(value, blocks=None):
    """Loop-Angaben aus den Metadaten. value(suffix) liest einen Schlüssel der Architektur.
    Offizielles llama.cpp: loop.start/end/count. Unsloths eigenes Format: loop.core_start/core_end und num_loops.
    Nur num_loops ohne Bereich (Nanbeige 4.3): Das ganze Modell läuft mehrmals, llama.cpp zählt dann blocks × num_loops Schichten."""
    def number(suffix):
        found = value(suffix)
        return found if isinstance(found, int) and not isinstance(found, bool) else None

    start, end, passes = number("loop.start"), number("loop.end"), number("loop.count")
    layout = "mainline"
    if start is None:
        start, end, passes = number("loop.core_start"), number("loop.core_end"), number("num_loops")
        layout = "unsloth"
    if start is None and end is None and passes and blocks:
        start, end, layout = 0, blocks, "whole"
    if start is None or end is None or not passes or passes < 2 or end <= start:
        return None
    return {"start": start, "end": end, "passes": passes, "layout": layout}


def offload_order(info):
    """Reihenfolge, in der Expertenschichten in den RAM wandern: erst die äußeren, dann die geloopten."""
    layers = sorted(info.get("expert_by_layer") or range(info.get("expert_layers") or 0))
    loop = info.get("loop")
    if not loop:
        return layers
    inner = [layer for layer in layers if loop["start"] <= layer < loop["end"]]
    return [layer for layer in layers if layer not in inner] + inner


def pattern(layers):
    """-ot-Ausdruck, der die Experten dieser Schichten auf die CPU legt. Leer, wenn keine."""
    if not layers:
        return ""
    return r"blk\.(" + "|".join(str(layer) for layer in sorted(layers)) + r")\.ffn_.*_exps\.=CPU"


def offload(info, count):
    return pattern(offload_order(info)[:max(0, int(count))])


def offload_count(info, text):
    """Zahl der ausgelagerten Schichten, wenn text genau ein von hier erzeugter Ausdruck ist. Sonst None."""
    text = (text or "").strip()
    if not text:
        return 0
    order = offload_order(info)
    return next((count for count in range(1, len(order) + 1) if offload(info, count) == text), None)


def cpu_layers(text, layers):
    """Schichten, deren Experten laut -ot auf der CPU liegen. Andere Ziele wie CUDA0 zählen nicht."""
    found = set()
    for entry in (text or "").split(","):
        if "=" not in entry:
            continue
        expression, device = entry.rsplit("=", 1)
        if not device.strip().upper().startswith("CPU"):
            continue
        try:
            compiled = re.compile(expression.strip())
        except re.error:
            continue
        for layer in layers:
            if any(compiled.search(f"blk.{layer}.{name}.weight") for name in EXPERT_NAMES):
                found.add(layer)
    return found
