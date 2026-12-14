"""Experten-Cache: Wie oft findet die Grafikkarte die gebrauchten Experten schon in ihrem Cache?

Liegen die Experten eines MoE-Modells im RAM (-cmoe), hält --moe-cache-mib die zuletzt und oft gebrauchten davon im VRAM.
Ein Treffer rechnet sofort auf der Grafikkarte, ein Fehlgriff lädt den Experten erst über PCIe nach. Die Trefferquote sagt also,
ob ein größerer Cache noch Tempo bringt: Liegt sie schon bei 90 bis 95 %, kaum noch. Liegt sie bei 20 bis 30 %, lädt der Cache
fast ständig nach. Dann lohnt eher eine kleinere Quantisierung oder VRAM, der anderswo frei wird.

Gemessen wird mit einem einzigen Lauf: llama.cpp schreibt mit LLAMA_MOE_CACHE_TRACE auf, welche Experten jedes Token wählt.
Welche das sind, hängt nicht von der Cache-Größe ab. Die Aufzeichnung läuft danach durch eine Nachbildung der Cache-Logik, für
beliebig viele Cache-Größen. Das spart je Größe einen Serverstart.

Die Nachbildung (Trace lesen, Slots zählen, ClassLRU) stammt aus scripts/moe-cache-tune.py von llama.cpp (Stand b13007),
gekürzt um den CPU-Anteil, den NoProbLlama nicht nutzt. llama.cpp steht unter der MIT-Lizenz, Copyright (c) 2023-2026 The ggml
authors. Ändert llama.cpp seine Cache-Logik, weicht die Nachbildung davon ab.
"""

import math
import struct

MAX_BATCH = 32  # llama_moe_cache::impl::max_batch: Größere Batches lesen die Experten nicht aus dem Cache.
WARM_SHARE = 0.3  # Anfangs ist der Cache leer. Das erste knappe Drittel der erzeugten Tokens zählt deshalb nicht mit.
ROUND_MIB = 64
SIZE_SHARES = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TARGETS = (90, 95)
GOOD_HIT = 90  # Ab hier bringt ein größerer Cache kaum noch etwas.
POOR_HIT = 30  # Bis hier lädt der Cache fast ständig nach.
GAIN_MIN = 1.1  # So viel schneller muss -cmoe mit Cache sein als ohne, damit sich die Analyse lohnt.
TRACE_SECONDS = 15  # Antwortzeit je Aufgabe. Vier Aufgaben, zusammen etwa eine Minute.
SMALL_CONTEXT = 16384  # Kontext der Cache-Messungen: Der freie KV-Platz geht an größere Caches. Die Aufgaben brauchen kaum Kontext.
MIN_GAIN = 0.05  # Weniger Zugewinn beim Tempo gilt als „kaum“.
# Gemischt wie echte Arbeit: Jede Textsorte nutzt andere Experten, beim Wechsel muss der Cache umräumen.
TRACE_PROMPTS = (
    "Schreibe eine Python-Funktion, die eine CSV-Datei mit Messwerten einliest, Ausreißer erkennt und eine Zusammenfassung "
    "als JSON zurückgibt. Erkläre danach kurz jede Entscheidung.",
    "Erkläre einem interessierten Laien auf Deutsch, wie eine Wärmepumpe funktioniert, was der COP-Wert bedeutet und wann sich "
    "eine Wärmepumpe im Altbau lohnt.",
    "Write a short story in English about a lighthouse keeper who finds a message in a bottle that seems to be addressed to him.",
    "Refactor this JavaScript into modern async/await code and add error handling: function load(url, cb) { var x = new "
    "XMLHttpRequest(); x.open('GET', url); x.onload = function() { cb(null, JSON.parse(x.responseText)); }; x.send(); }",
)


class TraceError(ValueError):
    pass


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pad(x, n):
    return (x + n - 1) // n * n


class Group:
    """Schichten mit gleichem Expertenformat auf einer Grafikkarte. Sie teilen sich einen Cache."""


def read_trace(path):
    """Liest die Aufzeichnung: (Schichten, Experten je Token, Gruppen, Einträge). Ein abgeschnittenes Ende wird ignoriert,
    denn der Messserver wird hart beendet und kann den letzten Puffer nicht mehr schreiben."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"MCT1":
        raise TraceError("keine MoE-Cache-Aufzeichnung")
    pos = 4

    def take(fmt):
        nonlocal pos
        value = struct.unpack_from("<" + fmt, data, pos)
        pos += struct.calcsize("<" + fmt)
        return value

    try:
        n_layer, n_expert_used, n_group = take("3I")
        groups = []
        for _ in range(n_group):
            g = Group()
            _, g.n_expert, n_layers = take("3I")
            g.layers = list(take(f"{n_layers}I"))
            g.split, g.split_sum = take("2d")
            g.host_bytes, g.dev_host_bytes, g.alignment = take("3Q")
            (n_tensors,) = take("I")
            g.nb2 = list(take(f"{n_tensors}Q"))
            g.expert_bytes = sum(g.nb2)
            groups.append(g)
    except struct.error as err:
        raise TraceError("Aufzeichnung unvollständig") from err
    records = []
    while pos + 12 <= len(data):
        il, n_used, n_ids = struct.unpack_from("<3i", data, pos)
        if n_used <= 0 or n_ids < 0 or pos + 12 + 4 * n_ids > len(data):
            break
        pos += 12
        records.append((il, n_used, struct.unpack_from(f"<{n_ids}i", data, pos)))
        pos += 4 * n_ids
    return n_layer, n_expert_used, groups, records


def n_slots_of(g, size_mib, n_expert_used):
    """Wie viele Experten ein Cache dieser Größe fasst, wie llama.cpp es rechnet."""
    budget = int(float(size_mib * 1024 * 1024) * g.split / g.split_sum * float(g.host_bytes) / float(g.dev_host_bytes))

    def alloc(n):
        return sum(pad(nb2 * (n + 1), g.alignment) for nb2 in g.nb2)

    if alloc(0) > budget:
        return 0
    lo, hi = 0, len(g.layers) * g.n_expert
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if alloc(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo if lo >= n_expert_used else 0


def full_mib(trace):
    """Der kleinste Cache, in den alle Experten im RAM passen."""
    groups = trace[2]
    res = 0.0
    for g in groups:
        alloc = sum(pad(nb2 * (len(g.layers) * g.n_expert + 1), g.alignment) for nb2 in g.nb2)
        res = max(res, alloc / (g.split / g.split_sum * g.host_bytes / g.dev_host_bytes))
    return math.ceil(res / 2 ** 20) + 1


class ClassLRU:
    """moe_cache_lru aus llama.cpp, mit dessen float32-Rundung: je Häufigkeitsklasse eine LRU-Liste, verdrängt wird der älteste
    Eintrag gemessen an Alter/2^Klasse. Oft gebrauchte Experten bleiben so länger."""
    N_CLASS = 8
    CRF_HALF_LIFE = 128.0  # Tokens

    def __init__(self, layers, n_expert, n_slots):
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.slot_map = {il: [n_slots] * n_expert for il in layers}
        self.key_of = [-1] * n_slots
        self.prev = [s - 1 for s in range(n_slots)]
        self.next = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head = [0] + [-1] * (self.N_CLASS - 1)
        self.tail = [n_slots - 1] + [-1] * (self.N_CLASS - 1)
        self.list_of = [0] * n_slots
        self.crf = {}
        self.last_use = {}
        self.clock = {il: 0 for il in layers}
        self.seen = [0] * n_expert
        self.seen_gen = 0

    def move(self, s, c):
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        prev, nxt, head, tail = self.prev, self.next, self.head, self.tail
        if prev[s] >= 0:
            nxt[prev[s]] = nxt[s]
        else:
            head[frm] = nxt[s]
        if nxt[s] >= 0:
            prev[nxt[s]] = prev[s]
        else:
            tail[frm] = prev[s]
        prev[s] = tail[c]
        nxt[s] = -1
        if tail[c] >= 0:
            nxt[tail[c]] = s
        else:
            head[c] = s
        tail[c] = s
        self.list_of[s] = c

    def class_of(self, key):
        return min(self.N_CLASS - 1, int(f32(math.log2(self.crf[key]))))

    def decayed_crf(self, il, key):
        crf = self.crf.get(key, 0.0)
        if crf == 0.0:
            return 0.0
        x = f32(f32(-(self.clock[il] - self.last_use[key])) / self.CRF_HALF_LIFE)
        return f32(crf * f32(2.0 ** x))

    def use(self, il, key):
        self.crf[key] = f32(self.decayed_crf(il, key) + 1.0)
        self.last_use[key] = self.clock[il]

    def is_selected(self, il, key):
        return key >= 0 and key // self.n_expert == il and self.seen[key % self.n_expert] == self.seen_gen

    def victim(self, il):
        res, res_score = -1, -1.0
        for c in range(self.N_CLASS):
            s = self.head[c]
            while s >= 0 and self.is_selected(il, self.key_of[s]):
                s = self.next[s]
            if s < 0:
                continue
            key = self.key_of[s]
            if key < 0:
                return s
            score = math.ldexp(float(self.clock[key // self.n_expert] - self.last_use[key]), -c)
            if score > res_score:
                res, res_score = s, score
        if res < 0:
            raise RuntimeError("kein Platz im MoE-Cache")
        return res

    def plan(self, il, ids, n_used):
        """Ein Nachschlagen wie in llama.cpp. Liefert (Treffer, Fehlgriffe) unter den verschiedenen gewählten Experten."""
        self.seen_gen += 1
        seen, gen = self.seen, self.seen_gen
        uniq = []
        for e in ids:
            if seen[e] != gen:
                seen[e] = gen
                uniq.append(e)
        slots = self.slot_map[il]
        n_slots = self.n_slots
        misses = []
        for e in uniq:
            key = il * self.n_expert + e
            self.use(il, key)
            if slots[e] < n_slots:
                self.move(slots[e], self.class_of(key))
            else:
                misses.append(e)
        misses.sort()
        for e in misses:
            s = self.victim(il)
            key = self.key_of[s]
            if key >= 0:
                self.slot_map[key // self.n_expert][key % self.n_expert] = n_slots
            key = il * self.n_expert + e
            self.key_of[s] = key
            slots[e] = s
            self.move(s, self.class_of(key))
        self.clock[il] += len(ids) // n_used
        return len(uniq) - len(misses), len(misses)


def small_tokens(trace):
    """Tokens, die aus dem Cache rechnen (Antworten, keine langen Prompts), gezählt an der ersten Schicht."""
    first = min(il for il, _, _ in trace[3])
    return sum(len(ids) // n_used for il, n_used, ids in trace[3] if il == first and len(ids) // n_used <= MAX_BATCH)


def hit_rate(trace, size_mib, warm_share=WARM_SHARE):
    """Trefferquote in Prozent für einen Cache dieser Größe, nach der Aufwärmzeit. None, wenn nichts zu zählen war."""
    _, n_expert_used, groups, records = trace
    caches, group_of = [], {}
    for ig, g in enumerate(groups):
        n = n_slots_of(g, size_mib, n_expert_used)
        caches.append(ClassLRU(g.layers, g.n_expert, n) if n > 0 else None)
        group_of.update((il, ig) for il in g.layers)
    first = min(il for il, _, _ in records)
    skip = small_tokens(trace) * warm_share
    seen = hits = misses = 0
    for il, n_used, ids in records:
        n_tokens = len(ids) // n_used
        small = n_tokens <= MAX_BATCH
        if il == first and small:
            seen += n_tokens
        count = small and seen > skip
        g, c = groups[group_of[il]], caches[group_of[il]]
        if c is None or not small or min(n_tokens * n_used, g.n_expert) > c.n_slots:
            if count:
                misses += len(set(ids))  # Kein Platz: Alles kommt aus dem RAM.
            continue
        h, m = c.plan(il, ids, n_used)
        if count:
            hits += h
            misses += m
    return 100.0 * hits / (hits + misses) if hits + misses else None


def needed_mib(points, target):
    """Kleinste Cache-Größe für diese Trefferquote, linear zwischen den gerechneten Punkten. None, wenn nie erreicht."""
    previous = None
    for point in points:
        if point["hit"] >= target:
            if previous is None or point["hit"] == previous["hit"]:
                return point["mib"]
            share = (target - previous["hit"]) / (point["hit"] - previous["hit"])
            return int(previous["mib"] + share * (point["mib"] - previous["mib"]))
        previous = point
    return None


def analyze(path, measured_mib, progress=None, cancel=None):
    """Trefferquote über viele Cache-Größen aus einer Aufzeichnung. measured_mib ist die Größe, mit der gemessen wurde."""
    trace = read_trace(path)
    if not trace[3] or not small_tokens(trace):
        raise TraceError("keine erzeugten Tokens aufgezeichnet")
    full = full_mib(trace)
    sizes = sorted({max(ROUND_MIB, int(share * full) // ROUND_MIB * ROUND_MIB) for share in SIZE_SHARES} | {measured_mib, full})
    points = []
    for index, mib in enumerate(sizes):
        if cancel is not None and cancel.is_set():
            return None
        if progress:
            progress(index, len(sizes))
        hit = hit_rate(trace, mib)
        if hit is not None:
            points.append({"mib": mib, "hit": round(hit, 1)})
    measured = next((point["hit"] for point in points if point["mib"] == measured_mib), None)
    return {"measured_mib": measured_mib, "measured_hit": measured, "full_mib": full, "points": points,
            "tokens": small_tokens(trace), "needed": {str(target): needed_mib(points, target) for target in TARGETS}}


def warm_tps(point):
    """Tempo mit warmem Cache: Mittel der Aufgaben nach den ersten beiden. None ohne Werte."""
    values = point.get("trace_tps") or []
    warm = values[2:] or values[-1:]
    return round(sum(warm) / len(warm), 1) if warm else None


def bigger_sizes(measured_mib, largest, needed90, step):
    """Größere Caches für echte Messungen: die Größe für 90 % Treffer, falls sie Platz hat, und der größte, der Platz hat."""
    sizes = []
    if needed90 and measured_mib + step <= needed90 < largest:
        sizes.append(-(-needed90 // step) * step)
    if largest >= measured_mib + step:
        sizes.append(largest)
    return sorted(set(sizes))
