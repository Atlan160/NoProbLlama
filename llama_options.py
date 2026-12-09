"""Alle Startoptionen von llama-server mit Bewertung und Erklärung.

speed, quality und memory bewerten, wie stark eine Einstellung wirken kann:
0 = keine, 1 = gering, 2 = mittel, 3 = groß. Es sind Richtwerte, keine Messungen für jedes Modell.
"""

from dataclasses import dataclass, replace

from llama_lang import tr

INT = r"-?\d+"
FLOAT = r"-?\d+(\.\d+)?"
LAYERS = r"auto|all|\d+"
QUANT_TYPES = ("", "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
ON_OFF_AUTO = ("", "on", "off", "auto")
ONLY_MULTI_GPU = "Wirkt nur mit mehreren GPUs."


@dataclass(frozen=True)
class Opt:
    key: str
    flag: str
    label: str
    hint: str
    what: str
    kind: str = "entry"  # entry, combo, choice, toggle, flag, file
    values: tuple = ()
    pattern: str = ""
    off_flag: str = ""
    default: str = ""
    speed: int = 0
    quality: int = 0
    memory: int = 0
    speed_note: str = ""
    quality_note: str = ""
    memory_note: str = ""
    tip: str = ""


TEXT_FIELDS = ("label", "hint", "what", "default", "speed_note", "quality_note", "memory_note", "tip")


def _by_impact(opts):
    """Sortiert so, dass die wirkungsvollsten Einstellungen oben stehen, und übersetzt die Texte."""
    ordered = sorted(opts, key=lambda o: (-max(o.speed, o.quality), -o.memory))
    return [replace(o, **{name: tr(getattr(o, name)) for name in TEXT_FIELDS}) for o in ordered]


_START = [
    Opt("ctx_size", "-c", "Kontextgröße",
        "Mehr: längere Chats und Dateien passen hinein, kostet aber VRAM. Läuft der VRAM über, bricht das Tempo stark ein.",
        "Legt fest, wie viele Tokens das Modell gleichzeitig im Blick behalten kann: Systemprompt, Verlauf, Dateien und die "
        "aktuelle Antwort. Der Wert ändert nicht, wie gut das Modell denkt, sondern nur, wie viel es sehen kann.",
        kind="combo", pattern=INT, default="0 = aus dem Modell",
        values=("", "0", "8192", "16384", "24576", "32768", "40000", "49152", "65536", "98304", "131072", "262144"),
        speed=3, quality=2, memory=3,
        speed_note="Solange alles in den VRAM passt, kaum Wirkung. Passt es nicht mehr, wandern Layer auf die CPU und das "
                   "Tempo kann auf einen Bruchteil fallen.",
        quality_note="Das Modell wird nicht genauer. Ist der Kontext aber zu klein, muss OpenCode den Verlauf zusammenfassen "
                     "und das Modell vergisst Details.",
        memory_note="Der KV-Cache wächst gleichmäßig mit dem Kontext. Wie viel pro Token, hängt von der Bauart des Modells ab: "
                    "Hermes 8B braucht bei 32768 Tokens rund 4096 MiB, Qwen3.8 rund 2048 MiB und Qwen3.6 nur rund 640 MiB. Die "
                    "Schätzung unter der Modellauswahl rechnet das für das gewählte Modell aus.",
        tip="Ein fest eingetragener Wert hat Vorrang: --fit lagert dann eher Layer auf die CPU aus, statt den Kontext zu "
            "verkleinern. Für OpenCode sind 32768 ein guter Start, denn allein dessen Prompt braucht rund 8000 Tokens. "
            "Erhöhe den Wert schrittweise und vergleiche im Speedtest."),
    Opt("ngl", "-ngl", "GPU-Layer",
        "Mehr Layer auf der GPU: deutlich schneller. Reicht der VRAM nicht, wird der Start langsam oder scheitert.",
        "Bestimmt, wie viele Modell-Layer im VRAM liegen. Der Rest läuft auf der CPU aus dem RAM.",
        kind="combo", values=("", "auto", "all", "0", "999"), pattern=LAYERS, default="auto",
        speed=3, memory=3,
        speed_note="Einer der stärksten Hebel überhaupt. Schon wenige Layer auf der CPU können das Gesamttempo stark bremsen, "
                   "weil jedes Token auf den langsamsten Teil warten muss.",
        memory_note="Jeder Layer belegt VRAM. all braucht ungefähr die Dateigröße plus KV-Cache.",
        tip="Lass den Wert auf auto, außer du willst die Verteilung selbst festlegen. Für MoE-Modelle ist all zusammen mit "
            "-cmoe oder -ncmoe gedacht."),
    Opt("spec_type", "--spec-type", "MTP / Speculative",
        "auto wählt passend zu Modell und VRAM und nutzt MTP nur, wenn weniger als 75 % des Modells in den VRAM passen. Beschleunigt vor allem wiederholten Text wie Code-Änderungen.",
        "Speculative Decoding: Eine günstige Vorhersage schlägt mehrere Tokens vor, das Hauptmodell prüft sie gemeinsam in einem "
        "Schritt. draft-mtp nutzt einen MTP-Layer im Modell. draft-simple braucht ein zweites kleines Modell. draft-dflash, "
        "draft-dspark und draft-eagle3 brauchen speziell konvertierte Draft-Modelle. ngram-* brauchen nichts Zusätzliches und "
        "erkennen Wiederholungen im Text.\n"
        "auto entscheidet so: Modell mit MTP-Layer und weniger als 75 % im VRAM: draft-mtp,ngram-mod. Modell mit MTP-Layer, das "
        "größtenteils in den VRAM passt: ngram-mod. Normales Modell ohne MTP: ngram-simple. MoE-Modell: none, oder draft-mtp, "
        "wenn es einen MTP-Layer hat und weniger als 75 % in den VRAM passen. Der tatsächlich genutzte Wert steht in der "
        "Befehlsvorschau.",
        kind="combo", default="none (auto ist eine Funktion dieses Programms)",
        values=("", "auto", "none", "draft-mtp", "draft-mtp,ngram-mod", "draft-simple", "draft-dflash", "draft-eagle3",
                "draft-dspark", "ngram-mod", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-cache"),
        speed=3, memory=1,
        speed_note="Keine Einstellung lohnt sich für jedes Modell. Gemessen auf einer RTX 4070 als neuer / wiederholter Text in "
                   "Tok/s. Hermes 8B: ohne 68 / 66, ngram-simple 68 / 123. Qwen3.8 IQ3: ohne 17 / 17, ngram-mod 17 / 73, "
                   "draft-mtp 11 / 19, beides 11 / 58. Qwen3.8 Q4, großteils auf der CPU: ohne 5,3 / 5,2, draft-mtp 8,9 / 15,6. "
                   "Qwen3.6 MoE: ohne 41 / 46, ngram-simple 41 / 39. N-Gram kostet bei neuem Text also nichts, bremst aber "
                   "MoE-Modelle. MTP hilft, wenn das Modell großteils auf der CPU läuft, und kann bremsen, wenn fast alles auf "
                   "der GPU liegt.",
        quality_note="Keine Verschlechterung zu erwarten, denn das Hauptmodell prüft jedes Token. N-Gram lieferte in den Tests "
                     "identischen Text. Mit draft-mtp wich der Text bei Temperatur 0 stellenweise ab, etwa in der Wortwahl.",
        memory_note="ngram-* brauchen fast nichts. draft-mtp braucht einen zusätzlichen Kontext, bei fast vollem VRAM kann das den "
                    "Überlauf auslösen: Qwen3.8 IQ3 fiel mit -ngl all und -fit off von 37 auf 12 Tok/s. Ein Draft-Modell braucht "
                    "zusätzlich seinen eigenen Speicher.",
        tip="auto passt für den Anfang. Die 75 % sind ein Richtwert aus zwei gemessenen Modellen, bei Grenzfällen vergleiche "
            "draft-mtp und ngram-mod im Speedtest. Zähle dabei nur den ersten Lauf nach dem Serverstart: Ab dem zweiten kennt N-Gram "
            "den Text schon und zeigt zu hohe Werte (Qwen3.8 IQ3: 14,7 und dann 21,8 Tok/s). Die Info-Zeile über den Tabs zeigt, "
            "ob dein Modell MTP unterstützt. Mehrere Typen lassen sich kommagetrennt kombinieren."),
    Opt("spec_n_max", "--spec-draft-n-max", "Draft-Tokens (max.)",
        "Mehr: schneller bei hoher Draft-Quote, langsamer bei vielen Fehlversuchen.",
        "Wie viele Tokens pro Schritt höchstens vorhergesagt werden. Bei draft-dflash und draft-dspark ist der Wert durch die "
        "trainierte Blockgröße begrenzt.",
        pattern=INT, default="3", speed=2,
        speed_note="Abgelehnte Vorhersagen kosten Rechenzeit. Der beste Wert hängt von der Trefferquote ab.",
        quality_note="Keine Wirkung, das Hauptmodell prüft jedes Token.",
        tip="Nur testen, wenn die Draft-Quote im Speedtest hoch ist. Wirkt nicht auf ngram-mod, dafür gibt es eigene Felder."),
    Opt("threads", "-t", "CPU-Threads",
        "Wichtig, sobald Teile auf der CPU laufen. Läuft alles auf der GPU, fast ohne Wirkung.",
        "Anzahl der CPU-Threads für die Erzeugung der Antwort.",
        pattern=INT, default="-1 = automatisch", speed=2,
        speed_note="Mit CPU-Anteil, also auch bei MoE-Experten im RAM, oft spürbar. Mehr ist nicht immer besser.",
        tip="Bei CPUs mit P- und E-Kernen lohnt ein Test mit der Anzahl der P-Kerne, weil langsamere Kerne die schnelleren "
            "bremsen können."),
    Opt("threads_batch", "-tb", "CPU-Threads (Prompt)",
        "Wie CPU-Threads, wirkt aber auf die Prompt-Verarbeitung.",
        "Anzahl der CPU-Threads beim Einlesen des Prompts.",
        pattern=INT, default="wie --threads", speed=1,
        speed_note="Beschleunigt lange Prompts, wenn Layer auf der CPU liegen."),
    Opt("parallel", "-np", "Parallele Slots",
        "Mehr: Anfragen laufen gleichzeitig, teilen sich aber das Tempo. Mit 1 wartet jede Anfrage auf die vorherige.",
        "Wie viele Anfragen der Server gleichzeitig bearbeitet. OpenCode erzeugt etwa den Sitzungstitel parallel zur Antwort.",
        pattern=INT, default="-1 = automatisch", speed=1, memory=1,
        speed_note="Die einzelne Anfrage wird nicht schneller. Parallel laufende Anfragen teilen sich die Rechenleistung.",
        memory_note="Im gemeinsamen KV-Puffer teilen sich alle Slots die eingestellte Kontextgröße.",
        tip="Automatisch passt für OpenCode. 1 schaltet den gemeinsamen KV-Puffer ab, das kann bremsen: Mit Kolibri sank das Tempo von "
            "31 auf 21 Tok/s. Mit -np 1 und gemeinsamem KV-Puffer an blieb es gleich."),
    Opt("host", "--host", "Host",
        "127.0.0.1: nur dieser PC. 0.0.0.0: auch aus dem Netzwerk erreichbar, dann unbedingt mit API-Key.",
        "Netzwerkadresse, auf der der Server erreichbar ist.", default="127.0.0.1"),
    Opt("port", "--port", "Port", "Port für Web-UI und API.",
        "TCP-Port des Servers. OpenCode wird beim Start automatisch auf diesen Port eingestellt.", pattern=r"\d+"),
    Opt("alias", "-a", "Modellname (API)",
        "Name des Modells in OpenCode.",
        "Name, den die API meldet und unter dem das Modell in OpenCode erscheint.", default="Dateiname"),
    Opt("api_key", "--api-key", "API-Key",
        "Schützt den Server vor fremdem Zugriff. Wird im Klartext gespeichert.",
        "Clients müssen diesen Schlüssel mitschicken. Er steht im Klartext in der Konfiguration dieses Programms und in der "
        "von OpenCode. Für den Betrieb nur auf diesem PC nicht nötig."),
    Opt("extra", "", "Weitere Argumente",
        "Wird unverändert angehängt, z. B. --lora \"C:\\x y\\a.gguf\"",
        "Für alle Optionen, die hier kein eigenes Feld haben. Die vollständige Liste zeigt llama-server --help."),
]

_GPU = [
    Opt("cpu_moe", "-cmoe", "MoE: Experten in den RAM",
        "Nur MoE-Modelle: Ein Haken, keine Zahl. Spart VRAM. Zusammen mit dem Experten-Cache kann es das Schnellste sein, allein ist ein passendes -ncmoe meist schneller.",
        "MoE-Modelle bestehen aus immer aktiven Teilen und vielen Experten, von denen pro Token nur wenige rechnen. Diese Option "
        "legt alle Experten in den RAM. Attention, Router und die übrigen immer aktiven Teile bleiben auf der GPU.",
        kind="flag", default="aus", speed=3, memory=3,
        speed_note="Gemessen mit Qwen3.6-35B-A3B auf einer RTX 4070: 32 Tok/s mit nur rund 3 GB VRAM. Das ist deutlich mehr als "
                   "--fit allein mit 20 Tok/s, aber weniger als -ncmoe 30 mit 41 Tok/s. Bei Kolibri 1.1 IQ4_XS: allein 42 Tok/s, "
                   "-ncmoe 40 ergibt 51 und -cmoe mit 7000 MiB Experten-Cache 77 Tok/s.",
        quality_note="Keine Wirkung, es ändert nur den Ablageort.",
        memory_note="Spart sehr viel VRAM. Der RAM muss dafür alle Experten aufnehmen, grob die Dateigröße des Modells.",
        tip="Modell optimieren misst -cmoe mit und ohne Experten-Cache, wenn das Modell nicht ganz in den VRAM passt. "
            "Zusammen mit -ncmoe ergibt es keinen Sinn."),
    Opt("n_cpu_moe", "-ncmoe", "MoE: Layer mit Experten im RAM",
        "Nur MoE-Modelle: Anzahl der Layer, deren Experten in den RAM kommen. Kleiner ist schneller, bis der VRAM voll ist. Den Wert für dein Modell berechnet das ?-Fenster.",
        "Feinere Variante von -cmoe. Die Zahl sagt, bei wie vielen Layern die Experten in den RAM wandern, gezählt ab dem ersten "
        "Layer. Die Experten der übrigen Layer und alle immer aktiven Teile bleiben auf der GPU.",
        pattern=INT, speed=3, memory=3,
        speed_note="Gemessen mit Qwen3.6-35B-A3B auf einer RTX 4070 (40 Layer, 630 MiB pro Layer): 34 ergibt 36 Tok/s, 32 ergibt 38 "
                   "und 30 ergibt 41, jeweils mit 1024 MiB Fit-Reserve. Darunter kommt der Einbruch: 28 fällt mit dieser Reserve auf 21 Tok/s, mit -fit off "
                   "erreicht es 45. Bei 26 sind es auch mit -fit off nur noch 21 Tok/s, weil der VRAM überläuft.",
        quality_note="Keine Wirkung, es ändert nur den Ablageort.",
        memory_note="Jeder Layer weniger belegt zusätzlich den VRAM eines Layers. Den Wert pro Layer zeigt das ?-Fenster.",
        tip="Der Vorschlag oben ist ein vorsichtiger Startwert und lässt sich mit einem Klick übernehmen. Für die letzten Prozente den Wert um 2 "
            "senken und --fit ausschalten, dann im Speedtest prüfen. Bricht das Tempo ein, zurück zum vorherigen Wert. Andere "
            "Programme und ein größerer Kontext verringern den Platz."),
    Opt("moe_cache", "--moe-cache-mib", "MoE: Experten-Cache (MiB)",
        "Nur MoE-Modelle, am besten mit -cmoe: Eingabe in MiB. Bei Kolibri brachte er auf einer RTX 4070 das 2,5-Fache, bei Qwen3.6 nichts. Zu kleine Werte bremsen.",
        "Ein Zwischenspeicher im VRAM für Experten, die im RAM liegen. Häufig genutzte Experten bleiben dort, selten genutzte "
        "werden verdrängt. Er arbeitet nur bei Batches bis 32 Tokens, wirkt also auf die Antwort, kaum auf lange Prompts. "
        "Aktuell nur mit einem einzelnen Gerät.",
        pattern=INT, default="0 = aus", speed=2, memory=2,
        speed_note="Kolibri 1.1 IQ4_XS auf einer RTX 4070 mit -cmoe: ohne Cache 42 Tok/s, mit 7000 MiB 77 Tok/s bei gleichen Antworten. "
                   "8500 MiB ließen den VRAM überlaufen, das Einlesen fiel von 2200 auf 240 Tok/s. Zu -ncmoe 32 dazu bremsten 1500 MiB von 31 auf 18 Tok/s. "
                   "Qwen3.6-35B-A3B, zusammen mit -cmoe: 1000 MiB ergeben 14 Tok/s, 2520 MiB 20, "
                   "4000 MiB 25, 6000 MiB schwankend 31 bis 47 und 7500 MiB 37. Ohne Cache sind es 32, mit -ncmoe 30 ohne Cache "
                   "41 Tok/s. Zu kleine Caches bremsen, weil ständig Experten über PCIe nachgeladen werden. Auf großen Karten mit "
                   "viel größeren Modellen maßen die Entwickler dagegen bis zu 2,2-fache Geschwindigkeit (PR #29887).",
        quality_note="Soll das Ergebnis nicht verändern. Ein Tester sah einmal entartete Ausgabe, die Ursache ist unbestätigt. "
                     "Prüfe die ersten Antworten deshalb kurz.",
        memory_note="Belegt genau den eingestellten VRAM. Mit --fit bleiben dafür weniger ganze Expertenschichten auf der GPU.",
        tip="Modell optimieren misst ihn mit -cmoe und berechnet die Größe aus dem VRAM, der danach frei ist, abzüglich 1 GB Reserve. "
            "Von Hand: mit -cmoe fast den ganzen freien VRAM geben, bei 12 GB etwa 6000 bis 7000. Die Faustregel der Entwickler von 10 % der Expertengröße war hier zu klein: 2520 MiB machten das "
            "Modell um 40 % langsamer. Mit -lv 4 erscheint die Trefferquote im Log."),
    Opt("n_cpu_ffn", "-ncffn", "FFN-Layer im RAM",
        "Nur normale Modelle: Die FFN-Gewichte der ersten N Layer in den RAM. Spart VRAM, kostet aber Tempo.",
        "Gegenstück zu -ncmoe für Modelle ohne Experten. Attention bleibt auf der GPU, ein Teil der Gewichte wandert in den RAM.",
        pattern=INT, speed=2, memory=2,
        speed_note="Langsamer als alles auf der GPU, aber oft schneller als ganze Layer auf die CPU zu legen. Für dein Modell im "
                   "Speedtest prüfen.",
        memory_note="Spart VRAM, belegt dafür RAM."),
    Opt("fit", "-fit", "Automatisch einpassen",
        "on: wählt nicht gesetzte Werte so, dass alles in den Speicher passt. off: Du entscheidest selbst.",
        "Passt alle Werte an, die du nicht selbst gesetzt hast, etwa GPU-Layer und Kontextgröße, damit nichts den Speicher "
        "sprengt. Selbst gesetzte Werte bleiben unangetastet.",
        kind="choice", values=("", "on", "off"), default="on", speed=3, quality=1, memory=3,
        speed_note="Trifft bei normalen Modellen meist eine gute Wahl. Bei MoE-Modellen nicht: Qwen3.6 erreichte damit allein 20 "
                   "Tok/s, mit -ncmoe 30 dagegen 41. Mit off kannst du mehr herausholen, riskierst aber Abstürze oder Auslagern.",
        quality_note="Ohne festen Wert kann der Kontext kleiner ausfallen. Die Statusanzeige zeigt den tatsächlichen Wert.",
        memory_note="Steuert direkt, wie viel VRAM genutzt wird.",
        tip="Eingeschaltet lassen. Ausschalten nur, wenn du die Verteilung komplett selbst festlegst."),
    Opt("fit_target", "-fitt", "Fit: freier VRAM (MiB)",
        "Weniger: mehr Layer auf der GPU und schneller, aber weniger Reserve für andere Programme.",
        "Wie viel Speicher --fit pro Gerät frei lässt. Mit mehreren Geräten kommagetrennt.",
        default="256 in diesem Programm, llama.cpp selbst nutzt 1024", speed=2, memory=2,
        speed_note="Von 1024 auf 256 stehen dem Modell 768 MiB mehr zur Verfügung. Das lohnt sich, wenn ihm nur wenige Layer zum "
                   "vollständigen Platz auf der GPU fehlen.",
        memory_note="Browser und Desktop belegen ebenfalls VRAM. Wird die Reserve zu klein, drohen Abstürze oder Auslagerung.",
        tip="256 hat sich auf einer RTX 4070 bewährt. Erhöhe auf 512 oder 1024, wenn das Tempo plötzlich einbricht oder wenn "
            "nebenbei Programme mit viel VRAM-Bedarf laufen, etwa Spiele oder Videoschnitt."),
    Opt("fit_ctx", "-fitc", "Fit: Mindestkontext",
        "Untergrenze für den automatisch gewählten Kontext. Wirkt nur, wenn die Kontextgröße leer ist.",
        "Unter diesen Wert verkleinert --fit den Kontext nicht.",
        pattern=INT, default="4096", speed=1, quality=1, memory=1,
        speed_note="Höher kann dazu führen, dass Layer auf die CPU ausweichen.",
        quality_note="Schützt vor einem Kontext, der für deine Arbeit zu klein ist.",
        memory_note="Ein höherer Mindestwert reserviert mehr VRAM für den KV-Cache."),
    Opt("cache_k", "-ctk", "KV-Cache-Typ K",
        "Bei langem Kontext: q8_0 spart viel VRAM, sodass mehr auf die GPU passt. Geringes Qualitätsrisiko.",
        "Datentyp der K-Werte im KV-Cache. Kleinere Typen speichern den Kontext platzsparender und etwas ungenauer.",
        kind="choice", values=QUANT_TYPES, default="f16", speed=2, quality=1, memory=3,
        speed_note="Wirkt indirekt: Der gesparte VRAM lässt mehr Kontext oder Layer auf der GPU zu.",
        quality_note="q8_0 gilt als unkritisch, stärkere Typen können lange Kontexte ungenauer machen.",
        memory_note="q8_0 braucht für K etwa die Hälfte von f16, q4_0 etwa ein Viertel.",
        tip="Zuerst K auf q8_0 und V auf q4_0 testen, das nutzt die Modellkarte von Qwen3.8 für ihre Messungen."),
    Opt("cache_v", "-ctv", "KV-Cache-Typ V",
        "Bei langem Kontext: q4_0 spart viel VRAM. Stärker am Ergebnis beteiligt als K, deshalb Antworten kurz prüfen.",
        "Datentyp der V-Werte im KV-Cache. Spart wie -ctk Speicher, gegen etwas geringere Genauigkeit.",
        kind="choice", values=QUANT_TYPES, default="f16", speed=2, quality=2, memory=3,
        speed_note="Wirkt indirekt: Der gesparte VRAM lässt mehr Kontext oder Layer auf der GPU zu.",
        quality_note="Kann lange Kontexte ungenauer machen. Bei kurzen Chats kaum zu merken.",
        memory_note="q4_0 braucht für V etwa ein Viertel von f16.",
        tip="Falls der Start damit scheitert, Flash Attention auf on stellen."),
    Opt("ubatch", "-ub", "Micro-Batch-Größe",
        "Mehr: lange Prompts laufen schneller ein, die Antwort bleibt gleich schnell. Kostet VRAM.",
        "Wie viele Tokens das Modell auf einmal tatsächlich berechnet.",
        pattern=INT, default="512", speed=2, memory=2,
        speed_note="Wichtig für OpenCode, weil dort oft lange Prompts verarbeitet werden. Auf die Erzeugung der Antwort hat es "
                   "kaum Einfluss.",
        memory_note="Der Rechenpuffer wächst mit diesem Wert.",
        tip="1024 oder 2048 testen und im Speedtest Prompt Tok/s und Tok/s vergleichen. Passt danach nicht mehr alles in den VRAM, "
            "kann die Antwort langsamer werden."),
    Opt("override_tensor", "-ot", "Tensor-Override",
        "Für Fortgeschrittene: legt einzelne Tensoren per Muster auf ein bestimmtes Gerät. Zum Beispiel blk\\.[0-9]\\.=CPU",
        "Regel der Form Muster=Puffertyp. Mächtig, aber fehleranfällig. Für MoE-Modelle sind -cmoe und -ncmoe die einfacheren "
        "Wege.",
        speed=2, memory=2,
        speed_note="Hängt ganz von der Regel ab und kann das Tempo stark senken.",
        memory_note="Verschiebt Speicher gezielt zwischen VRAM und RAM."),
    Opt("op_offload", "--op-offload", "Op-Offload",
        "aus: Experten im RAM rechnet die CPU selbst. Spart bei Loop-Modellen viel VRAM, liest Prompts aber langsamer ein.",
        "Bestimmt, ob llama.cpp Gewichte aus dem RAM für große Batches auf die GPU kopiert. Bei Loop-Modellen wie Inkling 2 und Caveling 2 "
        "landen dabei die Experten der geloopten Schichten im Rechenpuffer und belegen so viel VRAM wie die Schichten selbst.",
        kind="toggle", off_flag="--no-op-offload", default="an", speed=2, memory=2,
        speed_note="Ausschalten halbiert etwa das Prompt-Einlesen. Die Antwort wird nur schneller, wenn der frei gewordene VRAM an Loop-Schichten geht.",
        memory_note="Ausschalten spart bei Loop-Modellen den Platz der kopierten Experten (Caveling 2 bei 171K: 8,3 GB).",
        tip="Anlassen. Der Optimierer schaltet es bei Loop-Modellen ab, wenn das schneller ist."),
    Opt("kv_offload", "-kvo", "KV-Cache auf GPU",
        "aus: Kontext liegt im RAM. Spart VRAM, ist aber deutlich langsamer.",
        "Bestimmt, ob der KV-Cache im VRAM liegt.",
        kind="toggle", off_flag="-nkvo", default="an", speed=2, memory=2,
        speed_note="Ausschalten bremst stark, weil jeder Schritt Daten zwischen RAM und GPU bewegt.",
        memory_note="Ausschalten verschiebt den gesamten KV-Cache in den RAM.",
        tip="Anlassen. Kontext verkleinern oder KV-Cache-Typen ändern ist fast immer die bessere Lösung."),
    Opt("cache_ram", "-cram", "Prompt-Cache im RAM (MiB)",
        "Mehr: Wechsel zwischen Chats geht schneller, weil der Prompt nicht neu eingelesen werden muss.",
        "RAM für gespeicherte Prompt-Zustände, die wiederverwendet werden, wenn ein Client zu einem früheren Verlauf zurückkehrt.",
        pattern=INT, default="8192. -1 = unbegrenzt, 0 = aus", speed=2, memory=1,
        speed_note="Spart bei Wiederverwendung die komplette Prompt-Verarbeitung. Die reine Antwortgeschwindigkeit ändert sich "
                   "nicht.",
        memory_note="Belegt RAM, keinen VRAM."),
    Opt("flash_attn", "-fa", "Flash Attention",
        "Schnellere Attention-Berechnung. auto wählt in der Regel richtig.",
        "Schaltet eine effizientere Attention-Berechnung ein oder aus.",
        kind="choice", values=ON_OFF_AUTO, default="auto", speed=1, memory=1,
        speed_note="Kann leicht schneller sein und Speicher sparen.",
        memory_note="Kann etwas VRAM sparen.",
        tip="draft-dflash verlangt laut Dokumentation on. Sonst auf auto lassen."),
    Opt("batch", "-b", "Batch-Größe",
        "Obergrenze für einen Verarbeitungsschritt. Für das Tempo zählt vor allem die Micro-Batch-Größe.",
        "Wie viele Tokens der Server logisch in einem Schritt annimmt.",
        pattern=INT, default="2048", speed=1, memory=1,
        speed_note="Sollte mindestens so groß sein wie die Micro-Batch-Größe.",
        memory_note="Gering."),
    Opt("device", "-dev", "Geräte",
        "Wählt die Rechengeräte. none erzwingt die CPU und ist sehr langsam.",
        "Kommagetrennte Liste von Geräten wie CUDA0.",
        kind="combo", values=("", "none"), default="alle erkannten Geräte", speed=1,
        speed_note="none zwingt alles auf die CPU. Bei einer einzelnen GPU sonst ohne Wirkung."),
    Opt("rpc", "--rpc", "RPC-Server",
        "GPUs anderer PCs im Netz, die mitrechnen, z. B. 192.168.1.20:50052. Am einfachsten über ⋯ → Anderen PC einbinden.",
        "llama-server verteilt die Layer zusätzlich auf die GPU des anderen PCs und schickt deren Gewichte beim Laden über das Netz. "
        "Auf dem anderen PC muss der RPC-Server laufen (⋯ → Diesen PC freigeben), mit derselben llama.cpp-Version. "
        "Das Gerät heißt dann RPC0 und lässt sich bei Geräte und Tensor-Split angeben.",
        speed=2, memory=3,
        speed_note="Lohnt sich, wenn dadurch mehr vom Modell auf GPUs statt im RAM liegt. Jedes Token wandert über das Netz: "
                   "Mit Netzwerkkabel kostet das wenig, über WLAN deutlich mehr.",
        memory_note="Der VRAM des anderen PCs kommt dazu. Die Schätzung unter der Modellauswahl rechnet nur mit der eigenen GPU.",
        tip="Möglichst per Kabel verbinden. Den RPC-Server nur im eigenen Heimnetz freigeben: Er hat keine Anmeldung."),
    Opt("main_gpu", "-mg", "Haupt-GPU", ONLY_MULTI_GPU,
        "Index der GPU, die Hauptaufgaben übernimmt.",
        pattern=INT, default="0", speed=1, speed_note=ONLY_MULTI_GPU),
    Opt("split_mode", "-sm", "Multi-GPU-Aufteilung", ONLY_MULTI_GPU,
        "Wie das Modell auf mehrere GPUs verteilt wird.",
        kind="choice", values=("", "none", "layer", "row", "tensor"), default="layer", speed=1,
        speed_note=ONLY_MULTI_GPU),
    Opt("tensor_split", "-ts", "Tensor-Split", ONLY_MULTI_GPU + " Anteile je GPU, z. B. 3,1.",
        "Verteilt das Modell im angegebenen Verhältnis auf die GPUs.",
        speed=1, memory=1, speed_note=ONLY_MULTI_GPU, memory_note=ONLY_MULTI_GPU),
    Opt("load_mode", "-lm", "Lademodus",
        "Leer: Liegen Experten im RAM, setzt das Programm none, sonst gilt auto. none lädt den RAM-Teil gleich ganz, schneller bei MoE mit Auslagerung.",
        "Wie die Modelldatei in den Speicher kommt. mmap blendet sie ein und liest erst bei Bedarf, none lädt sie beim Start komplett, "
        "mlock hält sie fest im RAM. Bei Experten im RAM liest mmap sie erst während der ersten Antworten nach und verliert sie bei "
        "Speicherdruck wieder, das bremst. Deshalb setzt das Programm dann none, wenn die Experten mit 4 GB Reserve in den freien RAM passen. "
        "Gemessen mit Kolibri IQ4_XS und -ncmoe 32: mit none gleichmäßig 30 Tok/s, mit mmap je nach Speicherlage 24 bis 33 Tok/s.",
        kind="choice", values=("", "auto", "none", "mmap", "mlock", "mmap+mlock", "dio"),
        default="auto, bei Experten im RAM none (eine Funktion dieses Programms)", speed=2, memory=1,
        speed_note="Bei MoE-Modellen mit Experten im RAM spürbar: Mit none bricht das Tempo nicht mehr ein. Sonst wirkt es vor allem auf die Ladezeit.",
        memory_note="none belegt nur den RAM-Teil des Modells. Mit mmap bleibt oft die ganze Datei im RAM eingeblendet, auch was schon im VRAM liegt."),
    Opt("kv_unified", "-kvu", "Gemeinsamer KV-Puffer",
        "an: Alle Slots teilen sich den Kontext. aus: Jeder Slot bekommt einen festen Anteil.",
        "Legt fest, ob die Slots einen gemeinsamen Speicherbereich für den Kontext nutzen.",
        kind="toggle", off_flag="-no-kvu", default="an bei automatischen Slots", speed=1, memory=1,
        speed_note="Kein direkter Tempogewinn.",
        memory_note="Hilft, den Kontext flexibel auszunutzen."),
    Opt("ctx_checkpoints", "-ctxcp", "Kontext-Checkpoints",
        "Mehr: Bei Modellen, deren Cache sich schlecht kürzen lässt, muss seltener alles neu berechnet werden.",
        "Maximale Anzahl gespeicherter Zwischenstände pro Slot, zu denen der Server zurückspringen kann.",
        pattern=INT, default="32", speed=1, memory=1,
        speed_note="Spart Neuberechnung, wenn sich der Anfang des Prompts ändert.",
        memory_note="Jeder Checkpoint belegt RAM."),
    Opt("checkpoint_step", "-cms", "Checkpoint-Abstand",
        "Weniger: feinere Rücksprungpunkte, dafür mehr RAM.",
        "Mindestabstand in Tokens zwischen zwei Checkpoints.",
        pattern=INT, default="8192", speed=1, memory=1,
        speed_note="Kleiner kann Neuberechnung sparen.",
        memory_note="Mehr Checkpoints belegen mehr RAM."),
    Opt("prio", "--prio", "Prozess-Priorität",
        "Höher: weniger Störung durch andere Programme. Echtzeit kann den PC blockieren.",
        "Windows-Priorität des Servers: -1 niedrig, 0 normal, 1 mittel, 2 hoch, 3 Echtzeit.",
        kind="choice", values=("", "-1", "0", "1", "2", "3"), default="0", speed=1,
        speed_note="Nur spürbar, wenn nebenbei andere Programme viel CPU brauchen."),
    Opt("poll", "--poll", "CPU-Polling",
        "Höher: CPU-Threads reagieren schneller, die CPU läuft aber ständig unter Last.",
        "Wie aktiv Threads auf neue Arbeit warten, von 0 bis 100.",
        pattern=INT, default="50", speed=1,
        speed_note="Nur spürbar mit CPU-Anteil."),
    Opt("swa_full", "--swa-full", "Volle SWA-Cache-Größe",
        "Nur Modelle mit Sliding-Window-Attention: bessere Wiederverwendung des Prompts, mehr VRAM.",
        "Reserviert den SWA-Cache in voller Größe statt nur für das aktive Fenster.",
        kind="flag", default="aus", speed=1, memory=1,
        speed_note="Kann bei solchen Modellen Neuberechnung sparen.",
        memory_note="Belegt deutlich mehr VRAM."),
    Opt("lazy_mode", "-lzm", "Lazy Loading",
        "Liest sehr große Tabellen erst bei Bedarf von der Platte. Spart RAM.",
        "Betrifft bestimmte große Tensoren, die nur bei Bedarf gelesen werden. auto gilt ab 4 GiB.",
        kind="choice", values=("", "auto", "on", "off"), default="auto", memory=1,
        memory_note="Spart RAM bei Modellen mit solchen Tensoren."),
    Opt("numa", "--numa", "NUMA", "Nur für Systeme mit mehreren CPU-Sockeln.",
        "Optimiert die Thread-Verteilung auf Servern mit mehreren CPU-Sockeln.",
        kind="choice", values=("", "distribute", "isolate", "numactl")),
]

_DRAFT = [
    Opt("draft_model", "-md", "Draft-Modell",
        "Kleines Zusatzmodell für die Draft-Typen. Kann viel Tempo bringen, braucht aber eigenen Speicher.",
        "GGUF-Datei für die Vorhersage bei draft-simple, draft-dflash, draft-dspark und draft-eagle3. Kleine Modelle mit "
        "ähnlichem Sprachstil treffen am häufigsten.",
        kind="file", speed=3, memory=2,
        speed_note="Lohnt sich, wenn das Zusatzmodell oft trifft und deutlich schneller rechnet als das Hauptmodell.",
        quality_note="Keine Verschlechterung, das Hauptmodell prüft jedes Token.",
        memory_note="Belegt zusätzlich seine Dateigröße und einen eigenen KV-Cache.",
        tip="Bei knappem VRAM kann das Hauptmodell dadurch auf die CPU rutschen, dann überwiegt der Nachteil."),
    Opt("ngl_draft", "-ngld", "GPU-Layer Draft",
        "Das Draft-Modell muss schnell sein, gehört also möglichst auf die GPU.",
        "Wie viele Layer des Draft-Modells im VRAM liegen.",
        kind="combo", values=("", "auto", "all", "0", "999"), pattern=LAYERS, default="auto", speed=2, memory=2,
        speed_note="Ein langsames Draft-Modell hebt den Gewinn auf.",
        memory_note="Belegt VRAM, der dem Hauptmodell fehlt."),
    Opt("ngram_n_min", "--spec-ngram-mod-n-min", "ngram-mod: min. Tokens",
        "Dokumentation: Kleine Werte sind nicht empfohlen. Bei normalen Modellen darf man leicht senken, MoE-Modelle brauchen lange Drafts.",
        "Mindestlänge einer Vorhersage bei ngram-mod.",
        pattern=INT, default="48", speed=2,
        speed_note="Zu kleine Werte lohnen die Prüfung nicht.",
        quality_note="Keine Wirkung."),
    Opt("ngram_n_max", "--spec-ngram-mod-n-max", "ngram-mod: max. Tokens",
        "Mehr: größerer Gewinn bei langen Wiederholungen. Bei normalen Modellen darf man senken.",
        "Höchstlänge einer Vorhersage bei ngram-mod.",
        pattern=INT, default="64", speed=2,
        speed_note="Wirkt nur, wenn der Text tatsächlich lange Wiederholungen enthält.",
        quality_note="Keine Wirkung."),
    Opt("ngram_n_match", "--spec-ngram-mod-n-match", "ngram-mod: Suchlänge",
        "Weniger: mehr Vorhersagen, aber mehr Fehlversuche. Mehr: seltener, dafür zuverlässiger.",
        "Wie viele Tokens übereinstimmen müssen, bevor ngram-mod etwas vorhersagt.",
        pattern=INT, default="24", speed=1,
        speed_note="Anhand der Draft-Quote im Speedtest einstellen."),
    Opt("spec_n_min", "--spec-draft-n-min", "Draft-Tokens (min.)",
        "Kürzere Vorhersagen werden verworfen. Selten nötig.",
        "Mindestanzahl an Tokens, damit eine Vorhersage genutzt wird.",
        pattern=INT, default="0", speed=1,
        speed_note="Geringer Effekt, in der Regel auf 0 lassen."),
    Opt("spec_p_min", "--spec-draft-p-min", "Mindestwahrscheinlichkeit",
        "Höher: weniger Vorhersagen und weniger Fehlversuche. Hilft bei niedriger Draft-Quote.",
        "Eine Vorhersage bricht ab, wenn das Draft-Modell sich unter diesem Wert unsicher ist.",
        pattern=FLOAT, default="0.00", speed=1,
        speed_note="Bei niedriger Draft-Quote kann ein Wert wie 0.5 helfen. Keine Wirkung auf die Antwortqualität."),
    Opt("spec_p_split", "--spec-draft-p-split", "Split-Wahrscheinlichkeit",
        "Die Dokumentation erklärt diesen Wert nicht näher. Im Zweifel leer lassen.",
        "Split-Wahrscheinlichkeit des Speculative Decoding. Die Wirkung ist in der offiziellen Dokumentation nicht näher "
        "beschrieben.",
        pattern=FLOAT, default="0.10", speed=1, speed_note="Nicht dokumentiert, im Speedtest prüfen."),
    Opt("spec_ubatch", "--spec-draft-n-ubatch", "Draft-Micro-Batch",
        "Kleiner: spart VRAM beim Draft-Modell.",
        "Physische Batch-Größe des Draft-Kontexts.",
        pattern=INT, default="0 = wie --ubatch-size", memory=1, speed=1,
        speed_note="Geringer Einfluss auf das Einlesen des Prompts.",
        memory_note="Kleiner Wert spart VRAM."),
    Opt("spec_sampling", "--spec-draft-sampling", "Draft-Sampling",
        "greedy: einfach und robust. probabilistic: nimmt Stichproben und prüft sie per Rejection Sampling.",
        "Wie das Draft-Modell seine Vorschläge auswählt.",
        kind="choice", values=("", "greedy", "probabilistic"), default="greedy", speed=1, quality=1,
        speed_note="Die Wirkung hängt von Modell und Sampling ab.",
        quality_note="Die Dokumentation empfiehlt greedy, wenn die Ausgabe exakt gleich bleiben muss."),
    Opt("cache_k_draft", "-ctkd", "KV-Cache-Typ K Draft", "Spart VRAM beim Draft-Modell. Kann die Draft-Quote leicht senken.",
        "Datentyp der K-Werte im KV-Cache des Draft-Modells.",
        kind="choice", values=QUANT_TYPES, default="f16", speed=1, memory=1,
        speed_note="Eine schlechtere Vorhersage kann die Draft-Quote senken. Die Antwortqualität bleibt gleich.",
        memory_note="Spart VRAM."),
    Opt("cache_v_draft", "-ctvd", "KV-Cache-Typ V Draft", "Spart VRAM beim Draft-Modell. Kann die Draft-Quote leicht senken.",
        "Datentyp der V-Werte im KV-Cache des Draft-Modells.",
        kind="choice", values=QUANT_TYPES, default="f16", speed=1, memory=1,
        speed_note="Eine schlechtere Vorhersage kann die Draft-Quote senken. Die Antwortqualität bleibt gleich.",
        memory_note="Spart VRAM."),
    Opt("device_draft", "-devd", "Geräte Draft", "Wählt das Gerät für das Draft-Modell. none erzwingt die CPU.",
        "Kommagetrennte Liste von Geräten für das Draft-Modell.",
        kind="combo", values=("", "none"), default="wie --device", speed=1,
        speed_note="Auf der CPU bringt das Draft-Modell oft nichts."),
    Opt("threads_draft", "-td", "CPU-Threads Draft", "Nur wichtig, wenn das Draft-Modell auf der CPU läuft.",
        "Anzahl der CPU-Threads für das Draft-Modell.",
        pattern=INT, default="wie --threads", speed=1,
        speed_note="Nur mit CPU-Anteil beim Draft-Modell spürbar."),
    Opt("spec_default", "--spec-default", "Eingebaute Konfiguration",
        "Aktiviert die Standard-Speculative-Konfiguration von llama.cpp. Eine eigene Einstellung ist meist genauer.",
        "Setzt die in llama.cpp eingebaute Speculative-Konfiguration.",
        kind="flag", default="aus", speed=2,
        speed_note="Kann ohne Einstellarbeit Tempo bringen. Welche Konfiguration genau gesetzt wird, nennt die Hilfe nicht.",
        tip="Im Speedtest gegen deine eigene Wahl vergleichen."),
]

_SAMPLING_NOTE = "Das Tempo ändert sich dadurch praktisch nicht."

_SAMPLING = [
    Opt("temp", "--temp", "Temperatur",
        "Der wichtigste Qualitätsregler. Niedrig: präzise und wiederholbar, gut für Code. Hoch: kreativer und fehleranfälliger.",
        "Bestimmt, wie stark das Modell von seiner wahrscheinlichsten Wortwahl abweicht. 0 nimmt immer das wahrscheinlichste "
        "Token.",
        pattern=FLOAT, default="0.80 oder Wert aus dem Modell", quality=3,
        speed_note=_SAMPLING_NOTE,
        quality_note="0 bis 0.3 eignet sich für Code und Fakten, 0.6 bis 1.0 für Texte. Über 1.2 steigen Fehler deutlich.",
        tip="Das ist nur der Standardwert: Clients wie OpenCode können pro Anfrage eigene Werte schicken."),
    Opt("min_p", "--min-p", "Min-P",
        "Filtert unwahrscheinliche Tokens relativ zum besten Token. Höher: sicherer. Niedriger: vielfältiger.",
        "Entfernt alle Tokens, deren Wahrscheinlichkeit unter diesem Anteil des besten Tokens liegt.",
        pattern=FLOAT, default="0.05, 0.0 = aus", quality=2,
        speed_note=_SAMPLING_NOTE,
        quality_note="Gut abgestimmter Filter, der sich an die Sicherheit des Modells anpasst. 0.05 bis 0.1 ist üblich."),
    Opt("repeat_penalty", "--repeat-penalty", "Wiederholungsstrafe",
        "Über 1.0: weniger Wiederholungen. Zu hoch: Code und Fachbegriffe leiden.",
        "Bestraft Tokens, die zuletzt schon vorkamen.",
        pattern=FLOAT, default="1.00 = aus", quality=2,
        speed_note=_SAMPLING_NOTE,
        quality_note="Kann bei Code schaden, weil dort Wiederholung korrekt ist. Nur bei echten Wiederholungsschleifen auf 1.05 "
                     "bis 1.1 stellen."),
    Opt("dry_multiplier", "--dry-multiplier", "DRY-Faktor",
        "Verhindert wiederholte längere Passagen, stört einzelne Wörter weniger als die Wiederholungsstrafe.",
        "Bestraft Tokens, die eine bereits vorhandene Sequenz fortsetzen würden.",
        pattern=FLOAT, default="0.00 = aus", quality=2,
        speed_note=_SAMPLING_NOTE,
        quality_note="Hilft vor allem bei langen kreativen Texten. Bei Code eher nicht einschalten."),
    Opt("mirostat", "--mirostat", "Mirostat",
        "Regelt die Abwechslung im Text selbst und ersetzt dabei Top-K, Top-P und Typical-P.",
        "Alternatives Sampling, das eine gleichbleibende Vielfalt anstrebt.",
        kind="choice", values=("", "0", "1", "2"), default="0 = aus", quality=2,
        speed_note=_SAMPLING_NOTE,
        quality_note="Kann kreative Texte gleichmäßiger machen. Für Code und Fakten kein Vorteil."),
    Opt("top_k", "--top-k", "Top-K",
        "Beschränkt die Auswahl auf die K besten Tokens. Niedriger: sicherer. Neben Min-P meist unkritisch.",
        "Nur die K wahrscheinlichsten Tokens bleiben im Rennen.",
        pattern=INT, default="40 oder Wert aus dem Modell, 0 = aus", quality=1,
        speed_note=_SAMPLING_NOTE,
        quality_note="Geringe Wirkung, solange Min-P und Temperatur sinnvoll stehen."),
    Opt("top_p", "--top-p", "Top-P",
        "Beschränkt die Auswahl auf die wahrscheinlichsten Tokens bis zu diesem Gesamtanteil.",
        "Behält die besten Tokens, bis ihre Summe diesen Anteil erreicht.",
        pattern=FLOAT, default="0.95 oder Wert aus dem Modell, 1.0 = aus", quality=1,
        speed_note=_SAMPLING_NOTE,
        quality_note="Niedriger wird sicherer und eintöniger. Meist nicht nötig, wenn Min-P aktiv ist."),
    Opt("repeat_last_n", "--repeat-last-n", "Wiederholung: Fenster",
        "Wie weit die Wiederholungsstrafe zurückblickt. Ohne eingeschaltete Strafe wirkungslos.",
        "Anzahl der letzten Tokens, die für die Wiederholungsstrafe zählen.",
        pattern=INT, default="64, 0 = aus", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Wirkt nur zusammen mit der Wiederholungsstrafe."),
    Opt("presence_penalty", "--presence-penalty", "Presence Penalty",
        "Über 0: Das Modell wechselt eher zu neuen Themen. Bei Code unnötig.",
        "Bestraft jedes Token, das überhaupt schon vorkam.",
        pattern=FLOAT, default="0.00", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Kann Fachbegriffe unnötig vermeiden."),
    Opt("frequency_penalty", "--frequency-penalty", "Frequency Penalty",
        "Über 0: Häufige Tokens werden seltener. Bei Code unnötig.",
        "Bestraft Tokens abhängig davon, wie oft sie schon vorkamen.",
        pattern=FLOAT, default="0.00", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Kann Fachbegriffe unnötig vermeiden."),
    Opt("top_nsigma", "--top-nsigma", "Top-n-Sigma",
        "Statistischer Filter nach Abstand zum Mittelwert. Meist nicht nötig.",
        "Behält Tokens innerhalb von n Standardabweichungen der Wahrscheinlichkeitsverteilung.",
        pattern=FLOAT, default="-1.00 = aus", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Alternative zu Min-P, geringe Wirkung im Alltag."),
    Opt("typical", "--typical", "Typical-P",
        "Bevorzugt Tokens mit typischer Wahrscheinlichkeit. Meist nicht nötig.",
        "Filtert Tokens nach ihrer Abweichung von der erwarteten Informationsmenge.",
        pattern=FLOAT, default="1.00 = aus", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Geringe Wirkung im Alltag."),
    Opt("xtc_probability", "--xtc-probability", "XTC-Wahrscheinlichkeit",
        "Entfernt gelegentlich die naheliegendsten Tokens. Kreativer, aber bei Code riskant.",
        "Wie oft XTC die sichersten Tokens verwirft.",
        pattern=FLOAT, default="0.00 = aus", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Für kreatives Schreiben gedacht, senkt die Präzision."),
    Opt("xtc_threshold", "--xtc-threshold", "XTC-Schwelle",
        "Wirkt nur mit XTC. Ab dieser Wahrscheinlichkeit kann XTC ein Token verwerfen.",
        "Wahrscheinlichkeit, ab der Tokens von XTC verworfen werden können.",
        pattern=FLOAT, default="0.10", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Wirkt nur zusammen mit der XTC-Wahrscheinlichkeit."),
    Opt("dynatemp_range", "--dynatemp-range", "Dynamische Temperatur",
        "Passt die Temperatur an die Sicherheit des Modells an. Meist nicht nötig.",
        "Schwankungsbreite um die eingestellte Temperatur.",
        pattern=FLOAT, default="0.00 = aus", quality=1,
        speed_note=_SAMPLING_NOTE, quality_note="Geringe Wirkung im Alltag."),
    Opt("predict", "-n", "Max. Antwort-Tokens",
        "Schneidet Antworten ab einer Länge ab. Zu klein: abgebrochene Antworten.",
        "Obergrenze für die Länge einer Antwort, wenn der Client keine eigene sendet.",
        pattern=INT, default="-1 = unbegrenzt", quality=1,
        speed_note=_SAMPLING_NOTE,
        quality_note="Modelle mit Thinking brauchen genug Platz, sonst endet die Antwort im Denkprozess."),
    Opt("seed", "-s", "Seed",
        "Macht zufällige Ausgaben wiederholbar. Besser oder schneller wird dadurch nichts.",
        "Startwert des Zufallsgenerators.", pattern=INT, default="-1 = zufällig"),
]

_CHAT = [
    Opt("system_prompt_file", "", "System-Prompt (Datei)",
        "Eine Text- oder Markdown-Datei, deren Inhalt jedem Gespräch vorangestellt wird, auch in WebUI und OpenCode. Ähnlich einer CLAUDE.md.",
        "NoProbLlama baut den Text beim Start in die Chatvorlage des Modells ein, llama-server selbst hat dafür keine Option. Schickt ein Programm "
        "selbst einen System-Prompt mit, etwa OpenCode, folgt dieser direkt dahinter. Änderungen an der Datei gelten nach einem Neustart des Servers.",
        kind="file", default="keiner", speed=1, quality=3,
        speed_note="Ein langer Text verlängert jeden Prompt und kostet beim ersten Einlesen etwas Zeit, danach hilft der Prompt-Cache.",
        quality_note="Bestimmt, wie das Modell antwortet: Sprache, Ton, Länge, feste Regeln.",
        tip="Kurz und klar halten. Für OpenCode zählt jedes Token doppelt, denn dessen eigener Prompt ist schon lang."),
    Opt("reasoning", "-rea", "Reasoning / Thinking",
        "on: bei schwierigen Aufgaben meist besser, aber deutlich länger. off: schnelle Antwort, oft weniger durchdacht.",
        "Schaltet den Denkprozess von Modellen mit Thinking ein oder aus.",
        kind="choice", values=ON_OFF_AUTO, default="auto", speed=3, quality=3,
        speed_note="Die Tok/s bleiben gleich, aber bis zur fertigen Antwort müssen oft viel mehr Tokens entstehen.",
        quality_note="Bei Logik und Code ist Thinking oft ein großer Vorteil, bei einfachen Fragen kaum.",
        tip="Bei Coding-Aufgaben anlassen, für schnelle Chats ausschalten."),
    Opt("cache_prompt", "--cache-prompt", "Prompt-Cache",
        "aus: Jede Antwort rechnet den ganzen Verlauf neu. Sehr langsam, praktisch immer anlassen.",
        "Merkt sich den bereits verarbeiteten Prompt und rechnet nur den neuen Teil.",
        kind="toggle", off_flag="--no-cache-prompt", default="an", speed=3,
        speed_note="Mit OpenCode entscheidend, sonst beginnt die Prompt-Verarbeitung bei jedem Schritt von vorn.",
        tip="Nur für Messungen ausschalten. Der Speedtest macht das bereits selbst."),
    Opt("jinja", "--jinja", "Jinja-Chat-Template",
        "Für OpenCode an lassen: Ohne wird das Chat-Format ungenau und Tool-Aufrufe funktionieren in der Regel nicht.",
        "Wertet das im Modell mitgelieferte Chat-Template vollständig aus.",
        kind="toggle", off_flag="--no-jinja", default="an", quality=3,
        quality_note="Ein falsch aufgebauter Prompt verschlechtert Antworten stark und kann Tool-Aufrufe unbrauchbar machen."),
    Opt("chat_template", "--chat-template", "Chat-Template (Name)",
        "Nur setzen, wenn Antworten kaputt aussehen. Ein falsches Template verschlechtert das Ergebnis stark.",
        "Ersetzt das Template aus dem Modell durch ein eingebautes.",
        kind="combo", default="aus dem Modell", quality=3,
        values=("", "chatml", "deepseek3", "gemma", "gpt-oss", "granite", "kimi-k2", "llama3", "llama4",
                "mistral-v7", "phi4", "zephyr"),
        quality_note="Das Modell versteht nur sein eigenes Format richtig. Ein falsches kann Unsinn erzeugen."),
    Opt("chat_template_file", "--chat-template-file", "Chat-Template (Datei)",
        "Eigenes Template aus einer Jinja-Datei, etwa wenn das mitgelieferte fehlerhaft ist.",
        "Lädt das Chat-Template aus einer Datei.",
        kind="file", default="aus dem Modell", quality=3,
        quality_note="Wie beim Template-Namen: Ein falsches Format verschlechtert das Ergebnis stark."),
    Opt("reasoning_effort", "--reasoning-effort", "Reasoning-Stufe",
        "Höher: mehr Nachdenken und bessere Ergebnisse bei schweren Aufgaben, aber längere Wartezeit. Nur wenn das Modell es unterstützt.",
        "Gibt dem Chat-Template eine Stufe für den Denkaufwand.",
        kind="choice", values=("", "default", "minimal", "low", "medium", "high", "xhigh", "max"), default="default",
        speed=2, quality=2,
        speed_note="Mehr Denken erzeugt mehr Tokens bis zur Antwort.",
        quality_note="Wirkt nur, wenn das Template des Modells die Stufen auswertet."),
    Opt("reasoning_budget", "--reasoning-budget", "Reasoning-Budget",
        "Begrenzt das Denken. Weniger: schneller, kann aber schwierige Aufgaben verschlechtern. 0 beendet es sofort.",
        "Token-Budget für den Denkprozess.",
        pattern=INT, default="-1 = unbegrenzt", speed=2, quality=2,
        speed_note="Senkt die Zeit bis zur Antwort.",
        quality_note="Ein zu knappes Budget kann die Überlegung abschneiden."),
    Opt("chat_template_kwargs", "--chat-template-kwargs", "Template-Parameter",
        "Zusätzliche Template-Schalter, z. B. {\"enable_thinking\":false} für schnellere Antworten ohne Denkprozess.",
        "JSON-Objekt, das an das Template übergeben wird. Welche Schlüssel es gibt, hängt vom Modell ab.",
        speed=2, quality=2,
        speed_note="Mit Thinking-Schaltern deutlich kürzere Wartezeit.",
        quality_note="Hängt vom Schalter ab."),
    Opt("cache_reuse", "--cache-reuse", "Cache-Wiederverwendung",
        "Kann Teile des Caches trotz verschobener Inhalte nutzen. Mit manchen Modellen wirkungslos.",
        "Mindestgröße der Abschnitte, die durch Verschieben im KV-Cache wiederverwendet werden. Braucht den Prompt-Cache.",
        pattern=INT, default="0 = aus", speed=2,
        speed_note="Spart Prompt-Verarbeitung, wenn sich die Mitte des Prompts ändert. Nicht jedes Modell unterstützt das "
                   "Verschieben.",
        tip="256 ist ein üblicher Testwert."),
    Opt("reasoning_preserve", "--reasoning-preserve", "Reasoning im Verlauf behalten",
        "an: Das Modell sieht frühere Überlegungen, der Kontext füllt sich aber schneller.",
        "Behält den Denkprozess im Verlauf, nicht nur bei der letzten Nachricht. Nur bei passenden Templates.",
        kind="toggle", off_flag="--no-reasoning-preserve", default="an", speed=1, quality=1, memory=1,
        speed_note="Mehr Tokens im Prompt kosten etwas Zeit.",
        quality_note="Kann bei langen Aufgaben die Kontinuität verbessern.",
        memory_note="Belegt mehr vom Kontext."),
    Opt("context_shift", "--context-shift", "Context Shift",
        "an: Ist der Kontext voll, wird der älteste Teil verworfen. Das Modell vergisst dabei Inhalte.",
        "Regelt, was passiert, wenn der Kontext während einer Antwort voll wird.",
        kind="toggle", off_flag="--no-context-shift", default="aus", speed=1, quality=1,
        speed_note="Vermeidet in solchen Fällen einen Abbruch.",
        quality_note="Verworfene Inhalte fehlen dem Modell.",
        tip="OpenCode fasst den Verlauf selbst zusammen, deshalb besser aus lassen."),
    Opt("reasoning_format", "--reasoning-format", "Reasoning-Format",
        "Legt fest, wie Überlegungen geliefert werden. Ändert die Antwort selbst nicht, auto passt meist.",
        "deepseek trennt den Denkprozess von der Antwort, none lässt ihn im Text.",
        kind="choice", values=("", "auto", "none", "deepseek", "deepseek-legacy"), default="auto", quality=1,
        quality_note="Falsche Einstellung kann die Denk-Tags in OpenCode als normalen Text anzeigen."),
    Opt("sleep_idle", "--sleep-idle-seconds", "Ruhezustand nach (s)",
        "Gibt im Leerlauf den Speicher frei. Die erste Anfrage danach dauert länger.",
        "Nach dieser Leerlaufzeit entlädt der Server das Modell.",
        pattern=INT, default="-1 = aus", speed=1, memory=2,
        speed_note="Die erste Anfrage nach dem Ruhezustand muss das Modell neu laden.",
        memory_note="Gibt VRAM und RAM im Leerlauf frei."),
    Opt("mmproj", "-mm", "Multimodal-Projektor",
        "Nur für Bildeingabe. Reine Textarbeit wird dadurch nicht schneller oder besser.",
        "mmproj-Datei, die zum Modell passen muss. Mit „nicht laden“ bleibt sie eingetragen, belegt aber keinen VRAM.",
        kind="file", memory=2,
        memory_note="Belegt zusätzlich VRAM, grob seine Dateigröße."),
    Opt("warmup", "--warmup", "Warmup beim Start",
        "aus: etwas schnellerer Start, dafür dauert die erste Anfrage länger.",
        "Führt beim Start einen leeren Durchlauf aus.",
        kind="toggle", off_flag="--no-warmup", default="an", speed=1,
        speed_note="Ändert nur, wann die einmalige Wartezeit anfällt, nicht das spätere Tempo."),
    Opt("webui", "--webui", "Web-UI", "aus: nur noch API, die Weboberfläche fehlt.",
        "Schaltet die eingebaute Weboberfläche ein oder aus.",
        kind="toggle", off_flag="--no-webui", default="an"),
    Opt("metrics", "--metrics", "Prometheus-Metriken", "Für Monitoring-Werkzeuge. Für normale Nutzung nicht nötig.",
        "Stellt den Endpunkt /metrics bereit.", kind="flag", default="aus"),
    Opt("props", "--props", "POST /props erlauben", "Erlaubt das Ändern von Servereinstellungen über die API.",
        "Schaltet Änderungen über POST /props frei.", kind="flag", default="aus"),
    Opt("slots", "--slots", "Slots-Endpunkt", "Für Monitoring. Der Speedtest prüft damit, ob der Server frei ist.",
        "Stellt den Endpunkt /slots bereit.", kind="toggle", off_flag="--no-slots", default="an"),
    Opt("timeout", "-to", "Timeout (s)", "Nur bei Abbrüchen sehr langer Antworten erhöhen.",
        "Lese- und Schreib-Timeout des Servers.", pattern=INT, default="3600"),
    Opt("threads_http", "--threads-http", "HTTP-Threads", "Nur bei vielen gleichzeitigen Verbindungen wichtig.",
        "Threads für HTTP-Anfragen. Sie rechnen nicht am Modell.", pattern=INT, default="-1 = automatisch"),
    Opt("log_file", "--log-file", "Log-Datei", "Speichert das Log zusätzlich in einer Datei.",
        "Pfad der Log-Datei."),
    Opt("verbosity", "-lv", "Log-Stufe",
        "Mehr Details im Log. Stufe 4 zeigt zum Beispiel die Trefferquote des MoE-Caches.",
        "0 allgemein, 1 Fehler, 2 Warnungen, 3 Info, 4 Trace, 5 Debug.",
        kind="choice", values=("", "0", "1", "2", "3", "4", "5"), default="3"),
]

TABS = {
    tr("Start"): _by_impact(_START),
    tr("GPU & Speicher"): _by_impact(_GPU),
    tr("Draft-Modell & N-Gram"): _by_impact(_DRAFT),
    tr("Sampling"): _by_impact(_SAMPLING),
    tr("Chat & Server"): _by_impact(_CHAT),
}
ALL_OPTS = [opt for opts in TABS.values() for opt in opts]
DEFAULTS = {"ctx_size": "32768", "spec_type": "auto", "fit_target": "256", "host": "127.0.0.1", "port": "8080"}
