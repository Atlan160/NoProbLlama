<img src="noprobllama.png" alt="" width="96" align="right">

# NoProbLlama

*No problem, Llama.*

[English](README.md) | **Deutsch**

NoProbLlama holt mehr aus deinen lokalen KI-Modellen heraus. Statt einzelne Startoptionen von Hand auszuprobieren, testest du sie systematisch: Der Assistent **Modell optimieren** misst die Kontextgröße und die wichtigsten Parameter der Reihe nach, zeigt dir das Tempo als Kurven und führt dich so zu den Einstellungen, mit denen dein Modell auf deiner Grafikkarte möglichst schnell und gut läuft. Die beste Kombination speichert er als Profil.

![Beispiel für Modell optimieren: Prompt- und Antworttempo mit den gewählten Einstellungen durchgezogen, die Messung vom Anfang gestrichelt, rechts die Auswahl der Kontextgröße](Bilder/ergebnis.png)

**Beispiel:** Qwen3.6 35B-A3B, ein MoE-Modell, auf einer RTX 4070 mit 12 GB. Gestrichelt sind die Ausgangswerte, durchgezogen das Ergebnis von **Modell optimieren**. Bei 110K Kontext antwortet das Modell mit 46,2 statt 29,8 Tok/s und liest den Prompt mit 762 statt 140 Tok/s ein, ohne Abstriche bei der Qualität.

NoProbLlama ist eine Windows-Oberfläche für [llama.cpp](https://github.com/ggml-org/llama.cpp). Das Programm schätzt außerdem den Speicherbedarf schon vor dem Start. Zum Chatten bringt es ein eigenes Fenster mit, das ohne Browser auskommt und dadurch VRAM spart. Und sobald der Server läuft, kannst du das Modell direkt in OpenCode nutzen.

![Hauptfenster mit Modellauswahl, VRAM-Schätzung, Knöpfen und Einstellungen](Bilder/hauptfenster.png)

## Wofür das gut ist

Auf einer Grafikkarte mit 8 bis 16 GB entscheiden oft wenige hundert MiB darüber, ob ein Modell flüssig läuft. Rutscht ein Teil davon in den Arbeitsspeicher, bricht das Tempo stark ein. Dazu kommt, dass `llama-server` rund hundert Startoptionen hat und es vom Modell abhängt, welche davon etwas bringen.

NoProbLlama beantwortet vor allem fünf Fragen:

- **Welche Einstellungen sind für mein Modell die schnellsten?** Das misst der Assistent Modell optimieren.
- **Passt das Modell mit diesem Kontext in meinen VRAM?** Das siehst du schon vor dem Start.
- **Wie viel Tempo kostet mich mehr Kontext?** Das misst der Kontext-Test.
- **Wie bleibt möglichst viel VRAM und Kontext für das Modell übrig?** Dafür gibt es das schlanke Chatfenster.
- **Wie nutze ich das Modell in OpenCode?** Modell wählen, Start drücken, fertig.

## Funktionen

### Modell optimieren

Den Assistenten startest du mit dem Knopf **Modell optimieren** in der oberen Leiste. Links steht bei jedem Schritt, was der Parameter bedeutet.

1. **Kontextgröße (`-c`):** Du gibst an, in welchem Bereich gemessen wird, zum Beispiel von 8k bis 260k. Das Programm verteilt darin so viele Messpunkte, wie du einstellst (2 bis 15, vorgegeben 7), einer davon liegt an der geschätzten VRAM-Grenze. Der Bereich wird gegen das Maximum des Modells geprüft: Liegt „Bis“ darüber, misst das Programm nur bis zum Maximum und sagt dir das. Danach siehst du das Tempo und wählst die Größe, die du nutzen möchtest. Vorgewählt ist die größte ohne merklichen Tempoverlust.
2. **Parameter ohne Einfluss auf die Qualität:** Das Programm misst sie der Reihe nach. Beim Micro-Batch entscheidest du, die übrigen wählt es selbst:
   - `-ub`: Größere Micro-Batches lesen Prompts schneller ein, brauchen aber mehr VRAM, und der Gewinn wird mit jedem Schritt kleiner. Vorgewählt ist der kleinste Wert, der fast so schnell einliest wie der beste, ohne dass das Antworttempo leidet. Du kannst einen anderen anklicken, etwa wenn dir 1.000 Tok/s beim Einlesen reichen und der VRAM lieber an den Experten-Cache gehen soll. Dabei helfen zwei Spalten: „VRAM mehr“ zeigt, was ein Wert gegenüber dem kleinsten zusätzlich braucht, „Prompt je 100 MiB“, wie viel schneller er pro 100 MiB mehr einliest als der nächstkleinere. Bei Qwen4 35B-A3B mit 256K Kontext brachte 512 noch +116 Tok/s je 100 MiB, 1024 +90 und 2048 schon −22. Zwischenwerte wie 640 oder 768 trägst du unter der Tabelle ein, sie werden nachgemessen und reihen sich ein. Der Schritt kommt vor den Experten, weil der Rechenpuffer des Micro-Batch VRAM belegt und so die Grenze für die Experten mitbestimmt. Passt ein MoE-Modell nicht ganz in den VRAM, liegen beim Messen alle Experten im RAM, damit kein Micro-Batch in den Überlauf gerät. Läuft schon 256 über, halbiert der Schritt den Micro-Batch bis hinunter zu 32, aber nur, solange ein kleinerer Micro-Batch den Überlauf laut der gemessenen Steigung beheben kann. Bei Caveling 2 mit 171K Kontext brauchte selbst `-ub 32` noch 17,3 GB bei 11,4 GB freiem VRAM. Der Überlauf lag dort nicht am Micro-Batch, und die drei Messungen mit 128, 64 und 32 entfallen jetzt.
   - `-ncmoe`, nur bei MoE-Modellen: Zuerst misst das Programm einen sicheren Wert über der Schätzung. Aus dessen VRAM-Verbrauch und der Größe jeder Expertenschicht rechnet es die Grenze aus, an der Modell, Kontext und Micro-Batch gerade noch in den VRAM passen, und misst dort und zwei Schichten darüber. Mit der gemessenen Steigung pro Schicht tastet er sich danach an die echte Grenze heran. Bei Loop-Modellen wie Inkling 2 kosten die geloopten Schichten auf der GPU kaum VRAM, weil llama.cpp ihre Experten sonst ohnehin in den Rechenpuffer kopiert. Bei Inkling 2 Mini GSQ-RCO Q2_K_XL mit 128K Kontext brachte das 47,5 statt 34,2 Tok/s bei gleichem VRAM. Weniger Schichten im RAM würden den VRAM überlaufen lassen: Windows legt den Rest dann ohne Fehlermeldung in den RAM, und das Tempo bricht ein. Solche Punkte markiert der Schritt und wertet sie nicht. Passt das Modell nicht ganz in den VRAM, misst er auch, alle Experten in den RAM zu legen (`-cmoe`), ohne und mit Experten-Cache (`--moe-cache-mib`), dessen Größe sich aus dem danach freien VRAM ergibt. Gewählt wird das höchste Antworttempo, bei fast gleichem Tempo der Wert mit weniger VRAM. Bei Kolibri 1.1 IQ4_XS mit 16K Kontext auf 12 GB lief der alte Wert `-ncmoe 32` über (27 Tok/s, Einlesen 169 Tok/s). Der Schritt maß 41 mit 51,7 Tok/s und wählte `-cmoe` mit 6912 MiB Cache: 76,5 Tok/s, Einlesen 2267 Tok/s. Ist der Cache mindestens 10 % schneller als ohne, misst der Schritt danach seine Trefferquote, also wie oft die Grafikkarte einen gebrauchten Experten schon im Cache findet. Dafür schreibt llama.cpp mit `LLAMA_MOE_CACHE_TRACE` auf, welche Experten jedes Token wählt, während das Modell vier gemischte Aufgaben aus Code, Deutsch und Englisch beantwortet. Diese Aufzeichnung läuft danach durch eine Nachbildung der Cache-Logik aus `scripts/moe-cache-tune.py` von llama.cpp, für viele Cache-Größen bis zu allen Experten. Danach misst der Schritt bis zu zwei größere Caches echt: die Größe für 90 % Treffer und den größten, der Platz hat. Damit sie Platz haben, laufen diese Messungen bei 16K Kontext, deine Kontextwahl bleibt. Das dauert etwa fünf Minuten. Bei Qwen4 35B-A3B Q4_K_S traf der Cache mit 2816 MiB 80 % (58,9 Tok/s), mit 5376 MiB 91 % (71,5 Tok/s) und mit 7424 MiB 95 % (78,7 Tok/s). Ein größerer Cache bringt dort also noch gut ein Drittel mehr Tempo, den Platz dafür nimmt bei 256K Kontext der KV-Cache. Liegt die Quote schon bei 90 % oder mehr, lohnt mehr Cache kaum noch. Bei 30 % oder weniger lädt er fast ständig nach, dann hilft eher eine kleinere Quantisierung. Die ganze Kurve steht in `experten_cache.txt` im Ordner des Laufs. Bei Loop-Modellen wie Inkling 2, deren mittlere Schichten pro Token mehrmals laufen, misst der Schritt stattdessen `-ot`: In den RAM kommen zuerst die Experten der äußeren Schichten, die geloopten bleiben möglichst im VRAM. Bei Inkling 2 Mini (Q4_K_M) auf 12 GB brachte das 34,6 statt 27,4 Tok/s gegenüber `-ncmoe` mit gleich vielen Schichten. Passen nicht einmal die geloopten Schichten ganz in den VRAM, misst der Schritt zusätzlich ohne Op-Offload (`--no-op-offload`, in der Tabelle „CPU rechnet“). Mit Op-Offload kopiert llama.cpp die Experten geloopter Schichten im RAM in den Rechenpuffer, das kostet so viel VRAM wie die Schichten selbst. Ohne rechnet die CPU sie, und der frei gewordene Platz geht an Loop-Schichten auf der GPU. Bei Caveling 2 Mini Q4_K_M mit 171K Kontext sank der Bedarf mit allen Experten im RAM von 16,2 auf 8,6 GB, und mit 4 Loop-Schichten auf der GPU stieg das Tempo von 19,3 auf 24,7 Tok/s. Lange Prompts liest die CPU dann langsamer ein (Inkling 2 Q2_K_XL: 198 statt 357 Tok/s). Fast gleich schnelle Punkte, die den Prompt deutlich langsamer einlesen, wählt der Schritt deshalb nicht. Einen Experten-Cache misst er bei Loop-Modellen nicht: Bei Caveling 2 bremste er (13,2 statt 18,3 Tok/s). Liegen Experten im RAM und ist der Lademodus leer, startet das Programm llama-server mit `-lm none`, sofern die Experten mit 4 GB Reserve in den freien RAM passen. Dann liegen sie vom Start an fest im RAM, statt erst bei Benutzung aus der Datei gelesen und bei Speicherdruck wieder verworfen zu werden. Bei Kolibri IQ4_XS blieb das Tempo so gleichmäßig bei 30 Tok/s, mit mmap schwankte es je nach Speicherlage zwischen 24 und 33 Tok/s.
   - `-t`, nur wenn ein Teil des Modells auf der CPU rechnet (Experten im RAM oder ein Modell, das nicht ganz in den VRAM passt): Gemessen werden automatisch und mehrere Thread-Zahlen. Automatisch bleibt, solange nichts mindestens 2 % schneller ist. Vor dem Start lässt sich der Schritt abwählen, bei MoE-Modellen ist er von vornherein abgewählt, weil er dort wenig bringt.
   - `--spec-type`: Gemessen werden neuer und wiederholter Text. Gewählt wird das Schnellste bei wiederholtem Text, das neuen Text höchstens 5 % kostet. Gehört ein Draft zum Modell (MTP-Layer im Modell, MTP-Kopf oder Draft-Modell wie DSpark), ist er von Anfang an aktiv. So steckt sein VRAM schon in den Messungen von Micro-Batch und Experten, und die Verteilung läuft später nicht über. Dieser Schritt vergleicht ihn dann mit `none` und N-Gram.
   Bei jedem Messpunkt liest das Programm aus dem Log von llama-server, wie viel VRAM der Server anlegt: Gewichte, KV-Cache, Rechenpuffer und Draft, dazu der Experten-Cache. Ist das mehr, als vor dem Start frei war, steht der Punkt als „VRAM übergelaufen“ in der Tabelle und zählt nicht als Ergebnis, denn Windows legt den Rest still in den RAM und das Tempo bricht ein. Bei Inkling 2 wächst etwa der Rechenpuffer mit Micro-Batch mal Kontext: Bei 256K und `-ub 1024` wollte llama.cpp 57 GB anlegen.
3. **Parameter, die die Qualität beeinflussen können (freiwillig):** `-ctk` und `-ctv`. Hier entscheidest du selbst, was du misst und welchen Wert du nimmst. Willst du keine Qualitätseinbußen riskieren, überspringst du diesen Teil einfach.
   Warum überhaupt ein kleinerer KV-Cache? Am Tempo ändert er kaum etwas, das zeigen auch die Tempo-Messungen für K und V. Er belegt aber weniger VRAM: Mit q8_0 braucht der Kontext etwa halb so viel Platz wie mit f16, mit q4_0 etwa ein Viertel. Den frei gewordenen VRAM kannst du für mehr Kontext nutzen, oder mehr vom Modell passt auf die Grafikkarte. Bei MoE-Modellen sind das zusätzliche Experten, und dann antwortet das Modell oft deutlich schneller. Weil die Experten schon vor diesem Teil verteilt werden, speicherst du dafür das Profil und startest **Modell optimieren** noch einmal.
   Wie stark ein Typ die Antworten verändert, prüft der Schritt **KV-Qualität**. Das Modell liest mit `llama-perplexity` drei Abschnitte zu je 16K Tokens aus Anleitung und Code dieses Programms. Im ersten Durchgang stehen K und V auf f16, danach folgen bf16, q8_0 und auf Wunsch q4_0. Die KL-Divergenz zeigt, wie weit die Wahrscheinlichkeiten für das nächste Token vom ersten Durchgang abweichen. Als Maßstab dient bf16: Es quantisiert nicht, sondern rundet nur etwas gröber. Was nicht stärker abweicht, verändert die Antworten nicht mehr als gewöhnliches Rechenrauschen. Die Tabelle zeigt außerdem, wie viel VRAM jeder Typ bei der gewählten Kontextgröße spart, und empfiehlt den sparsamsten Typ ohne Qualitätsverlust. Die Bewertung steht danach auch neben jedem Wert in den Tempo-Schritten. Bei Qwen4 35B-A3B, Kolibri 1.1 und Nanbeige 4.3 lag q8_0 für K und V auf dem Niveau von bf16, bei Nanbeige lag q4_0 deutlich darüber. Der Test dauert je nach Modell 10 bis 25 Minuten und braucht vorübergehend einige GB Platz für die Vergleichsdatei.
4. **Ergebnis:** Zum Schluss misst das Programm die Kontextgrößen noch einmal, diesmal mit allen gewählten Einstellungen. Das Diagramm zeigt diese Messung als durchgezogene Linie und die vom Anfang gestrichelt in einem dunkleren Ton, bei denselben Kontextgrößen. Fehlt am Anfang eine Größe, etwa eine neue VRAM-Grenze nach kleineren KV-Typen, misst das Programm sie mit den Ausgangswerten nach. So siehst du für jede Kontextgröße, was deine Einstellungen bringen. Rechts wählst du die Größe, darunter stehen der Startbefehl und der Knopf zum Speichern als Profil mit dem Namen des Modells. Das Profil steht danach auch im Hauptfenster bereit. Gemessen werden alle Größen vom Anfang, das dauert ein paar Minuten.

Das Beispiel ganz oben zeigt das MoE-Modell Qwen3.6 35B-A3B (Q6_K) auf einer RTX 4070 mit 12 GB, der Qualitätsteil ist übersprungen. Mit den Ausgangswerten bricht das Tempo oberhalb von 47K Kontext ein. Mit `-ncmoe 30`, `-ub 2048` und `ngram-mod` hält die Antwort dagegen bis 110K bei rund 46 Tok/s. Bei 110K steigt sie von 29,8 auf 46,2 Tok/s und das Einlesen von 140 auf 762 Tok/s, bei 81K von 36,1 auf 46,1 und von 147 auf 1.105 Tok/s. Dafür geht keine Qualität verloren. Ganz oben bei 262K ist die Ausgangsmessung bei der Antwort etwas schneller. Dort hatte am Anfang jede Kontextgröße ihre eigene Verteilung der Experten, das Ergebnis nutzt dagegen fest `-ncmoe 30`.

Auch die einzelnen Schritte können viel zeigen. Im selben Lauf hob `-ncmoe 30` statt 28 das Einlesen bei 81K von 278 auf 545 Tok/s und die Antwort von 31,4 auf 46,3 Tok/s. `-ub 2048` statt 512 verdoppelte das Einlesen danach noch einmal auf 1.095 Tok/s. In einem Lauf mit Hermes 4 14B stieg das Tempo bei wiederholtem Text mit `ngram-simple` von 53 auf 1.011 Tok/s, neuer Text wurde dadurch nicht langsamer. In einem anderen Lauf mit Hermes 3 8B (Q6_K) fiel die Antwort bei 47K Kontext mit `-ctk f16` auf 1,9 Tok/s, mit `q8_0` waren es 67 Tok/s.

**Gut zu wissen:**

- Über die Liste links kannst du jederzeit zu einem früheren Schritt zurückgehen und dort einen anderen Wert anklicken. Kommst du danach zum Ergebnis zurück, wird es mit der neuen Auswahl neu gemessen. Die Zwischenschritte wiederholt das Programm dabei nicht. Ihre Empfehlungen können sich aber verschieben, wenn eine Änderung mehr oder weniger VRAM freilässt. Dafür gibt es in jedem früheren Schritt den Knopf **Ab hier neu messen**, der alle späteren Schritte noch einmal misst.
- Jeder Schritt speichert sein Diagramm und die Messwerte sofort in `kontext_tests/optimierung/`. Auch nach einem Abbruch bleibt das Gemessene erhalten. Im Reiter **Optimierungs-Historie** kannst du dir jeden früheren Lauf ansehen: Lauf wählen, dann Schritt für Schritt durch alle Messungen klicken, vom Kontext über `-ub` und Spekulation bis zum Ergebnis. Von dort lässt sich ein Lauf auch als Profil übernehmen oder löschen. Ein Lauf mit seinen Messwerten braucht nur ein paar KB, dazu kommen die Diagramme. Fortsetzen lässt sich ein Lauf weiterhin über **Modell optimieren**.
- Läuft gerade ein Server, wird er für die Messungen beendet und danach wieder gestartet.
- Jeder Messpunkt lädt das Modell neu. In den Tests dauerte ein vollständiger Lauf mit Hermes 4 knapp 10 Minuten, mit einem 26 GB großen MoE-Modell und gekürzter Kontextliste gut 12 Minuten. Die Zeit für deine Entscheidungen kommt jeweils dazu. Inzwischen enden Einlesen und Antwort nach je etwa 10 Sekunden. So kostet auch ein Punkt, an dem der VRAM überläuft und das Einlesen sonst über eine Minute dauert, kaum mehr Zeit als die übrigen. Das Ergebnis im Beispiel oben brauchte für 8 Kontextgrößen knapp 5 Minuten. Die Spalte **Laden · Prompt · Antwort s** zeigt für jeden Punkt, wohin seine Zeit geht. Bei großen Modellen ist meist das Laden der größte Teil. Ein Messpunkt wärmt das Modell zuerst mit einem kurzen Prompt auf, misst dann die Antwort und liest den langen Prompt zuletzt ein. So wird der Server gleich danach beendet und niemand wartet, bis er den angefangenen Batch zu Ende gerechnet hat.
- Jeder Punkt wird nur einmal gemessen. Unterschiede von wenigen Prozent können also auch Zufall sein.
- Das Abschreiben von Code zeigt den besten Fall für `--spec-type`. Im Alltag fällt der Gewinn kleiner aus, weil sich Text dort seltener genau wiederholt.

### Parameter von Hand einstellen

- **Alle wichtigen Optionen:** 95 Optionen von `llama-server` in 5 Reitern, die wirkungsvollsten stehen jeweils oben.
- **Bewertung jeder Option:** Punkte zeigen, wie stark sie sich auf Tempo, Qualität und Speicher auswirken kann. Das `?` daneben erklärt die Option. Die Punkte sind Richtwerte und keine Messungen für jedes einzelne Modell.
- **Modelldaten:** Das Programm liest Schichten, Experten und Kontextgrößen direkt aus der GGUF-Datei, ohne das Modell zu laden.
- **Automatische Vorschläge:**
  - Das spekulative Dekodieren (`--spec-type auto`) wird passend zum Modell gewählt.
  - Bei MoE-Modellen berechnet das Programm, wie viele Expertenschichten in den VRAM passen. Den Vorschlag übernimmst du per Knopfdruck.
- **Warnungen:** Das Programm warnt zum Beispiel vor fehlenden Modellteilen, wirkungslosen Optionen, einem Kontext über dem Trainingswert oder einem Server im Netzwerk ohne API-Key.
- **Profile:** Einstellungen lassen sich speichern und wieder laden. Den fertigen Startbefehl kannst du jederzeit kopieren.

### Speicherbedarf abschätzen

- **VRAM-Schätzung:** Sie zählt Modell, Kontext und Zusatzbedarf zusammen und vergleicht die Summe mit dem freien VRAM. Außerdem zeigt sie, bis zu welcher Kontextgröße alles passt. Beim Kontext berücksichtigt sie die eingestellten Datentypen (zum Beispiel `-ctk q8_0`).
- **Kontext-Tabelle:** Sie zeigt für das gewählte Modell, wie viel Speicher verschiedene Kontextgrößen belegen.
- **VRAM-Prüfung:** Sie zeigt, welche Programme gerade Grafikspeicher belegen und wie viel davon frei werden kann. Programme beendet sie nicht, das bleibt dir überlassen.

Die Schätzung kann danebenliegen: In den bisherigen Messungen waren es bis zu etwa 300 MiB, bei MoE-Modellen auch mehr.

### Einzelne Messungen

![Kontext-Test: Prompt-Tempo und Antworttempo über sechs Kontextgrößen, mit Messwerten und der geschätzten VRAM-Grenze](Bilder/kontext_test.png)

Das Beispiel zeigt Hermes 4 14B (IQ4_XS) auf einer RTX 4070 mit 12 GB: Bis etwa 26.600 Tokens Kontext bleibt das Antworttempo bei rund 58 Tok/s. Darüber wird der VRAM knapp, und bei 40.960 Tokens sind es nur noch 29,2 Tok/s.

- **Speedtest:** Du startest ihn mit dem Knopf im gleichnamigen Reiter. Er misst am laufenden Server, wie schnell das Modell einen Prompt von bis zu 8.000 Tokens einliest und wie schnell es antwortet. Einlesen und Antwort enden nach je etwa 10 Sekunden, der ganze Test dauert also meist 10 bis 25 Sekunden. Die Ergebnisse werden im Verlauf gespeichert.
- **Kontext-Test:** Er startet den Server für jede gewählte Kontextgröße neu und misst beide Werte. Einlesen und Antwort enden nach je etwa 10 Sekunden, weil sich das Tempo bis dahin eingependelt hat. Das Ergebnis erscheint als zwei Diagramme übereinander und wird als Bild gespeichert. So siehst du, ab welcher Kontextgröße das Tempo einbricht.

### Eigenes Chatfenster

![Chatfenster mit Kontextbalken, eingeklappten Gedanken und Knopf zum Kompaktieren](Bilder/chat.png)

Zum Chatten brauchst du weder einen Browser noch einen Coding-Agenten. Das Chatfenster spricht direkt mit dem Server und spart dadurch gleich doppelt:

- **VRAM:** Ein Browser belegt Grafikspeicher. In einer Messung waren es bei Chrome mit allen offenen Tabs 140 bis 205 MiB, für das Chatfenster meldet Windows 0 MiB. Das lohnt sich vor allem auf kleinen Karten, wenn das Modell knapp passt und du den Browser dafür ganz schließt. Das Antworttempo war mit und ohne Fenster gleich.
- **Kontext:** Coding-Agenten wie OpenCode oder Open Interpreter schicken mit jeder Nachricht ihre Anweisungen und Werkzeugbeschreibungen mit. Bei OpenCode waren schon nach der ersten Nachricht 7.000 bis 8.000 Tokens belegt. Bei einem Kontext von 8.192 Tokens bleibt da kaum noch etwas übrig. Im Chatfenster kostet eine kurze erste Frage rund 30 Tokens.

Außerdem kannst du im Chatfenster:

- Antworten mitlesen, während sie entstehen, mit Markdown, Tabellen und Codeblöcken zum Kopieren
- Formeln lesen (als Unicode-Text, nicht als echten Formelsatz)
- das Nachdenken in Stufen einstellen und die Gedanken bei Bedarf aufklappen
- Textdateien anhängen und Bilder, wenn das Modell sie lesen kann. Dafür braucht es einen Multimodal-Projektor (`--mmproj`). Der Projektor liegt im RAM, damit der VRAM für das Modell frei bleibt. Bilder gehen trotzdem, das Einlesen dauert nur etwas länger. Mit dem Häkchen „in den VRAM“ liest er Bilder schneller. Brauchst du gar keine Bilder, setze „nicht laden“: Die Datei bleibt eingetragen, wird aber nicht geladen.
- Nachrichten bearbeiten, Antworten neu erzeugen, einen System-Prompt setzen und die Schriftgröße ändern
- Fragen **diktieren** (standardmäßig aus): Mit dem Schalter **Diktieren** erscheint ein Knopf zum Aufnehmen. whisper.cpp schreibt die Aufnahme ab, und der Text landet im Eingabefeld, wo du ihn vor dem Senden noch ändern kannst. Whisper läuft nur während der Erkennung und belegt sonst keinen VRAM.
- das Eingabefeld für längere Texte größer ziehen und darin scrollen
- den belegten Kontext als farbigen Balken mit genauen Zahlen ablesen
- den Chat **kompaktieren:** Auf Knopfdruck fasst das Modell den bisherigen Chat zusammen, und ein Hinweis zeigt dir, wann sich das lohnt. Der alte Verlauf bleibt lesbar, und du kannst den Schritt rückgängig machen. Eine Zusammenfassung kann Details verlieren oder verfälschen, ein Blick hinein lohnt sich also.

### System-Prompt für alle Programme

Im Reiter **Chat & Server** kannst du unter **System-Prompt (Datei)** eine Text- oder Markdown-Datei angeben, ähnlich einer CLAUDE.md. Ihr Inhalt steht dann vor jedem Gespräch, im Chatfenster genauso wie in der WebUI und in OpenCode. llama-server hat dafür keine eigene Option. NoProbLlama baut den Text deshalb beim Start in die Chatvorlage des Modells ein. Schickt ein Programm selbst einen System-Prompt mit, folgt dieser direkt dahinter. Änderungen an der Datei gelten nach einem Neustart des Servers.

### OpenCode anbinden

Sobald der Server läuft, kannst du das Modell in OpenCode nutzen, ohne die Konfiguration selbst anzupassen. NoProbLlama trägt den Server als Anbieter in `~/.config/opencode/opencode.json` ein und setzt dabei die Kontextgröße und ein passendes Ausgabelimit. Deine übrigen Einträge bleiben unverändert, und die vorherige Datei wird als `.bak` gesichert. Ist OpenCode Desktop gerade geöffnet, übernimmt es die Änderung ohne Neustart.

### Sprache

Die Oberfläche gibt es auf Deutsch und Englisch. Beim ersten Start richtet sie sich nach der Sprache von Windows: Deutsch auf einem deutschen Windows, sonst Englisch. Umstellen kannst du sie oben rechts im Hauptfenster unter **Sprache / Language**. Das Programm startet dafür neu.

Eine weitere Sprache fügst du so hinzu: Kopiere `lang/en.json`, nenne die Kopie nach dem Sprachcode (zum Beispiel `lang/fr.json`) und übersetze die Werte. Die deutschen Schlüssel bleiben unverändert, und Platzhalter wie `{name}` müssen erhalten bleiben. Die Datei erscheint beim nächsten Start von selbst in der Auswahl. Was noch nicht übersetzt ist, zeigt das Programm auf Deutsch.

Die Testtexte der Messungen bleiben in jeder Sprache gleich, damit die Ergebnisse vergleichbar sind.

## Voraussetzungen

- **Windows.** Getestet mit Windows 11. Das Programm nutzt Windows-Funktionen und läuft deshalb nicht auf anderen Systemen.
- **Python 3 mit Tkinter.** Getestet mit Python 3.13.
- **llama.cpp** als [Windows-Release](https://github.com/ggml-org/llama.cpp/releases): bei NVIDIA-Karten mit CUDA-Laufzeit, bei AMD-Karten zum Beispiel als Vulkan-Build. Getestet mit den Builds 12054 und 12323 (CUDA). In neueren Builds können sich Optionen ändern. Mit **Aktualisieren…** neben dem llama.cpp-Ordner lädt das Programm die neueste Version von GitHub, prüft die Prüfsumme und legt sie neben die bisherige, die erhalten bleibt. Die Variante richtet sich nach der Grafikkarte: CUDA für NVIDIA, Vulkan für AMD und Intel, sonst die Version für den Prozessor. Ist schon eine Variante eingestellt, etwa ROCm für eine neuere Radeon-Karte, bleibt es bei ihr.
- **Modelle** im GGUF-Format.
- **[Strata](https://github.com/Niko1221/Strata)** (optional): **Strata starten** führt das Startskript aus, das Strata anlegt (`run-<modell>.bat`, beim ersten Klick auswählen, mit **…** daneben ändern). Die Einstellungen bleiben in Stratas eigener Konfiguration, die Ausgabe erscheint im Log, und **Web-UI öffnen** führt zu Stratas Seite. Optimieren und Kontext-Test sind gesperrt, solange Strata läuft, weil es VRAM belegt.
- **whisper.cpp** (optional) zum Diktieren: der [Windows-Release](https://github.com/ggml-org/whisper.cpp/releases), bei NVIDIA-Karten die CUDA-Variante, dazu ein Modell wie `ggml-large-v3-turbo-q8_0.bin`. Erwartet wird `whisper-cli.exe` unter `%LOCALAPPDATA%\Programs\whisper.cpp` und das Modell im Modell-Ordner unter `whisper\`. Getestet mit Build b5454.
- **matplotlib** (optional) für die Diagramme. Ohne das Paket laufen alle Messungen trotzdem, die Werte stehen dann nur in der Tabelle.

```bash
py -m pip install matplotlib
```

Entwickelt und getestet wurde NoProbLlama mit einer RTX 4070 mit 12 GB, vor allem mit Hermes 3, Hermes 4 und Qwen. Andere NVIDIA-Karten sollten genauso laufen. AMD-Karten sind bisher nicht auf echter Hardware geprüft. Das Programm steuert zwar nur `llama-server` an, ohne `nvidia-smi` fehlen aber die Gesamtwerte in der VRAM-Prüfung und die VRAM-Werte in den Messungen. Bei mehreren Grafikkarten rechnet die Schätzung mit dem ersten gemeldeten Gerät.

## Start

```bash
git clone https://github.com/Atlan160/NoProbLlama.git
```

1. Doppelklicke auf `Run_NoProbLlama.bat`.
2. Wähle oben den llama.cpp-Ordner und den Modell-Ordner.
3. Wähle ein Modell aus und sieh dir die VRAM-Schätzung an.
4. Drücke **Modell optimieren**, um passende Einstellungen zu finden. Du kannst auch direkt **Start** drücken und danach **Chat** oder **Web-UI öffnen** nutzen.

## Wo deine Daten liegen

Alles bleibt auf deinem Rechner, im Programmordner:

| Datei | Inhalt |
|---|---|
| `llama_starter_config.json` | Pfade, Profile, Messwerte, Sprache |
| `llama_chats.json` | Deine Chats im Klartext |
| `kontext_tests/` | Bilder der Kontext-Tests und Ergebnisse von Modell optimieren |

Diese Dateien stehen in der `.gitignore` und landen nicht im Repository.

## Dateien im Projekt

| Datei | Aufgabe |
|---|---|
| `noprobllama.py` | Hauptfenster, Serverstart, Schätzungen, Messungen |
| `llama_optimize.py` | Assistent Modell optimieren |
| `llama_chat.py` | Chatfenster |
| `llama_options.py` | Optionen von `llama-server` mit Bewertung und Erklärung |
| `llama_plot.py` | Diagramme der Messungen |
| `llama_lang.py` | Sprachauswahl und Übersetzung |
| `llama_dictate.py` | Aufnahme und Erkennung fürs Diktieren |
| `llama_kvq.py` | KV-Qualität im Optimierer: KL-Divergenz der KV-Cache-Typen mit `llama-perplexity` |
| `llama_loop.py` | Loop-Modelle: Reihenfolge des Auslagerns und `-ot`-Ausdruck |
| `llama_update.py` | llama.cpp-Update von GitHub, passend zur Grafikkarte |
| `llama_strata.py` | Strata starten und beenden |
| `lang/en.json` | Englische Texte |

## Lizenz

[MIT](LICENSE): Du darfst das Programm frei nutzen, verändern und weitergeben. Der Copyright-Hinweis mit dem Namen des Autors muss dabei erhalten bleiben.
