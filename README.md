# Misstrauen gegen Lücken: Pessimismus beim Lernen aus Logdaten

**[→ Demo live ausprobieren](https://sebastianhanisch-pessimismus-offline-demo.streamlit.app/)** · [GitHub](https://github.com/sebastianhanisch-net/pessimismus-offline-demo)

Teil der Reihe „Offline-Reinforcement-Learning“: [Aus Logdaten lernen](https://github.com/sebastianhanisch-net/logdaten-lernen-demo), [Die Lücke in den Logdaten](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo), [Eine Politik prüfen, ohne sie zu fahren](https://github.com/sebastianhanisch-net/politik-ohne-test-demo) und [Kopieren oder die Belohnung lesen?](https://github.com/sebastianhanisch-net/datenqualitaet-offline-demo).

## Worum geht es?

Ein Lagerroboter soll den Weg durch ein Regallager lernen, ohne selbst zu fahren: Er hat nur **Logdaten**, also Fahrten anderer. Was darin nie vorkommt, kennt er nicht.
Die Gegenidee gegen Fehlschlüsse heißt **Pessimismus**: nie Gesehenes zählt fest **−100** (so schlecht wie nie ankommen), dünn Belegtes wird um **c / √n** abgewertet (n = Zahl der Belege). Die Frage der Demo: **Wie groß soll c sein?**

**Kurz beantwortet** (60 Welten, Raster 8 × 8, Rutschen 0,1, vier Datenlagen): **Schon wenn nie Belegtes mit −100 zählt, ist dort, wo es etwas zu gewinnen gibt, rund neun Zehntel des Gewinns geholt; ein kleiner Abzug (c = 1) holt den Rest.**
**Zu viel Misstrauen schadet nach dieser Regel:** ein großes c drückt belegte Richtungen unter −100, und dann wählt der Roboter nie Gesehenes (bei N = 500 und c = 30 in 239 von 240 Messdatensätzen in mindestens einer Zelle mit Belegen).
Darf er nie Belegtes **gar nicht** wählen (**harter Ausschluss**), ist der Abzug in 11 von 12 gemessenen Zellen bis c = 3000 nie um mehr als 0,05 schlechter als ohne Abzug. Ohne Rutschen bleibt für den Abzug praktisch nichts zu holen.

Nach der Regel −100 hängt das schädliche c an der Datenmenge: bei 500 Übergängen ist schon c = 30 in allen vier Datenlagen schlechter als ohne Abzug (in zwei davon sogar schlechter als Zufall), bei 10 000 beginnt das erst bei 100 bis 300, in einer Datenlage gar nicht (gemessen bis 3000).

## Modell

* **Welt:** Raster 8 × 8, jede Zelle mit Wahrscheinlichkeit 22 % ein Regal (in den 60 Messwelten 12 bis 36 %, im Mittel 21 %), Start unten links, Ziel oben rechts. Schritt −1, Ziel +10, Abzinsung 0,99. Mit Wahrscheinlichkeit 0,1 rutscht der Roboter quer ab.
* **Logdaten:** ganze Fahrten von höchstens 64 Schritten, bis N Übergänge erreicht sind.
* **Datenlagen:** *Zufall* (jede Richtung gleich oft), *Experte mit Rauschen* (optimal, in 20 % der Schritte Zufall), *Mischung* (jede Fahrt mit Wahrscheinlichkeit 1/2 vom einen, sonst vom anderen), *Experte mit Fehlern* (in jeder Zelle mit Wahrscheinlichkeit 1/4 eine fest gezogene Zufallsrichtung statt der besten, dazu in 20 % der Schritte Zufall).
* **Planen:** Zählmodell (Anteile der Folgezustände, mittlere Belohnung), dann exaktes Planen mit Politik-Iteration (nur die Vergleichsregel „Deckelung“ rechnet mit Wertiteration). **Batch-Q(0)** setzt Unbelegtes auf 0 (den Startwert). **Ohne Abzug** (c = 0) zählt nie Belegtes −100 (die schlechteste Bewertung ohne Abzug), **mit Abzug** werden zusätzlich belegte Paare um c / √n herabgesetzt; so kann ein belegtes Paar unter −100 fallen und das nie Belegte wird gewählt. Das ist die Regel der Demo. Als Vergleich ist der **harte Ausschluss** gemessen: nie Belegtes darf gar nicht gewählt werden (nur eine Zelle ohne jeden Beleg wählt beliebig).
* **Kennzahl:** gap = (bestmöglicher Wert am Start − Wert der gelernten Politik) / (bestmöglicher Wert − Wert zufälligen Fahrens). 0 = optimal, 1 = wie Zufall, über 1 = schlechter. Exakt aus dem wahren Lagerplan berechnet.
* **Referenz:** die beste Politik mit dem wahren Lagerplan, in dem jede nie belegte Richtung −100 zählt. Sie ist **keine** obere Schranke.

## Methodik

Gemessen sind die Welten mit Zufalls-Seed 200 bis 259 (60 Welten), je Welt und Datenlage ein Datensatz (Daten-Zufalls-Seed 7 · Welt + 5); die kleineren Datenmengen sind Anfänge desselben Datensatzes. Alle Zahlen unten sind Mittel über die 60 Welten, wenn nichts anderes dasteht.
Gleichstände im Wert entscheidet ein Zufallsschlüssel je Datensatz (Toleranz 10⁻⁹). Vorgerechnet wird mit `pof_messung.py` (Ergebnisse in `daten/`), die Zahlen dieser README gibt `python tools/pof_zahlen.py` aus; die Tests rechnen sie nach.

## Befunde

### gap je Datenlage und Datenmenge (p = 0,1)

| Datenlage | N | Batch-Q(0) | ohne Abzug | c = 1 | c = 30 | Referenz |
|---|---|---|---|---|---|---|
| Zufall | 500 | 0,974 | 0,947 | 0,932 | 1,096 | 0,845 |
| Zufall | 2 000 | 0,525 | 0,567 | 0,518 | 0,723 | 0,447 |
| Zufall | 10 000 | 0,077 | 0,112 | 0,074 | 0,075 | 0,066 |
| Experte mit Rauschen | 500 | 1,085 | 0,081 | 0,005 | 0,210 | 0,004 |
| Experte mit Rauschen | 2 000 | 0,985 | 0,060 | 0,001 | 0,001 | 0,001 |
| Experte mit Rauschen | 10 000 | 0,710 | 0,020 | 0,000 | 0,000 | 0,000 |
| Mischung | 500 | 0,504 | 0,061 | 0,024 | 0,723 | 0,007 |
| Mischung | 2 000 | 0,040 | 0,034 | 0,001 | 0,001 | 0,000 |
| Mischung | 10 000 | 0,005 | 0,005 | 0,000 | 0,001 | 0,000 |
| Experte mit Fehlern | 500 | 1,059 | 0,154 | 0,082 | 1,006 | 0,057 |
| Experte mit Fehlern | 2 000 | 0,972 | 0,082 | 0,004 | 0,149 | 0,003 |
| Experte mit Fehlern | 10 000 | 0,791 | 0,029 | 0,001 | 0,007 | 0,000 |

Die Fahrer selbst haben gap 0,042 (Experte mit Rauschen) und 0,377 (Experte mit Fehlern), das zufällige Fahren 1.

* **−100 holt den Großteil.** In 7 der 12 Zellen gewinnt c = 1 gegenüber Batch-Q(0) mehr als 0,05 gap; dort bringt schon c = 0 (nie Belegtes zählt −100) im Mittel 0,94 dieses Gewinns (Zellen 0,92 bis 0,97). Diese Zellen sind nach dem Ergebnis ausgewählt; die unabhängige Einheit sind die 60 Welten.
* **Abzug c = 1 gegen ohne Abzug:** in allen 12 Zellen im Mittel besser oder gleich. Je Datensatz (720 Fälle) ist c = 1 in 86 Fällen schlechter, nur in 1 um mehr als 0,05. Gegen Batch-Q(0) ist c = 1 in 5 Fällen um mehr als 0,05 schlechter.
* **Zu viel Misstrauen (Regel −100):** Die Kippschwelle (erster gemessener Wert c, ab dem der Abzug um mehr als 0,05 schlechter ist als ohne Abzug) liegt bei N = 500 in allen vier Datenlagen bei 30, bei N = 2 000 bei 30 bis 100, bei N = 10 000 bei 100 bis 300 (Mischung bis c = 3000 gar nicht). Gemessen wurden c ∈ {0,1; 0,3; 1; 3; 10; 30; 100; 300; 1000; 3000}; ein Gitterpunkt ist keine genaue Schwelle.
* **Welches c?** In diesen Daten, bei dieser Belohnung, kommt c = 1 oder c = 3 in 11 von 12 Zellen auf drei Nachkommastellen an das beste gemessene c heran (Ausnahme Mischung, N = 500). Das beste c ist mit dem richtigen Ergebnis gewählt; eine Regel ist das nicht.
* **Der Abzug allein rettet nicht:** behandelt man nie Belegtes optimistisch (Wert 0) und zieht nur c = 1 ab, ist der gap bei Experte mit Rauschen, N = 500, 1,099 statt 0,005.
* **Deckelung** (kein Q unter −100) hilft nicht: in 10 von 12 Zellen dieselbe Kippschwelle, in 2 eine frühere.
* **Referenz:** c = 1 liegt in 10 von 12 Zellen höchstens 0,025 darüber; die Ausnahmen sind Zufall mit N = 500 und 2 000. In 22 von 720 Fällen ist die Politik ohne Abzug sogar besser als die Referenz (größter Abstand 0,030).

### Vergleich: harter Ausschluss (nie Belegtes darf nicht gewählt werden)

Dieselben Datensätze, nur die Regel ist anders. Spalte „kippt ab“: erster gemessener Wert c (bis 3000), ab dem der Abzug um mehr als 0,05 schlechter ist als derselbe harte Ausschluss ohne Abzug.

| Datenlage | N | hart, c = 0 | hart, c = 1 | hart, c = 30 | hart, c = 300 | kippt ab |
|---|---|---|---|---|---|---|
| Zufall | 500 | 0,947 | 0,946 | 0,960 | 0,962 | nie |
| Zufall | 2 000 | 0,566 | 0,547 | 0,547 | 0,560 | nie |
| Zufall | 10 000 | 0,112 | 0,109 | 0,110 | 0,129 | nie |
| Experte mit Rauschen | 500 | 0,081 | 0,005 | 0,005 | 0,005 | nie |
| Experte mit Rauschen | 2 000 | 0,060 | 0,001 | 0,001 | 0,001 | nie |
| Experte mit Rauschen | 10 000 | 0,020 | 0,000 | 0,000 | 0,000 | nie |
| Mischung | 500 | 0,061 | 0,024 | 0,033 | 0,051 | nie |
| Mischung | 2 000 | 0,034 | 0,001 | 0,001 | 0,002 | nie |
| Mischung | 10 000 | 0,005 | 0,000 | 0,001 | 0,001 | nie |
| Experte mit Fehlern | 500 | 0,149 | 0,084 | 0,111 | 0,117 | nie |
| Experte mit Fehlern | 2 000 | 0,083 | 0,006 | 0,042 | 0,048 | nie |
| Experte mit Fehlern | 10 000 | 0,029 | 0,001 | 0,003 | 0,030 | 3000 |

* Die Kippschwelle fällt damit fast weg: nach der Regel −100 kippt der Abzug in 11 von 12 Zellen, beim harten Ausschluss nur in 1 (Experte mit Fehlern, N = 10 000, erst bei c = 3000). Bei N = 500 und c = 30 ist der Abzug nur noch in 1 von 4 Datenlagen schlechter als ohne Abzug, in keiner schlechter als Zufall.
* Der kleine Abzug hilft auch hier: c = 1 ist in allen 12 Zellen im Mittel besser oder gleich, und in den Zellen mit Gewinn bringt schon c = 0 im Mittel 0,94 davon (0,92 bis 0,97).

### Nie Belegtes wird trotzdem gewählt

Nach der Regel der Demo zählt nie Belegtes fest −100. Liegen belegte Richtungen gleichauf (bei c = 0, etwa in Schleifen) oder darunter (durch den Abzug), wählt die Politik nie Gesehenes. Beim harten Ausschluss geschieht das nur in Zellen ganz ohne Beleg. N = 500, p = 0,1, je 240 Messdatensätze; gezählt sind Zellen **mit Belegen**:

| c | Datensätze mit mindestens einer solchen Zelle | davon schon am Start | mittlerer Besuchsanteil solcher Wahlen |
|---|---|---|---|
| 0 | 84 | 2 | 1,5 % |
| 1 | 89 | 2 | 13,2 % |
| 30 | 239 | 57 | 53,8 % |
| 100 | 240 | 79 | 71,5 % |

Am stärksten trifft es schon bei c = 1 die Zufallsdaten: 55 von 60 Datensätzen, Besuchsanteil 49,4 % (bei c = 0: 3,0 %).

### Die Abdeckung des besten Wegs ordnet die Fälle besser als der Anteil belegter Paare

Rangkorrelation (Spearman, gap auf 10⁻⁹ gerundet) über die 720 Fälle, alle Datenlagen und Datenmengen zusammen. Innerhalb einer Zelle ist der Zusammenhang schwächer (ohne Abzug für die Weg-Abdeckung zwischen −0,62 und 0,05, dem Betrag nach trotzdem in allen 12 Zellen größer als beim Anteil). Bei der Referenz ist er zum Teil gebaut: ein ganz belegter Weg gibt dort immer gap 0.

| Datenmaß | gap der Referenz | gap ohne Abzug |
|---|---|---|
| Abdeckung entlang des besten Wegs | −0,95 | −0,69 |
| Anteil aller belegten Paare | −0,52 | −0,37 |

In 166 Fällen ist der beste Weg ganz belegt: dort ist die Referenz immer optimal und die Politik ohne Abzug im Mittel 0,021 vom Optimum entfernt (sonst: Referenz 0,155, ohne Abzug 0,227).

**Faustregel Weg-Budget** (nur für die Regel −100; beim harten Ausschluss gibt es diese Grenze nicht): B = Σ d(s) / √n(s, π\*(s)) über den besten Weg (d = abgezinste Besuche). Kipp-c heißt hier: erstes c, dessen gap um mehr als 0,05 über dem bei c = 1 liegt (nicht über c = 0 wie bei der Kippschwelle oben). Von den 166 Fällen mit ganz belegtem Weg kippen 91 bis c ≈ 3000; auf einem feinen Gitter (Faktor 1,04) liegt das gemessene Kipp-c im Median beim 2,3-Fachen von 100 / B, das kleinste Verhältnis ist 0,79 (4 Fälle unter 1). Das ist eine Faustregel, **keine Schranke**.

### Andere Rutschwahrscheinlichkeiten (28 Zellen je Wert: 4 Datenlagen × 7 Datenmengen)

Nach der Regel −100: c = 1 gegen ohne Abzug, nach gepaartem Unterschied je Welt (mindestens 2 Standardfehler): bei p = 0 in 0 Zellen besser, bei p = 0,1 in 20, bei p = 0,2 in 24; in keiner messbar schlechter. Bei N = 500:

| p | Datenlage | Batch-Q(0) | ohne Abzug | c = 1 | c = 30 |
|---|---|---|---|---|---|
| 0,0 | Zufall | 0,996 | 0,900 | 0,900 | 1,114 |
| 0,0 | Experte mit Rauschen | 1,114 | 0,000 | 0,000 | 0,000 |
| 0,0 | Mischung | 0,631 | 0,000 | 0,000 | 0,538 |
| 0,0 | Experte mit Fehlern | 1,114 | 0,184 | 0,184 | 1,041 |
| 0,2 | Zufall | 1,000 | 0,950 | 0,928 | 1,068 |
| 0,2 | Experte mit Rauschen | 1,027 | 0,121 | 0,019 | 0,553 |
| 0,2 | Mischung | 0,604 | 0,094 | 0,043 | 0,730 |
| 0,2 | Experte mit Fehlern | 1,073 | 0,189 | 0,114 | 1,024 |

Die Regel −100 ohne Abzug ist nicht in jeder Zelle besser als Batch-Q(0): bei Zufallsdaten ist er in einer Zelle bei p = 0,1 (N = 5 000: +0,048, Standardfehler 0,024) und in zwei Zellen bei p = 0,2 (N = 5 000: +0,068; N = 10 000: +0,071) schlechter.

### Die Beispielwelt der App

Reiter 2 rechnet live in einer Welt (Welt-Zufalls-Seed 908, Daten-Zufalls-Seed 3001, 49 Zustände). Das ist ein **ausgesuchtes Beispiel**, keine Messung: bei Experte mit Rauschen, N = 500, ist der gap mit Batch-Q(0) 1,049, ohne Abzug 0,016, mit c = 1 0,001, mit c = 30 0,776, mit c = 100 1,049; die Referenz hat 0,004.

## Grenzen

* Ein Vehikel: 8 × 8, eine Belohnung, Rutschen 0, 0,1 oder 0,2. Andere Größen, Gefahrzellen, ein zweites Vehikel oder ein Netz statt einer Tabelle sind nicht gemessen.
* **c ist in Einheiten der Belohnung.** Bei Schritt 0 statt −1 (Ziel +10) entsteht dieselbe Politik erst mit c / 10,9; dort ist Batch-Q(0) außerdem schon die Regel ohne Abzug (nie Belegtes zählt den schlechtesten Wert). Eine Zahl für c nicht ungeprüft übernehmen.
* **Die Regel entscheidet mit.** Kippschwelle, Kipp-c und Weg-Budget gelten nur, wenn nie Belegtes −100 zählt und deshalb gewählt werden kann.
* Wie man c ohne Probefahrten wählt, misst diese Demo nicht.
* Belegen die Daten keinen brauchbaren Weg, hilft in der Regel kein c: in den 69 Messfällen mit Referenz-gap über 0,9 kam weder c = 0 noch ein gemessenes c unter 0,5 (Regel −100). Einzelne Treffer in anderen Datensätzen entstehen nur, weil die Politik nie Gesehenes ausprobiert.
* Die Planung im Zählmodell und Fitted Q Iteration mit dem Mittel über die Belege und dem Abzug sind dasselbe: größte Abweichung der Q-Werte 2e-11 in 480 Vergleichen (20 Welten × 4 Datenlagen × 3 Datenmengen × c ∈ {0, 1}).

## Nicht verwechseln mit

* [Off-Policy-Bewertung](https://sebastianhanisch-off-policy-demo.streamlit.app/) bewertet eine **feste** Policy aus Logdaten. Hier wird eine Policy **gelernt**.
* [Q-Learning](https://sebastianhanisch-q-learning-demo.streamlit.app/) und [Dyna-Q](https://sebastianhanisch-dyna-q-demo.streamlit.app/) sammeln neue Erfahrung, während sie lernen. Hier gibt es keine neue Erfahrung.
* [Verhaltensklonen](https://github.com/sebastianhanisch-net/verhaltensklonen-demo) und [DAgger](https://github.com/sebastianhanisch-net/dagger-demo) ahmen einen Experten nach; hier wird die Belohnung genutzt, um besser als die Fahrer zu werden.
* „Pessimismus“ ist hier der Abzug c / √n auf der Belohnung beim Planen. Er ist **nicht** CQL (Conservative Q-Learning), das einen Strafterm auf Aktionen der aktuellen Policy legt.

## Selbst ausführen

```
pip install -r requirements.txt
streamlit run app.py
```

Dateien: `app.py` (Oberfläche), `pof_rechnung.py` (ein Datensatz), `pof_messung.py` (Messreihen), `pof_auswertung.py` (Zahlen und Urteile), `pof_visualization.py`, `pof_presets.py`, `pof_constants.py`, `pof_hand.py` (Rechnen von Hand), `rw_*.py` (Welt, Logdaten und Löser, gemeinsam für die Demos dieser Reihe).

**Rechenzeit:** Die Messreihen (`daten/`) einmal neu zu rechnen dauert rund 5 Minuten auf einem Kern. In der App rechnet Reiter 2 live (im Median unter 0,1 Sekunden je Datensatz, ohne das Zeichnen), Reiter 1 liest die vorgerechneten Dateien.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest tests
```

229 Tests: Handrechnung mit Brüchen, Eigenschaften (Q fällt mit c, große Datenmengen geben die optimale Politik), ein Orakel (eigene Fitted-Q-Schleife direkt auf den Übergängen), feste Referenzwerte, die Messzahlen dieser README, Oberfläche.

## Literatur

Mit der Stelle, auf die sich der Satz stützt; die Demo übernimmt keine Zahl daraus, und die Sätze dort haben eigene Voraussetzungen, die hier nicht nachgemessen sind.

* Jin, Yang, Wang (2021), *Is Pessimism Provably Efficient for Offline RL?*, arXiv 2012.15085: Abzug als Erkundungsbonus mit umgekehrtem Vorzeichen; Satz 4.4 (lineare Markov-Entscheidungsprobleme): in der oberen Schranke für den Abstand zur optimalen Politik zählt von den Daten nur, wie gut sie deren Weg abdecken.
* Rashidinejad u. a. (2021), *Bridging Offline Reinforcement Learning and Imitation Learning*, arXiv 2103.12021: pessimistische Wert-Iteration (VI-LCB, Algorithmus 3) mit Abzug proportional zu V_max · √(Logarithmusfaktor / n); Satz 6 braucht eine Konzentrierbarkeit nur der optimalen Politik (Definition 1). Mit der Regel der Demo nur in der Grundform verwandt.
* Li u. a. (2022), arXiv 2204.05275: derselbe Ansatz im Zählmodell mit Bernstein-Abzug (Algorithmus 1); Satz 1 und die untere Schranke in Satz 2: bis auf Logarithmusfaktoren minimax-optimale Datenmenge für tabellarische Markov-Entscheidungsprobleme.
* Fujimoto, Meger, Precup (2019), *Off-Policy Deep Reinforcement Learning without Exploration* (BCQ), arXiv 1812.02900: Planen nur auf Aktionen aus dem Batch; die Zusage „mindestens so gut wie das Verhalten“ (Abschnitt 4.1, Satz 4) gilt dort für deterministische Markov-Entscheidungsprobleme und einen kohärenten Batch.
* Kumar u. a. (2020), *Conservative Q-Learning for Offline RL*, arXiv 2006.04779: zur Abgrenzung; ein Strafterm auf die Q-Werte, mit dem der erwartete Q-Wert der Politik in den gesehenen Zuständen mit hoher Wahrscheinlichkeit nicht über ihrem wahren Wert liegt (Satz 3.2, unter Bedingungen an das Strafgewicht).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
