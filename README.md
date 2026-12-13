# Kommissionierung im Ersatzteillager (ImKu Exam 2)

Das Programm nimmt die Aufträge eines Tages, verteilt sie auf Kommissionierwagen
(Batches) und plant für jeden Wagen eine möglichst kurze Tour durch das Lager.
Alle Ergebnisse landen als CSV-Dateien und Abbildungen im Ordner `output/`.

## Installation und Start

Benötigt wird nur [uv](https://docs.astral.sh/uv/). Beim ersten Start installiert uv
die passende Python-Version (aus `.python-version`) und die Pakete aus `uv.lock`.

```bash
uv run main.py
```

Mit den Standardeinstellungen werden 20 Instanzen gelöst (5 Tage, 2 Arten der
Lagerplatzvergabe, 2 Heuristiken). Das dauert etwa eine halbe Minute. Die Konsole
zeigt pro Instanz eine Zeile mit Anzahl Touren, Laufweg und Rechenzeit, danach das
Ergebnis der Zulässigkeitsprüfung und die wichtigsten Auswertungstabellen.

## Einstellungen

Es gibt keine Kommandozeilenargumente. Alle Einstellungen stehen als Konstanten oben
in `main.py`:

- `DAYS`: welche Tage gelöst werden. Tag 1 ist das früheste Datum in `orders.csv`.
- `SLOTTINGS`: `"chaotic"` ist der Status quo mit den Lagerplätzen aus `articles.csv`,
  `"frequency"` ordnet die häufig bestellten Artikel den Plätzen nahe am Depot zu.
- `N_ORDERS`: nur die ersten *n* Aufträge eines Tages (nach Auftrags-ID); `None` nimmt alle.
- `HEURISTICS`: `"basic"` ist Algorithmus 1 aus der Aufgabenstellung, `"extended"` die
  erweiterte Heuristik aus Aufgabe 7. Beide können gleichzeitig laufen.
- `SEED`, `P_RELOCATE`, `MAX_NO_IMPROVEMENT`: Seed, Wahrscheinlichkeit für den
  Verschiebe-Operator und Abbruchkriterium der erweiterten Heuristik.
- `RUN_FEASIBILITY_CHECK`, `RUN_VISUALIZATION`, `RUN_EVALUATION`: schalten die
  Zulässigkeitsprüfung, die Tourenbilder und die Auswertung ein oder aus.
- `VIS_DAY`, `VIS_N_ORDERS`, `VIS_HEURISTIC`: die kleine Testinstanz für die Tourenbilder.

Ein paar typische Änderungen:

```python
# Schneller Test mit wenigen Aufträgen
DAYS = [1]
N_ORDERS = 30

# Nur die Heuristik aus Aufgabe 4
HEURISTICS = ["basic"]

# Andere Zufallszahlen für die erweiterte Heuristik
SEED = 7
```

Die Tourenbilder können höchstens 8 Touren unterscheidbar darstellen (eine Farbe pro
Tour). Ergeben sich für `VIS_N_ORDERS` mehr Touren, überspringt das Programm diese
Bilder mit einem Hinweis in der Konsole. Mit 30 Aufträgen entstehen 5 Touren.

## Ergebnisse in `output/`

```
output/
├── cleaning/      bereinigte Aufträge und Auftragspositionen, dazu alles, was entfernt wurde
├── solutions/     tours.csv: jede Tour mit Aufträgen und Stopps in Laufreihenfolge
│                  summary.csv: eine Zeile pro Instanz und Heuristik
├── feasibility/   Ergebnis der Zulässigkeitsprüfung je Lösung
├── plots/         Tourenbilder der kleinen Testinstanz
└── evaluation/    Auswertungstabellen und die Abbildungen fig1 bis fig3
```

Die Stopps in `tours.csv` sind als `Gang-Position` angegeben, `3-12` heißt also
Gang 3, Position 12.

Zur Beantwortung der Fragestellungen sind diese Dateien in `evaluation/` am wichtigsten:

- `scenario_summary.csv`: Laufweg, Dauer und Tourlängen je Szenario über alle Tage
- `slotting_comparison.csv`: Status quo gegen Lagerplatzvergabe nach Zugriffshäufigkeit, pro Tag
- `heuristic_comparison.csv`: Grund- gegen erweiterte Heuristik, Laufweg und Rechenzeit pro Instanz
- `fig1` (Laufweg pro Auftrag und Gesamtdauer), `fig2` (Verteilung der Tourlängen),
  `fig3` (Vergleich der Heuristiken)

## Ablauf

1. **Daten bereinigen:** Auftragspositionen von Artikeln ohne Lagerplatz werden
   entfernt, ebenso Aufträge, die dadurch leer werden. Aufträge, die allein schwerer
   als die Zuladung eines Wagens sind, würden ebenfalls entfernt. In den Daten
   kommt das nicht vor.
2. **Lagergraph:** Der Graph wird nur aus `warehouse_config.csv` gebaut. Die
   kürzesten Wege zwischen allen Knoten werden einmal berechnet und als
   Distanzmatrix für alle Instanzen genutzt.
3. **Instanzen:** Der Instanzgenerator stellt für einen Tag, eine Anzahl Aufträge und
   eine Lagerplatzvergabe alle Daten zusammen, die eine Heuristik braucht.
4. **Grundheuristik:** Batches bilden, Nearest-Neighbor-Touren und 2-opt, genau
   nach Algorithmus 1.
5. **Erweiterte Heuristik:** Sie startet mit denselben Batches und Touren. In jeder
   Iteration wird zufällig entschieden: Entweder wird ein zufälliger Auftrag in einen
   anderen Wagen verschoben oder gegen einen Auftrag dort getauscht, oder 2-opt
   verbessert eine Tour, die sich seit dem letzten 2-opt geändert hat. Eine Änderung
   wird nur übernommen, wenn sie den gesamten Laufweg verkürzt und die Wagen
   zulässig bleiben. Nach `MAX_NO_IMPROVEMENT` Iterationen ohne Verbesserung ist
   Schluss.
6. **Prüfung:** Die Zulässigkeitsprüfung verwendet keinen Code der Heuristiken. Sie
   rechnet Gewichte und Entnahmezeiten aus den Auftragspositionen nach und die
   Laufwege direkt auf dem Graphen (Dijkstra).

## Projektstruktur

```
main.py                    Einstellungen und Ablauf
data/                      Eingabedaten (CSV)
src/
  data_loader.py           Daten einlesen und bereinigen (Aufgabe 2)
  warehouse_graph.py       Lagergraph und Distanzmatrix (Aufgabe 3)
  instance.py              Instanzen und Instanzgenerator (Aufgabe 3)
  heuristic.py             Grundheuristik nach Algorithmus 1 (Aufgabe 4)
  extended_heuristic.py    erweiterte Heuristik mit Verschiebe-/Tausch-Operator (Aufgabe 7)
  solution.py              Lösungsklasse mit Laufweg und Dauer der Touren (Aufgabe 5)
  feasibility.py           Zulässigkeitsprüfung (Aufgabe 5)
  visualization.py         Tourenbilder mit NetworkX (Aufgabe 5 und 6)
  evaluation.py            Auswertungstabellen mit Polars, Abbildungen mit Matplotlib (Aufgabe 6 und 7)
pyproject.toml, uv.lock    Abhängigkeiten
```
