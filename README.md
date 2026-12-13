# ImKu Exam 2 – Kommissionierung in einem Ersatzteillager

Python-Programm für das Ersatzteilzentrum der AgriParts GmbH: Die Aufträge eines Tages
werden zu Batches (Wagenladungen) zusammengefasst, und für jeden Batch wird eine möglichst
kurze Tour durch das Lager bestimmt.

## Ausführen

```bash
uv sync            # Umgebung anlegen (Python-Version aus .python-version, Pakete aus uv.lock)
uv run main.py     # alle in main.py eingestellten Instanzen lösen, Ergebnisse nach output/
```

## Einstellungen in `main.py`

Alle Einstellungen stehen als Konstanten oben in `main.py`. Jede Kombination aus `DAYS` und
`SLOTTINGS` wird mit jeder Heuristik aus `HEURISTICS` gelöst.

| Parameter | Bedeutung |
|---|---|
| `DAYS` | Tage, deren Aufträge gelöst werden (1 = erster Tag in `orders.csv`) |
| `SLOTTINGS` | Lagerplatzvergabe: `"chaotic"` (Status quo, Plätze aus `articles.csv`) und/oder `"frequency"` (nach Zugriffshäufigkeit) |
| `N_ORDERS` | nur die ersten *n* Aufträge eines Tages nach Auftrags-ID, `None` = alle |
| `HEURISTICS` | `"basic"` (Aufgabe 4) und/oder `"extended"` (Aufgabe 7) |
| `SEED` | Seed des Zufallszahlengenerators der erweiterten Heuristik |
| `P_RELOCATE` | Wahrscheinlichkeit, dass in einer Iteration der Verschiebe-/Tausch-Operator statt 2-opt gewählt wird |
| `MAX_NO_IMPROVEMENT` | Abbruch nach so vielen Iterationen in Folge ohne Verbesserung |
| `RUN_FEASIBILITY_CHECK` | jede Lösung prüfen und Laufweg/Dauer unabhängig über den Graphen nachrechnen (Aufgabe 5) |
| `RUN_VISUALIZATION` | Abbildungen der Touren einer kleinen Testinstanz erzeugen (Aufgabe 5/6) |
| `RUN_EVALUATION` | Auswertungstabellen (Polars) und Abbildungen (Matplotlib) erzeugen (Aufgabe 6/7) |
| `VIS_DAY`, `VIS_N_ORDERS` | Tag und Anzahl Aufträge der kleinen Testinstanz für die Abbildungen |
| `VIS_HEURISTIC` | Heuristik für die Abbildungen: `"basic"` oder `"extended"` |

## Projektstruktur

```
├── main.py                    Einstiegspunkt: Einstellungen und Ablauf
├── README.md
├── pyproject.toml, uv.lock    Abhängigkeiten (uv)
├── .python-version            Python-Version
├── data/                      Eingabedaten (CSV)
├── src/
│   ├── data_loader.py         Einlesen und Bereinigen der Daten (Aufgabe 2)
│   ├── warehouse_graph.py     Lagergraph und Distanzmatrix (Aufgabe 3)
│   ├── instance.py            Instanz und Instanzgenerator (Aufgabe 3)
│   ├── heuristic.py           Heuristik nach Algorithmus 1 (Aufgabe 4)
│   ├── extended_heuristic.py  erweiterte Heuristik mit Verschiebe- und Tausch-Operator (Aufgabe 7)
│   ├── solution.py            Lösung: Batches, Touren, Kennzahlen (Aufgabe 5)
│   ├── feasibility.py         Zulässigkeitsprüfung mit unabhängiger Nachrechnung (Aufgabe 5)
│   ├── visualization.py       Abbildungen von Lagergraph und Touren (Aufgabe 5/6)
│   └── evaluation.py          Auswertungstabellen und Abbildungen (Aufgabe 6/7)
└── output/                    alle Ergebnisse (wird von main.py erzeugt)
```


## Ausgabe

| Datei | Inhalt |
|---|---|
| `output/cleaning/removed_order_lines.csv` | Auftragspositionen von Artikeln ohne Lagerplatz |
| `output/cleaning/removed_orders.csv` | Aufträge, die dadurch leer geworden sind |
| `output/cleaning/cleaned_orders.csv`, `cleaned_order_lines.csv` | bereinigte Aufträge und Auftragspositionen, mit denen gerechnet wird |
| `output/cleaning/overweight_orders.csv` | Aufträge, die allein schwerer als die Zuladung sind (in den Daten keine) |
| `output/solutions/tours.csv` | eine Zeile pro Tour: Aufträge, Stopps als Gang-Position in Laufreihenfolge, Gewicht, Länge, Dauer |
| `output/solutions/summary.csv` | eine Zeile pro Instanz und Heuristik: Anzahl Touren, Laufweg (gesamt und pro Auftrag), Dauer, Rechenzeit |
| `output/feasibility/feasibility_check.csv` | Ergebnis der Zulässigkeitsprüfung je Lösung mit nachgerechnetem Laufweg und nachgerechneter Dauer |
| `output/plots/*.png` | eine Tour vor/nach 2-opt, alle Touren der Testinstanz je Lagerplatzvergabe, Vergleich Status quo vs. Häufigkeit |
| `output/evaluation/per_instance.csv` | `summary.csv` ergänzt um Tourstatistiken (Mittel/Max. von Länge und Dauer, Auslastung) |
| `output/evaluation/scenario_summary.csv` | eine Zeile pro Szenario (Lagerplatzvergabe × Heuristik) über alle Tage |
| `output/evaluation/slotting_comparison.csv` | je Tag: Status quo vs. häufigkeitsbasierte Lagerplatzvergabe |
| `output/evaluation/heuristic_comparison.csv` | je Instanz: Basis- vs. erweiterte Heuristik (Laufweg und Rechenzeit) |
| `output/evaluation/fig*.png` | Laufweg pro Auftrag und Gesamtdauer, Verteilung der Tourlängen, Heuristikvergleich |

