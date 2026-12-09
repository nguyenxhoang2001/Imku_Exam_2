# ImKu Exam 2 – Kommissionierung in einem Ersatzteillager

Python-Programm für das Ersatzteilzentrum der AgriParts GmbH: Die Aufträge eines Tages
werden zu Batches (Wagenladungen) zusammengefasst, und für jeden Batch wird eine möglichst
kurze Tour durch das Lager bestimmt.

## Ausführen

```bash
uv sync            # Umgebung anlegen (Python-Version aus .python-version, Pakete aus uv.lock)
uv run main.py     # alle in main.py eingestellten Instanzen lösen, Ergebnisse nach output/
uv run pytest      # Tests ausführen
```

Die Python-Version ist in `.python-version` auf 3.14.6 festgelegt. In Python 3.14.1 stürzt
bereits `import networkx` ab (Fehler in `dataclasses` der Standardbibliothek).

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
| `P_RELOCATE` | Wahrscheinlichkeit, dass in einer Iteration der  Operator (Verschieben bzw. Tauschen) statt 2-opt gewählt wird |
| `MAX_NO_IMPROVEMENT` | Abbruch nach so vielen Iterationen in Folge ohne Verbesserung |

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
│   └── solution.py            Lösung: Batches, Touren, Kennzahlen (Aufgabe 5)
├── tests/                     Tests mit kleinen, von Hand nachrechenbaren Beispielen
└── output/                    alle Ergebnisse (wird von main.py erzeugt)
```


## Ausgabe

| Datei | Inhalt |
|---|---|
| `output/cleaning/removed_order_lines.csv` | Auftragspositionen von Artikeln ohne Lagerplatz |
| `output/cleaning/removed_orders.csv` | Aufträge, die dadurch leer geworden sind |
| `output/cleaning/overweight_orders.csv` | Aufträge, die allein schwerer als die Zuladung sind (in den Daten keine) |
| `output/solutions/tours.csv` | eine Zeile pro Tour: Aufträge, Stopps als Gang-Position in Laufreihenfolge, Gewicht, Länge, Dauer |
| `output/solutions/summary.csv` | eine Zeile pro Instanz und Heuristik: Anzahl Touren, Laufweg (gesamt und pro Auftrag), Dauer, Rechenzeit |

