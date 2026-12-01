# ImKu Exam 2 – Order Picking in a Spare-Parts Warehouse

Batching and routing of the daily orders of AgriParts GmbH: orders are grouped
into batches (one cart each) and every batch gets a short tour through the
warehouse.

## How to run

```bash
uv run main.py        # solve all configured instances, write everything to output/
uv run pytest         # run the tests (small hand-checkable instances)
```

All settings are constants at the top of `main.py`:

| Setting | Meaning |
|---|---|
| `DAYS`, `N_ORDERS`, `SLOTTINGS` | which instances are generated (day 1–5, first *n* orders by ID or `None` for all, `"chaotic"` / `"frequency"`) |
| `HEURISTICS` | `"basic"` (Algorithm 1) and/or `"extended"` (Task 7) |
| `SEED`, `EXTENDED_SETTINGS` | random seed and parameters of the extended heuristic |
| `RUN_FEASIBILITY_CHECK`, `RUN_VISUALIZATION`, `RUN_EVALUATION` | switches |
| `VIS_DAY`, `VIS_N_ORDERS` | small instance used for the route plots |

## Project structure

```
main.py                    entry point, all parameters and switches
data/                      input CSV files
src/
  data_loader.py           Task 2: read CSVs, remove out-of-stock lines/orders
  warehouse_graph.py       Task 3: NetworkX graph from warehouse_config.csv, distance matrix
  instance.py              Task 3: Instance + InstanceGenerator (day, n_orders, slotting)
  heuristic.py             Task 4: Algorithm 1 (batching, nearest neighbour, 2-opt)
  solution.py              Task 5: Solution class, feasibility check, independent recomputation
  visualization.py         Task 5: plots of the graph and the walked routes
  evaluation.py            Task 6: Polars tables and Matplotlib figures
  extended_heuristic.py    Task 7: relocate operator + randomised improvement phase
tests/                     pytest tests (Figure 1 warehouse, distances checked by hand)
output/                    created by main.py (not part of the source)
```

## Output folder

| Path | Content |
|---|---|
| `output/cleaning/` | removed order lines and orders (out of stock), overweight orders |
| `output/solutions/<heuristic>/<instance>.csv` | batches (order IDs) and stop sequence of every tour |
| `output/tables/` | `tours.csv`, `summary_by_instance.csv`, `scenario_overview.csv`, `heuristic_comparison.csv` |
| `output/figures/` | distance per order + total duration, tour-length boxplot, heuristic comparison |
| `output/figures/routes/` | tour before/after 2-opt, all tours of a 30-order instance, chaotic vs frequency slotting |

## Modelling decisions

- **Graph:** nodes are the depot, every pick location (aisle, position) and the
  crossings of each aisle with the front and back cross aisle; edge weights are
  the distances from `warehouse_config.csv`, coordinates are stored in the node
  attribute `pos`. Distances `d(n, m)` are all-pairs shortest paths
  (Floyd–Warshall) stored as a NumPy matrix.
- **Tie-breaking:** pick nodes have the smallest matrix indices in (aisle,
  position) order and orders are sorted by ID, so "first index with the
  minimum" implements all tie rules of the task. Floating-point comparisons
  use a tolerance of `1e-9`.
- **Feasibility check:** uses only the raw order lines, the config and
  Dijkstra on the NetworkX graph — not the heuristic's distance matrix.
- **Extended heuristic:** the relocate operator moves one randomly chosen
  order to the feasible batch where the total distance drops most (stops of
  the source tour that are no longer needed are removed, new stops of the
  target tour are added by cheapest insertion; empty batches disappear). Each
  iteration chooses relocate or 2-opt (on a random tour) with probability 0.5.
  Only improving moves are accepted. The phase stops after 1000 consecutive
  iterations without improvement (or 50 000 iterations); finally every tour is
  improved once more with 2-opt.
