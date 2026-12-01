# ImKu Exam 2 – Implementation Guideline
**Order Picking in a Spare-Parts Warehouse (AgriParts GmbH)**

> Condensed from the exam PDF `2026_ImKu_Exam_2.pdf`. Rule of thumb: code, comments, variable and function names are in **English**; the README may be in whatever language your group agrees on.

---

## 0. Deliverables & Formalities

| Item | Requirement |
|---|---|
| Folder name | `ImKu_Exam2_<GroupNumber>_<Surname1>_<Surname2>_<Surname3>` |
| Format | Compressed `.zip`, uploaded to StudIP folder `Submissions_Exam_2` |
| Deadline | **15.12.2026, 23:00** |
| Exclude | `.git/` and `.venv/` – never include them |
| Also submit | "Erklärung zur Gruppenarbeit" |
| Tooling | Plain Python files (**no Jupyter**); run with `uv run main.py` |
| Grading | Folder tidiness counts. Everything must be explainable in the **oral exam** |
| AI use | Allowed and encouraged, but never copy code you cannot explain |
| Code style | English comments/identifiers; use functions, classes, modules |

---

## 1. Problem Summary

- **Setting:** "Person-to-goods" order picking. Pickers push a cart from the depot, collect items, and return to the depot.
- **Order:** one or more *order lines* (article + quantity). Each order goes into **exactly one box** and may **not be split**.
- **Cart:** identical carts with a fixed number of boxes, a max payload, and a walking speed.
- **Batch:** a group of orders picked together on one cart. Constraints:
  - number of orders ≤ number of boxes
  - total weight of all order lines ≤ max payload (box weight ignored; weight = quantity × weight per unit)
- **Tour:** one tour per batch: depot → all pick locations of the batch (in a defined sequence) → depot.
- **Goal:** build batches and short tours for each day's orders.

### Warehouse
- 20 aisles × 40 positions (real data); depot is in front of aisle 10.
- Aisles are parallel; connected by a **front** and a **back** cross aisle.
- Each aisle has left (L) and right (R) shelves, divided into positions and several levels.
- Storage location = (aisle, side, position, level).
- Pickers walk only along **aisle centers** and the **cross aisles**. A **pick location** (aisle, position) gives access to both shelf sides and all levels at no extra walking.

### Tour duration
```
duration = setup_time
         + walking_distance / walking_speed
         + sum over ALL order lines of (fixed_pick_time + variable_pick_time * quantity)
```
Pick time applies **per order line**, even if several lines share a stop. A shared stop only saves walking distance.

---

## 2. Suggested Project Structure

```
ImKu_Exam2_<...>/
├── main.py                  # Single entry point; all switches/parameters live here
├── README.md                # Short explanation of project structure
├── pyproject.toml           # uv project (numpy, networkx, polars, matplotlib)
├── Daten/                   # Provided input CSVs
│   ├── warehouse_config.csv
│   ├── storage_locations.csv
│   ├── articles.csv
│   ├── orders.csv
│   └── order_lines.csv
├── src/ (or package folder)
│   ├── data_loader.py       # Read CSVs, remove out-of-stock lines/orders
│   ├── warehouse_graph.py   # NetworkX graph + distance matrix
│   ├── instance.py          # Instance dataclass + InstanceGenerator
│   ├── heuristic.py         # Batching, nearest neighbor, 2-opt (Algorithm 1)
│   ├── extended_heuristic.py# Relocate operator + randomized improvement phase
│   ├── solution.py          # Solution class + feasibility checker + independent recomputation
│   ├── visualization.py     # NetworkX plots of graph and routes
│   └── evaluation.py        # Polars DataFrames + Matplotlib figures
└── output/                  # Everything generated (CSV, figures, tables)
```

---

## 3. Task 1 – Structure & `main.py`

- `main.py` is controlled **only by changing parameters at the top** (no CLI parsing needed).
- One run of `uv run main.py` must: load data → solve all configured instances → save all results to the output folder.
- Configurable switches (suggested):
  - which days / instances / number of orders `n` / slotting strategy (`"chaotic"` | `"frequency"`)
  - heuristic: `"basic"` | `"extended"`
  - random seed
  - `RUN_FEASIBILITY_CHECK = True/False`
  - `RUN_VISUALIZATION = True/False`
  - `RUN_EVALUATION = True/False`
- `README.md`: briefly describe the structure (modules, how to run, where outputs go).

---

## 4. Task 2 – Data Loading

Files in `Daten/`:

| File | Content |
|---|---|
| `warehouse_config.csv` | Warehouse + cart parameters (column `description` explains each) |
| `storage_locations.csv` | Storage locations |
| `articles.csv` | Articles with their **current** storage location |
| `orders.csv` | Orders (5 days) |
| `order_lines.csv` | Order lines (5 days) |

**To do:**
1. Read all files (Polars recommended).
2. Articles **without storage location** = out of stock.
3. Remove their order lines, then remove orders that become **empty**.
4. **Save both** (removed lines, removed orders) to the output folder.
5. Sanity-check: are there single orders heavier than the cart payload? (Would be infeasible – handle/report.)

---

## 5. Task 3 – Instance Generator

Must be **independent of the solution method**.

### 5.1 Warehouse graph (NetworkX, undirected, weighted)
- **Nodes:** depot, pick locations (aisle, position), cross points (aisle ∩ front/back cross aisle).
- **Edges:** walking paths, weight = length in meters.
  - consecutive pick locations within an aisle
  - front cross point ↔ position 1, position N ↔ back cross point
  - neighboring cross points along front and back cross aisles
  - depot ↔ front cross aisle (in front of aisle 10)
- Build the graph **only from `warehouse_config.csv`** (aisle count, positions, spacings, depot position, ...). Do not hard-code the Figure 1 values (4 m, 1 m, 2 m, 2 m, 3 m are only illustrative: read the actual values from the config).
- Store **coordinates as node attribute** (e.g. `pos=(x, y)`), also used for plotting.
- Same graph for all instances → build once.

### 5.2 Distance matrix `d(n, m)`
- Shortest paths between all needed nodes (Dijkstra / all-pairs).
- Graph is small (~800–900 nodes), so a full NumPy matrix `D` with a `node → index` mapping is fine and makes vectorized heuristics easy.

### 5.3 Instance contents
- Orders with their lines, weights, pick locations
- Cart parameters (boxes, payload, speed, setup/pick times)
- Distances `d(n, m)`

### 5.4 Generator parameters
| Parameter | Meaning |
|---|---|
| `day` | Which day the orders come from |
| `n_orders` | First *n* orders of that day, **sorted by order ID**; `None` = all |
| `slotting` | Storage assignment strategy |

### 5.5 Scenarios (each day with all its orders = one instance)
- **Status quo:** chaotic storage, i.e. locations from `articles.csv`.
- **Frequency-based slotting:**
  1. Count **order lines per article over all five days**.
  2. Sort in-stock articles **descending** by that count (ties: ascending article ID).
  3. Sort storage locations by distance to depot **ascending** (ties: ascending ID).
  4. Assign i-th article → i-th location.
  
  Question: how do tours change?

---

## 6. Task 4 – Heuristic (Algorithm 1)

Three phases: **batch construction → tour construction → tour improvement (2-opt)**.
Notation: `N_o` = pick locations of order `o`; `N_b` = pick locations of all orders in batch `b`.

### 6.1 Batch construction
```
unassigned ← all orders; batches ← []
while unassigned not empty:
    start ← order with max over n in N_o of d(depot, n)      # farthest pick location
    b ← [start]; remove start from unassigned
    while some unassigned order fits in cart:
        best ← fitting order o minimizing
               (1/|N_o|) * sum_{n in N_o} min_{m in N_b} d(n, m)
        add best to b; remove from unassigned
    add b to batches
```
- "Fits" = boxes not exceeded **and** total weight ≤ payload.
- **Ties** (both selection rules): smallest order ID.
- Efficiency tip: keep a vector `dmin[node] = min distance from node to any node in N_b`. When adding an order, update with `dmin = np.minimum(dmin, D[:, N_o].min(axis=1))`. The score of a candidate is then `dmin[N_o].mean()`, vectorizable over candidates.

### 6.2 Tour construction (nearest neighbor)
- Start at depot; repeatedly go to the **unvisited** pick location of the batch with the smallest distance from the current position; finally return to depot.
- A location with several articles/orders is visited **once**.
- **Ties:** the pick location that comes first by (aisle, position).
- Result: `tour = [depot, t1, ..., tk, depot]` (`t0 = t_{k+1} = depot`).

### 6.3 Tour improvement (2-opt)
- A 2-opt move reverses the segment `t_i ... t_j`.
- Change in length:
  ```
  Δ(i, j) = d(t_{i-1}, t_j) + d(t_i, t_{j+1}) - d(t_{i-1}, t_i) - d(t_j, t_{j+1})
  ```
- Each iteration: evaluate all pairs `1 ≤ i < j ≤ k`, apply the move with the **smallest (most negative) Δ**; stop when no Δ < 0.
- **Ties:** smallest `i`, then smallest `j`.
- Vectorize Δ over all (i, j) with NumPy (broadcasting on the index arrays + upper-triangle mask). `np.argmin` returns the first minimum in row-major order, which naturally yields smallest `i`, then smallest `j` (if the matrix is indexed accordingly).
- Floating-point ties: use consistent rounding or a small tolerance so that "Δ < 0" does not loop on numerical noise.

### 6.4 Implementation notes
- Use **NumPy arrays**, replace loops with vectorized operations where sensible.
- Pseudocode is a guide, a different implementation is allowed.
- **Test first on tiny instances** that you can verify by hand (e.g. 3–5 orders in a small warehouse).
- Must **scale** with the number of orders (hundreds per day): avoid O(n³) Python loops, avoid rebuilding structures repeatedly.

---

## 7. Task 5 – Solution Class, Checker, Visualization

### 7.1 `Solution` class
Holds batches and their tours (plus the instance reference, and optionally computed metrics).

### 7.2 Feasibility check (function)
Check **all** aspects of the problem statement, e.g.:
- every order is assigned to **exactly one** batch (none missing, none duplicated, no unknown orders)
- number of orders per batch ≤ number of boxes
- total batch weight ≤ max payload
- every tour starts and ends at the depot
- every pick location required by the batch's orders is in the tour (and no necessary stop is missing)
- (optional) no empty batches, no invalid nodes

Also:
- **Recompute walking distance and duration of every tour independently of the heuristic**, directly via the graph (e.g. `nx.shortest_path_length`, not via the heuristic's matrix code paths).
- Duration = setup + distance/speed + sum of pick times **per order line**.
- Output: a message if feasible, otherwise a **list of violated points**.

### 7.3 Visualization (NetworkX + Matplotlib)
Plot the warehouse graph and the **actual walking path through the aisles** (the shortest-path expansion between consecutive stops, not straight lines between stops):
1. **One tour before vs. after 2-opt.**
2. **Several tours of a small test instance** (e.g. 30 orders).

Requirements:
- Clear, readable design (distinct colors per tour, depot marked, stops marked, legend).
- **Do not** plot large instances (hundreds of tours).
- Switchable on/off in `main.py`.

---

## 8. Task 6 – Evaluation

Solve the scenario instances (status quo vs. frequency slotting, all 5 days) and summarize with **Polars DataFrames** (you choose the layout/metrics). Possible metrics:

- total and mean walking distance per scenario/day
- number of batches/tours
- walking distance **per order**
- tour duration (total over all days, mean, max)
- orders per batch / payload utilization
- computation time

**Required Matplotlib figures (minimum):**
1. **Walking distance per order** and **total duration over all days**, per scenario.
2. **Distribution of tour lengths** per scenario (e.g. boxplot).

**Also:** use the visualization from Task 5 to compare tours of a **small test instance** under *status quo* vs. *frequency-based slotting*.

Save all tables/figures to the output folder.

---

## 9. Task 7 – Extended Heuristic

Weakness: once an order is assigned to a batch in Task 4, it is never moved.

**Build:**
1. **A custom operator** that moves one order from one batch to another batch.
   - Result must stay feasible (box count, payload).
   - Batches that become empty are removed.
   - Update the tours of both affected batches (e.g. re-run nearest neighbor + 2-opt, or insert/remove stops) and recompute lengths.
2. **New improvement phase** replacing the 2-opt-only phase of Algorithm 1: in **each iteration, randomly choose** the operator or 2-opt.
3. **Termination criterion: your choice** (e.g. fixed iteration limit, or *N* consecutive iterations without improvement, or time limit). Document it.
4. Decide on acceptance logic (e.g. accept only improving moves; document the choice).

**Randomness:** use one seeded generator (`np.random.default_rng(seed)`), seed set in `main.py` for reproducibility.

**In `main.py`:** switch between basic heuristic (Task 4) and extended heuristic; set the seed.

**Comparison (all instances):** both heuristics regarding **walking distance** and **computation time**.

---

## 10. Suggested Implementation Order

1. Project skeleton (`uv init`, dependencies: `numpy`, `networkx`, `polars`, `matplotlib`), folders, `main.py` switches.
2. Data loading + out-of-stock cleanup + saved outputs.
3. Warehouse graph from config + distance matrix (verify a few distances by hand).
4. Instance generator (day, n_orders, slotting), incl. frequency-based slotting.
5. Batching → NN tours → 2-opt; test on a tiny hand-checkable instance.
6. `Solution` class + feasibility checker + independent distance/duration recomputation. Use it to **validate** the heuristic.
7. Visualizations (single tour before/after 2-opt, 30-order instance).
8. Run scenarios, Polars summaries, required Matplotlib figures.
9. Extended heuristic (relocate operator, random improvement loop), comparison.
10. Performance profiling, cleanup, comments, README, zip (without `.git`, `.venv`).

---

## 11. Pitfalls & Checklist

**Common pitfalls**
- Using straight-line instead of graph shortest-path distances.
- Counting a shared stop's pick time once instead of per order line.
- Forgetting that the box weight is ignored and that weight = quantity × unit weight.
- Visiting a pick location twice when several articles/orders share it.
- Wrong tie-breaking (batching: smallest order ID; NN: first by aisle then position; 2-opt: smallest `i`, then `j`).
- Frequency slotting counted per day instead of **over all five days**.
- Taking the first *n* orders in file order instead of **sorted by order ID**.
- Depot position wrongly built (must come from config; depot is before aisle 10).
- Checker that reuses heuristic internals, so it cannot catch heuristic bugs.

**Final checklist**
- [ ] `uv run main.py` runs everything and writes to the output folder
- [ ] Removed order lines/orders (out-of-stock) saved
- [ ] Graph built only from `warehouse_config.csv`, coordinates as node attribute
- [ ] Generator parameters: day, n_orders, slotting
- [ ] Both scenarios solved for all five days
- [ ] Basic heuristic: batching + NN + 2-opt, NumPy-vectorized
- [ ] `Solution` class + feasibility check (all constraints) + independent recomputation
- [ ] Visualizations: before/after 2-opt; ~30-order test instance; switchable
- [ ] Polars DataFrames + Matplotlib: distance per order, total duration, tour-length distribution; status quo vs. frequency tour comparison
- [ ] Extended heuristic with relocate operator, random operator choice, own stopping rule, seed in `main.py`
- [ ] Heuristic comparison (distance + computation time)
- [ ] English comments/identifiers, README.md, clean folder structure
- [ ] Zip named correctly, no `.git`/`.venv`, uploaded before **15.12.2026 23:00**, group declaration submitted
