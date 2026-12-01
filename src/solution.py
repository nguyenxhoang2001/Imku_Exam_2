"""Solution representation (Task 5).

A Solution stores the result of a heuristic in a form that does not depend
on the heuristic's internals: batches as lists of order IDs and tours as
lists of graph node labels (DEPOT, ("pick", aisle, position)).
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import polars as pl

from src.instance import Instance
from src.warehouse_graph import DEPOT, pick_node

# Columns of the per-tour tables (Solution.tour_table and check_solution)
TOUR_SCHEMA = {
    "batch": pl.Int64, "n_orders": pl.Int64, "n_lines": pl.Int64, "n_stops": pl.Int64,
    "weight_kg": pl.Float64, "distance_m": pl.Float64, "duration_s": pl.Float64,
}


@dataclass
class Solution:
    """Batches and their tours for one instance.

    batches[b]        order IDs of batch b (in the order they were added)
    tours[b]          node labels of the tour of batch b: [DEPOT, ..., DEPOT]
    initial_tours[b]  tour before the improvement phase (for plots), optional
    heuristic         name of the method ("basic" / "extended")
    runtime_s         computation time of the heuristic in seconds
    """

    instance: Instance
    batches: list[list[int]]
    tours: list[list]
    heuristic: str
    runtime_s: float = 0.0
    initial_tours: list[list] | None = None
    info: dict = field(default_factory=dict)

    @classmethod
    def from_indices(
        cls,
        instance: Instance,
        batches: list[list[int]],
        tours: list[np.ndarray],
        heuristic: str,
        runtime_s: float = 0.0,
        initial_tours: list[np.ndarray] | None = None,
        info: dict | None = None,
    ) -> "Solution":
        """Build a Solution from order positions and node indices."""
        nodes = instance.warehouse.nodes

        def to_labels(tour):
            return [nodes[i] for i in tour]

        return cls(
            instance=instance,
            batches=[[int(instance.order_ids[k]) for k in b] for b in batches],
            tours=[to_labels(t) for t in tours],
            heuristic=heuristic,
            runtime_s=runtime_s,
            initial_tours=None if initial_tours is None else [to_labels(t) for t in initial_tours],
            info=info or {},
        )

    @property
    def n_batches(self) -> int:
        return len(self.batches)

    def to_frame(self) -> pl.DataFrame:
        """Batches and stop sequences as a table (for the CSV output).
        Stops are written as (aisle,position)."""

        def label(node) -> str:
            return "depot" if node == DEPOT else f"({node[1]},{node[2]})"

        return pl.DataFrame(
            {
                "batch": list(range(self.n_batches)),
                "n_orders": [len(b) for b in self.batches],
                "order_ids": [" ".join(str(o) for o in b) for b in self.batches],
                "n_stops": [len(t) - 2 for t in self.tours],
                "stops": [" > ".join(label(n) for n in t) for t in self.tours],
            }
        )

    def tour_table(self) -> pl.DataFrame:
        """Key figures per tour, computed with the instance's distance matrix.
        (check_solution computes the same columns independently via Dijkstra.)"""
        inst, cfg = self.instance, self.instance.config
        index = inst.warehouse.index
        lines_per_order = dict(inst.order_lines.group_by("order_id").len().iter_rows())
        rows = []
        for b, (batch, tour) in enumerate(zip(self.batches, self.tours)):
            pos = np.searchsorted(inst.order_ids, batch)  # order ID -> array position
            t = np.array([index[n] for n in tour])
            distance = float(inst.D[t[:-1], t[1:]].sum())
            rows.append(
                {
                    "batch": b,
                    "n_orders": len(batch),
                    "n_lines": sum(lines_per_order[o] for o in batch),
                    "n_stops": len(tour) - 2,
                    "weight_kg": float(inst.order_weights[pos].sum()),
                    "distance_m": distance,
                    "duration_s": cfg.setup_time_per_tour_s
                    + distance / cfg.walking_speed_m_per_s
                    + float(inst.order_pick_times[pos].sum()),
                }
            )
        return pl.DataFrame(rows, schema=TOUR_SCHEMA)


# ---------------------------------------------------------------------------
# Feasibility check
# ---------------------------------------------------------------------------
class GraphDistances:
    """Shortest-path lengths computed directly on the NetworkX graph with
    Dijkstra, independent of the distance matrix used by the heuristics.
    One single-source Dijkstra per source node, cached (can be shared between
    several checks of the same warehouse)."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self._cache: dict = {}

    def __call__(self, a, b) -> float:
        if a not in self._cache:
            self._cache[a] = nx.single_source_dijkstra_path_length(self.graph, a, weight="weight")
        return self._cache[a][b]


@dataclass
class FeasibilityReport:
    """Result of check_solution.

    feasible     True if no violation was found
    violations   human-readable list of every violated condition
    tours        one row per batch with the independently recomputed
                 distance_m and duration_s (+ orders, lines, weight, stops)
    """

    feasible: bool
    violations: list[str]
    tours: pl.DataFrame

    @property
    def total_distance(self) -> float:
        return float(self.tours["distance_m"].sum())

    @property
    def total_duration(self) -> float:
        return float(self.tours["duration_s"].sum())

    def __str__(self) -> str:
        if self.feasible:
            return (
                f"Solution is feasible: {self.tours.height} tours, "
                f"{self.total_distance:.1f} m, {self.total_duration / 3600:.2f} h"
            )
        lines = [f"Solution is NOT feasible ({len(self.violations)} violations):"]
        lines += [f"  - {v}" for v in self.violations]
        return "\n".join(lines)


def check_solution(solution: Solution, distances: GraphDistances | None = None) -> FeasibilityReport:
    """Check every constraint of the problem and recompute distance and
    duration of every tour directly with the graph.

    Only the raw instance data (order lines with aisle/position, quantity,
    weight), the config and the NetworkX graph are used -- no heuristic code
    and not the heuristic's distance matrix.
    """
    instance = solution.instance
    cfg = instance.config
    graph = instance.warehouse.graph
    distances = distances or GraphDistances(graph)
    violations: list[str] = []

    # --- Per-order data from the raw order lines --------------------------
    lines = instance.order_lines
    order_stops: dict[int, set] = {}
    order_weight: dict[int, float] = {}
    order_pick_time: dict[int, float] = {}
    order_lines_count: dict[int, int] = {}
    for oid, aisle, pos, qty, weight in lines.select(
        "order_id", "aisle", "position", "quantity", "line_weight_kg"
    ).iter_rows():
        order_stops.setdefault(oid, set()).add(pick_node(aisle, pos))
        order_weight[oid] = order_weight.get(oid, 0.0) + weight
        order_pick_time[oid] = (
            order_pick_time.get(oid, 0.0) + cfg.pick_time_per_line_s + cfg.pick_time_per_unit_s * qty
        )
        order_lines_count[oid] = order_lines_count.get(oid, 0) + 1
    instance_orders = {int(o) for o in instance.order_ids}

    # --- Every order in exactly one batch ---------------------------------
    seen: dict[int, int] = {}
    for b, batch in enumerate(solution.batches):
        if len(batch) == 0:
            violations.append(f"Batch {b} is empty")
        for oid in batch:
            if oid not in instance_orders:
                violations.append(f"Batch {b} contains unknown order {oid}")
            elif oid in seen:
                violations.append(f"Order {oid} is assigned more than once (batches {seen[oid]}, {b})")
            else:
                seen[oid] = b
    for oid in sorted(instance_orders - seen.keys()):
        violations.append(f"Order {oid} is not assigned to any batch")

    if len(solution.tours) != len(solution.batches):
        violations.append(
            f"Number of tours ({len(solution.tours)}) differs from number of batches "
            f"({len(solution.batches)})"
        )

    # --- Per batch: capacity, tour structure, distance, duration ----------
    rows = []
    for b, batch in enumerate(solution.batches):
        known = [o for o in batch if o in instance_orders]
        if len(batch) > cfg.cart_bins:
            violations.append(f"Batch {b} has {len(batch)} orders but the cart has {cfg.cart_bins} boxes")
        weight = sum(order_weight[o] for o in known)
        if weight > cfg.cart_max_weight_kg + 1e-9:
            violations.append(
                f"Batch {b} weighs {weight:.2f} kg, more than the payload {cfg.cart_max_weight_kg} kg"
            )
        if b >= len(solution.tours):
            continue
        tour = solution.tours[b]

        if len(tour) < 2 or tour[0] != DEPOT or tour[-1] != DEPOT:
            violations.append(f"Tour {b} does not start and end at the depot")
        stops = [n for n in tour[1:-1]] if len(tour) >= 2 else list(tour)
        required = set().union(*(order_stops[o] for o in known)) if known else set()
        invalid = [n for n in tour if n not in graph]
        for n in invalid:
            violations.append(f"Tour {b}: {n} is not a node of the warehouse graph")
        for n in sorted(required - set(stops)):
            violations.append(f"Tour {b} misses pick location {n}")
        for n in sorted({n for n in stops if stops.count(n) > 1}, key=str):
            violations.append(f"Tour {b} visits {n} more than once")
        for n in sorted(set(stops) - required, key=str):
            if n in graph:
                violations.append(f"Tour {b}: stop {n} is not needed by any order of the batch")

        # Distance: sum of Dijkstra shortest paths between consecutive nodes
        valid = [n for n in tour if n in graph]
        distance = sum(distances(u, v) for u, v in zip(valid[:-1], valid[1:]))
        pick_time = sum(order_pick_time[o] for o in known)
        duration = cfg.setup_time_per_tour_s + distance / cfg.walking_speed_m_per_s + pick_time
        rows.append(
            {
                "batch": b,
                "n_orders": len(batch),
                "n_lines": sum(order_lines_count[o] for o in known),
                "n_stops": len(stops),
                "weight_kg": weight,
                "distance_m": float(distance),
                "duration_s": float(duration),
            }
        )

    tours = pl.DataFrame(rows, schema=TOUR_SCHEMA)
    return FeasibilityReport(feasible=not violations, violations=violations, tours=tours)
