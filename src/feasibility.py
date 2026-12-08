"""Feasibility check of a solution (Task 5).

[ADDED - Task 5] This whole file is new.

check_feasibility() controls every aspect of the problem statement and
recomputes walking distance and duration of every tour INDEPENDENTLY of the
heuristic:
    - distances come directly from the NetworkX graph (Dijkstra), not from
      the NumPy distance matrix D that the heuristics use
    - weights, pick times and pick locations come directly from the order
      lines (quantity * weight_kg, aisle/position), not from the per-order
      arrays (order_weights, order_pick_times, order_nodes) of the instance

Checked points:
    1. every order of the instance is in exactly one batch
       (none missing, none twice, no unknown orders), no empty batches
    2. orders per batch <= number of bins of the cart
    3. weight per batch <= maximum payload of the cart
    4. one tour per batch, every tour starts and ends at the depot and does
       not return to the depot in between
    5. every stop is a pick location, no pick location is visited twice,
       every pick location needed by the batch is visited, no unneeded stop
    6. walking distance and duration reported by the Solution class are equal
       to the independently recomputed values
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from src.solution import Solution
from src.warehouse_graph import DEPOT, pick_node

# Allowed difference between reported and recomputed values (rounding noise)
TOLERANCE = 1e-6
# Maximum number of order IDs written into one violation message
MAX_IDS_IN_MESSAGE = 10


class GraphDistances:
    """Shortest walking distances computed directly on the NetworkX graph.

    For every start node, Dijkstra is run once and all distances from that
    node are cached. The warehouse graph is the same for all instances, so
    one object can be reused for all checks of a run (much faster than one
    nx.shortest_path_length call per pair of stops).
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self._cache: dict = {}

    def __call__(self, a, b) -> float:
        """Shortest walking distance between the node labels a and b in metres."""
        if a not in self._cache:
            self._cache[a] = nx.single_source_dijkstra_path_length(self.graph, a, weight="weight")
        return float(self._cache[a][b])


@dataclass
class FeasibilityReport:
    """Result of check_feasibility for one solution.

    violations   list of violated points (empty = feasible)
    lengths      independently recomputed walking distance of every tour (m)
    durations    independently recomputed duration of every tour (s)
    """

    instance_name: str
    heuristic: str
    violations: list[str] = field(default_factory=list)
    lengths: np.ndarray = field(default_factory=lambda: np.array([]))
    durations: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def is_feasible(self) -> bool:
        return not self.violations

    def message(self) -> str:
        """Text for the console: short note if feasible, otherwise all violations."""
        head = f"{self.instance_name} ({self.heuristic})"
        if self.is_feasible:
            return (
                f"{head}: solution is feasible - {len(self.lengths)} tours, "
                f"{self.lengths.sum():.1f} m, {self.durations.sum() / 3600:.2f} h "
                f"(recomputed with the graph)"
            )
        lines = [f"{head}: solution is NOT feasible, {len(self.violations)} violation(s):"]
        lines += [f"  - {v}" for v in self.violations]
        return "\n".join(lines)

    def summary(self) -> dict:
        """One row for the feasibility table in the output folder."""
        return {
            "instance": self.instance_name,
            "heuristic": self.heuristic,
            "feasible": self.is_feasible,
            "n_violations": len(self.violations),
            "recomputed_distance_m": float(self.lengths.sum()),
            "recomputed_duration_s": float(self.durations.sum()),
        }


def _short_list(ids) -> str:
    """Order IDs as text, shortened to MAX_IDS_IN_MESSAGE entries."""
    ids = [str(i) for i in ids]
    text = ", ".join(ids[:MAX_IDS_IN_MESSAGE])
    if len(ids) > MAX_IDS_IN_MESSAGE:
        text += f", ... ({len(ids)} in total)"
    return text


def _labels(nodes) -> str:
    """Pick location labels as "aisle-position", e.g. [("pick", 3, 12)] -> "3-12"."""
    texts = [
        f"{n[1]}-{n[2]}" if isinstance(n, tuple) and n[0] == "pick" else str(n) for n in nodes
    ]
    return ", ".join(texts)


def _order_data_from_lines(solution: Solution) -> tuple[dict, dict, dict]:
    """Weight, pick time and pick locations per order ID, taken directly from
    the order lines (not from the per-order arrays the heuristics use).

    Returns:
        weight[order_id]     sum of quantity * weight_kg in kg
        pick_time[order_id]  sum of (fixed time + time per unit * quantity) in s
        locations[order_id]  set of pick location labels ("pick", aisle, position)
    """
    config = solution.instance.config
    weight: dict = {}
    pick_time: dict = {}
    locations: dict = {}
    rows = solution.instance.order_lines.select(
        "order_id", "quantity", "weight_kg", "aisle", "position"
    ).iter_rows()
    for order_id, quantity, weight_kg, aisle, position in rows:
        weight[order_id] = weight.get(order_id, 0.0) + quantity * weight_kg
        # pick time is charged for EVERY order line, even at a shared stop
        line_time = config.pick_time_per_line_s + config.pick_time_per_unit_s * quantity
        pick_time[order_id] = pick_time.get(order_id, 0.0) + line_time
        locations.setdefault(order_id, set()).add(pick_node(aisle, position))
    return weight, pick_time, locations


def _check_assignment(solution: Solution, violations: list[str]) -> list[np.ndarray]:
    """Point 1: every order in exactly one batch, no unknown orders, no empty batch.

    Returns:
        per batch the valid order positions (unknown positions removed), so the
        following checks can continue even if the assignment is broken
    """
    n_orders = solution.instance.n_orders
    order_ids = solution.instance.order_ids
    count = np.zeros(n_orders, dtype=int)  # how often each order is assigned
    valid_batches = []
    for b, batch in enumerate(solution.batches, start=1):
        batch = np.asarray(batch, dtype=int)
        if batch.size == 0:
            violations.append(f"Batch {b} is empty")
        is_known = (batch >= 0) & (batch < n_orders)
        if not is_known.all():
            violations.append(
                f"Batch {b} contains unknown orders (positions {_short_list(batch[~is_known])})"
            )
        np.add.at(count, batch[is_known], 1)
        valid_batches.append(batch[is_known])

    missing = order_ids[count == 0]
    if missing.size:
        violations.append(f"{missing.size} order(s) not assigned to any batch: {_short_list(missing)}")
    twice = order_ids[count > 1]
    if twice.size:
        violations.append(f"{twice.size} order(s) assigned to several batches: {_short_list(twice)}")
    return valid_batches


def check_feasibility(
    solution: Solution, distances: GraphDistances | None = None
) -> FeasibilityReport:
    """Check all constraints of the problem and recompute every tour with the graph.

    Args:
        solution: the solution to check (from any heuristic)
        distances: shortest-path oracle on the graph; pass one object for all
            checks of a run to reuse its cache (None = create a new one)

    Returns:
        report with the list of violated points and the recomputed lengths and
        durations of all tours
    """
    instance = solution.instance
    config = instance.config
    warehouse = instance.warehouse
    if distances is None:
        distances = GraphDistances(warehouse.graph)
    violations: list[str] = []

    # --- Point 1: assignment of orders to batches ---------------------------
    batches = _check_assignment(solution, violations)
    weight, pick_time, locations = _order_data_from_lines(solution)
    for order_id in instance.order_ids:
        if order_id not in locations:
            violations.append(f"Order {order_id} has no order lines")

    # --- Point 4: one tour per batch -------------------------------------------
    if len(solution.tours) != len(batches):
        violations.append(
            f"{len(batches)} batches but {len(solution.tours)} tours (must be one tour per batch)"
        )

    lengths, durations = [], []
    for b, (batch, tour) in enumerate(zip(batches, solution.tours), start=1):
        ids = instance.order_ids[batch]

        # --- Point 2: number of orders <= number of bins -----------------------
        if len(ids) > config.cart_bins:
            violations.append(f"Batch {b}: {len(ids)} orders but only {config.cart_bins} bins")

        # --- Point 3: weight <= maximum payload -------------------------------
        batch_weight = sum(weight.get(order_id, 0.0) for order_id in ids)
        if batch_weight > config.cart_max_weight_kg + TOLERANCE:
            violations.append(
                f"Batch {b}: weight {batch_weight:.2f} kg exceeds payload "
                f"{config.cart_max_weight_kg} kg"
            )

        # --- Point 4: start and end at the depot ------------------------------
        tour = np.asarray(tour, dtype=int)
        if tour.size == 0 or (tour < 0).any() or (tour >= len(warehouse.nodes)).any():
            violations.append(f"Tour {b}: contains invalid node indices")
            lengths.append(np.nan)
            durations.append(np.nan)
            continue
        labels = [warehouse.nodes[i] for i in tour]
        if len(labels) < 2 or labels[0] != DEPOT or labels[-1] != DEPOT:
            violations.append(f"Tour {b}: does not start and end at the depot")
        stops = labels[1:-1]
        if DEPOT in stops:
            violations.append(f"Tour {b}: returns to the depot in between")

        # --- Point 5: stops = pick locations needed by the batch --------------
        stops_without_depot = [s for s in stops if s != DEPOT]
        not_pick = [s for s in stops_without_depot if s[0] != "pick"]
        if not_pick:
            violations.append(f"Tour {b}: stops that are not pick locations: {_labels(not_pick)}")
        if len(set(stops_without_depot)) < len(stops_without_depot):
            violations.append(f"Tour {b}: visits a pick location more than once")
        needed = set().union(*(locations.get(order_id, set()) for order_id in ids))
        visited = set(stops_without_depot)
        missing = sorted(needed - visited)
        if missing:
            violations.append(f"Tour {b}: needed pick locations not visited: {_labels(missing)}")
        extra = sorted(s for s in visited - needed if s[0] == "pick")
        if extra:
            violations.append(f"Tour {b}: unneeded stops: {_labels(extra)}")

        # --- Point 6: recompute length and duration with the graph ------------
        # between two stops the picker walks the shortest path in the graph
        length = sum(distances(u, v) for u, v in zip(labels[:-1], labels[1:]))
        picking = sum(pick_time.get(order_id, 0.0) for order_id in ids)
        duration = (
            config.setup_time_per_tour_s + length / config.walking_speed_m_per_s + picking
        )
        lengths.append(length)
        durations.append(duration)

    # Compare with what the Solution class reports (computed with matrix D)
    lengths = np.array(lengths, dtype=float)
    durations = np.array(durations, dtype=float)
    if len(solution.tours) == len(batches) and not np.isnan(lengths).any():
        try:
            reported_lengths = solution.tour_lengths()
            reported_durations = solution.tour_durations()
        except IndexError:  # unknown order positions, already reported above
            reported_lengths, reported_durations = lengths, durations
        for b in np.flatnonzero(np.abs(reported_lengths - lengths) > TOLERANCE):
            violations.append(
                f"Tour {b + 1}: reported length {reported_lengths[b]:.3f} m differs from "
                f"recomputed {lengths[b]:.3f} m"
            )
        for b in np.flatnonzero(np.abs(reported_durations - durations) > TOLERANCE):
            violations.append(
                f"Tour {b + 1}: reported duration {reported_durations[b]:.3f} s differs from "
                f"recomputed {durations[b]:.3f} s"
            )

    return FeasibilityReport(
        instance_name=instance.name,
        heuristic=solution.heuristic,
        violations=violations,
        lengths=lengths,
        durations=durations,
    )
