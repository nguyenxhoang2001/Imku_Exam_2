"""Feasibility check of a solution (Task 5).

check_feasibility() checks every requirement of the problem statement and
recomputes the walking distance and duration of each tour without relying on
anything the heuristics use. A checker that reused their code could not catch
their mistakes, so:
    - distances come straight from the NetworkX graph (Dijkstra), not from
      the distance matrix D
    - weights, picking times and pick locations come straight from the order
      lines (quantity * weight_kg, aisle and position), not from the per-order
      arrays of the instance (order_weights, order_pick_times, order_nodes)

The check covers six points:
    1. Every order is in exactly one batch: none is missing, none appears
       twice, there are no unknown orders, and no batch is empty.
    2. No batch has more orders than the cart has bins.
    3. No batch is heavier than the cart's maximum payload.
    4. There is one tour per batch, and every tour starts and ends at the
       depot without passing through it in between.
    5. Every stop is a pick location, none is visited twice, every pick
       location the batch needs is visited, and there are no extra stops.
    6. The walking distance and duration reported by the Solution class match
       the recomputed values.
"""

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from src.data_loader import WarehouseConfig
from src.solution import Solution
from src.warehouse_graph import DEPOT, pick_node

# Reported and recomputed values may differ by this much (rounding noise)
TOLERANCE = 1e-6
# Longer lists of order IDs are cut off in violation messages
MAX_IDS_IN_MESSAGE = 10


class GraphDistances:
    """Computes shortest walking distances directly on the NetworkX graph.

    Dijkstra runs once per start node, and all distances from that node are
    cached. Since every instance shares the same warehouse graph, one object
    can serve all checks of a run, which is much faster than calling
    nx.shortest_path_length for every pair of stops.
    """

    def __init__(self, graph: nx.Graph):
        self.graph = graph
        self._cache: dict = {}

    def __call__(self, a, b) -> float:
        """Returns the shortest walking distance between nodes a and b in metres."""
        if a not in self._cache:
            self._cache[a] = nx.single_source_dijkstra_path_length(self.graph, a, weight="weight")
        return float(self._cache[a][b])


@dataclass
class FeasibilityReport:
    """The result of check_feasibility for one solution.

    Attributes:
        instance_name: Name of the checked instance.
        heuristic: Heuristic that produced the solution.
        violations: Description of each violated point; an empty list means
            the solution is feasible.
        lengths: Recomputed walking distance of each tour in metres.
        durations: Recomputed duration of each tour in seconds.
    """

    instance_name: str
    heuristic: str
    violations: list[str] = field(default_factory=list)
    lengths: np.ndarray = field(default_factory=lambda: np.array([]))
    durations: np.ndarray = field(default_factory=lambda: np.array([]))

    @property
    def is_feasible(self) -> bool:
        """True if no point was violated."""
        return not self.violations

    def message(self) -> str:
        """Text for the console: a short note if feasible, otherwise every violation."""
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
    """Joins order IDs into text, cut off after MAX_IDS_IN_MESSAGE entries."""
    ids = [str(i) for i in ids]
    text = ", ".join(ids[:MAX_IDS_IN_MESSAGE])
    if len(ids) > MAX_IDS_IN_MESSAGE:
        text += f", ... ({len(ids)} in total)"
    return text


def _labels(nodes) -> str:
    """Writes pick locations as "aisle-position", e.g. ("pick", 3, 12) becomes "3-12".

    This deliberately does not reuse solution.stop_labels, because the
    checker should not depend on the code it checks.
    """
    texts = [
        f"{n[1]}-{n[2]}" if isinstance(n, tuple) and n[0] == "pick" else str(n) for n in nodes
    ]
    return ", ".join(texts)


def _order_data_from_lines(solution: Solution) -> tuple[dict, dict, dict]:
    """Works out weight, picking time and pick locations of each order from its lines.

    These values are taken straight from the order lines rather than from the
    per-order arrays that the heuristics use.

    Args:
        solution: The solution whose instance provides the order lines.

    Returns:
        Three dicts keyed by order ID: the weight in kg (sum of quantity times
        weight_kg), the picking time in seconds (fixed time plus time per unit
        for every line), and the set of pick location labels.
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
        # Picking time is charged for every order line, even at a shared stop
        line_time = config.pick_time_per_line_s + config.pick_time_per_unit_s * quantity
        pick_time[order_id] = pick_time.get(order_id, 0.0) + line_time
        locations.setdefault(order_id, set()).add(pick_node(aisle, position))
    return weight, pick_time, locations


def _check_assignment(solution: Solution, violations: list[str]) -> list[np.ndarray]:
    """Checks point 1: every order is in exactly one batch, and no batch is empty or
    contains unknown orders.

    Args:
        solution: The solution to check.
        violations: List that any violations found are appended to.

    Returns:
        The valid order positions of each batch, with unknown positions
        removed, so that the remaining checks can still run on a broken
        assignment.
    """
    n_orders = solution.instance.n_orders
    order_ids = solution.instance.order_ids
    count = np.zeros(n_orders, dtype=int)  # how many batches each order appears in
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


def _check_cart(
    b: int, ids: np.ndarray, weight: dict, config: WarehouseConfig, violations: list[str]
) -> None:
    """Checks points 2 and 3: the batch fits into the cart's bins and payload.

    Args:
        b: Number of the batch, counted from 1, used in the messages.
        ids: Order IDs of the batch.
        weight: Weight of each order in kg, keyed by order ID.
        config: Warehouse and cart parameters.
        violations: List that any violations found are appended to.
    """
    # Point 2: the batch fits into the cart's bins
    if len(ids) > config.cart_bins:
        violations.append(f"Batch {b}: {len(ids)} orders but only {config.cart_bins} bins")

    # Point 3: the batch is within the cart's payload
    batch_weight = sum(weight.get(order_id, 0.0) for order_id in ids)
    if batch_weight > config.cart_max_weight_kg + TOLERANCE:
        violations.append(
            f"Batch {b}: weight {batch_weight:.2f} kg exceeds payload "
            f"{config.cart_max_weight_kg} kg"
        )


def _check_tour(b: int, labels: list, needed: set, violations: list[str]) -> None:
    """Checks points 4 and 5: the tour runs from depot to depot and visits exactly
    the pick locations its batch needs.

    Args:
        b: Number of the tour, counted from 1, used in the messages.
        labels: Node labels of the tour in walking order.
        needed: Pick locations of all orders in the batch.
        violations: List that any violations found are appended to.
    """
    # Point 4: the tour starts and ends at the depot
    if len(labels) < 2 or labels[0] != DEPOT or labels[-1] != DEPOT:
        violations.append(f"Tour {b}: does not start and end at the depot")
    stops = labels[1:-1]
    if DEPOT in stops:
        violations.append(f"Tour {b}: returns to the depot in between")

    # Point 5: the stops are exactly the pick locations the batch needs
    stops_without_depot = [s for s in stops if s != DEPOT]
    not_pick = [s for s in stops_without_depot if s[0] != "pick"]
    if not_pick:
        violations.append(f"Tour {b}: stops that are not pick locations: {_labels(not_pick)}")
    if len(set(stops_without_depot)) < len(stops_without_depot):
        violations.append(f"Tour {b}: visits a pick location more than once")
    visited = set(stops_without_depot)
    missing = sorted(needed - visited)
    if missing:
        violations.append(f"Tour {b}: needed pick locations not visited: {_labels(missing)}")
    extra = sorted(s for s in visited - needed if s[0] == "pick")
    if extra:
        violations.append(f"Tour {b}: unneeded stops: {_labels(extra)}")


def _recompute_tour(
    labels: list,
    ids: np.ndarray,
    pick_time: dict,
    distances: GraphDistances,
    config: WarehouseConfig,
) -> tuple[float, float]:
    """Recomputes the walking distance and duration of one tour on the graph (point 6).

    Between two stops, the picker walks the shortest path.

    Args:
        labels: Node labels of the tour in walking order.
        ids: Order IDs of the batch.
        pick_time: Picking time of each order in seconds, keyed by order ID.
        distances: Shortest distances on the graph.
        config: Warehouse and cart parameters.

    Returns:
        The walking distance in metres and the duration in seconds.
    """
    length = sum(distances(u, v) for u, v in zip(labels[:-1], labels[1:]))
    picking = sum(pick_time.get(order_id, 0.0) for order_id in ids)
    duration = config.setup_time_per_tour_s + length / config.walking_speed_m_per_s + picking
    return length, duration


def _compare_with_reported(
    solution: Solution, lengths: np.ndarray, durations: np.ndarray, violations: list[str]
) -> None:
    """Checks point 6: the Solution class reports the same lengths and durations.

    The Solution class computes them with the distance matrix D, the check
    recomputes them on the graph, so both must agree up to TOLERANCE.

    Args:
        solution: The checked solution.
        lengths: Recomputed walking distance of each tour in metres.
        durations: Recomputed duration of each tour in seconds.
        violations: List that any violations found are appended to.
    """
    try:
        reported_lengths = solution.tour_lengths()
        reported_durations = solution.tour_durations()
    except IndexError:  # caused by unknown order positions, already reported above
        return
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


def check_feasibility(
    solution: Solution, distances: GraphDistances | None = None
) -> FeasibilityReport:
    """Checks all constraints of the problem and recomputes every tour on the graph.

    Args:
        solution: The solution to check, from either heuristic.
        distances: Shortest distances on the graph. Passing the same object to
            every check of a run reuses its cache; with None a new one is created.

    Returns:
        A report with the violated points and the recomputed lengths and
        durations of all tours.
    """
    instance = solution.instance
    config = instance.config
    warehouse = instance.warehouse
    if distances is None:
        distances = GraphDistances(warehouse.graph)
    violations: list[str] = []

    # Point 1: every order is assigned to exactly one batch
    batches = _check_assignment(solution, violations)
    weight, pick_time, locations = _order_data_from_lines(solution)
    for order_id in instance.order_ids:
        if order_id not in locations:
            violations.append(f"Order {order_id} has no order lines")

    # Point 4 (first part): there is one tour per batch
    if len(solution.tours) != len(batches):
        violations.append(
            f"{len(batches)} batches but {len(solution.tours)} tours (must be one tour per batch)"
        )

    # Points 2 to 6 for every batch and its tour
    lengths, durations = [], []
    for b, (batch, tour) in enumerate(zip(batches, solution.tours), start=1):
        ids = instance.order_ids[batch]
        _check_cart(b, ids, weight, config, violations)

        tour = np.asarray(tour, dtype=int)
        if tour.size == 0 or (tour < 0).any() or (tour >= len(warehouse.nodes)).any():
            violations.append(f"Tour {b}: contains invalid node indices")
            lengths.append(np.nan)
            durations.append(np.nan)
            continue
        labels = [warehouse.nodes[i] for i in tour]
        needed = set().union(*(locations.get(order_id, set()) for order_id in ids))
        _check_tour(b, labels, needed, violations)

        length, duration = _recompute_tour(labels, ids, pick_time, distances, config)
        lengths.append(length)
        durations.append(duration)

    lengths = np.array(lengths, dtype=float)
    durations = np.array(durations, dtype=float)
    if len(solution.tours) == len(batches) and not np.isnan(lengths).any():
        _compare_with_reported(solution, lengths, durations, violations)

    return FeasibilityReport(
        instance_name=instance.name,
        heuristic=solution.heuristic,
        violations=violations,
        lengths=lengths,
        durations=durations,
    )
