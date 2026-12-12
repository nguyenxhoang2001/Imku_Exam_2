"""The solution of an instance: its batches and their tours (Task 5).

Both heuristics (Task 4 and Task 7) return a Solution, so the feasibility
check, the plots and the evaluation work the same way for either of them.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.instance import Instance
from src.warehouse_graph import WarehouseGraph


def tour_length(tour: np.ndarray, D: np.ndarray) -> float:
    """Computes the walking distance of a tour in metres.

    Args:
        tour: The tour as matrix indices, starting and ending at the depot.
        D: Distance matrix.

    Returns:
        The sum of the distances between consecutive stops.
    """
    return float(D[tour[:-1], tour[1:]].sum())


def stop_labels(tour: np.ndarray, warehouse: WarehouseGraph) -> str:
    """Writes the stops of a tour as "aisle-position" in walking order, e.g. "3-12 3-15 4-2".

    Args:
        tour: The tour as matrix indices, starting and ending at the depot.
        warehouse: The warehouse graph, used to turn matrix indices into node labels.

    Returns:
        The stops between leaving and returning to the depot, separated by spaces.
    """
    return " ".join(f"{warehouse.nodes[i][1]}-{warehouse.nodes[i][2]}" for i in tour[1:-1])


@dataclass
class Solution:
    """The batches and tours found for one instance.

    Attributes:
        instance: The instance that was solved.
        batches: Order positions of each batch; the ID of the order at
            position k is instance.order_ids[k].
        tours: The tour [depot, t_1, ..., t_k, depot] of each batch, as
            matrix indices. tours[b] belongs to batches[b].
        heuristic: Name of the heuristic that produced the solution.
        runtime_s: How long the heuristic took, in seconds.
    """

    instance: Instance
    batches: list[np.ndarray]
    tours: list[np.ndarray]
    heuristic: str
    runtime_s: float

    @property
    def n_batches(self) -> int:
        """Number of batches, which is also the number of tours."""
        return len(self.batches)

    def tour_lengths(self) -> np.ndarray:
        """Walking distance of each tour in metres."""
        return np.array([tour_length(tour, self.instance.D) for tour in self.tours])

    def tour_durations(self) -> np.ndarray:
        """Duration of each tour in seconds.

        A tour takes the setup time, plus the walking time, plus the picking
        time of every order line in the batch. Picking time counts per line,
        even when several lines share a stop.
        """
        config = self.instance.config
        walking_times = self.tour_lengths() / config.walking_speed_m_per_s
        pick_times = np.array([self.instance.order_pick_times[b].sum() for b in self.batches])
        return config.setup_time_per_tour_s + walking_times + pick_times

    def total_distance(self) -> float:
        """Total walking distance of all tours in metres."""
        return float(self.tour_lengths().sum())

    def total_duration(self) -> float:
        """Total duration of all tours in seconds."""
        return float(self.tour_durations().sum())

    def summary(self) -> dict:
        """Key figures of the whole solution, as one row for the summary table."""
        n_orders = self.instance.n_orders
        distance = self.total_distance()
        return {
            "instance": self.instance.name,
            "date": self.instance.day,
            "slotting": self.instance.slotting,
            "heuristic": self.heuristic,
            "n_orders": n_orders,
            "n_tours": self.n_batches,
            "distance_m": distance,
            "distance_per_order_m": distance / n_orders,
            "duration_s": self.total_duration(),
            "runtime_s": self.runtime_s,
        }

    def to_dataframe(self) -> pl.DataFrame:
        """Lists every tour as one row, with the orders and stops a picker has to walk."""
        instance = self.instance
        return pl.DataFrame(
            {
                "instance": instance.name,
                "slotting": instance.slotting,
                "heuristic": self.heuristic,
                "tour": np.arange(1, self.n_batches + 1),
                "order_ids": [
                    " ".join(str(order_id) for order_id in instance.order_ids[b])
                    for b in self.batches
                ],
                "stops": [stop_labels(tour, instance.warehouse) for tour in self.tours],
                "n_orders": [len(b) for b in self.batches],
                "n_stops": [len(tour) - 2 for tour in self.tours],
                "weight_kg": [instance.order_weights[b].sum() for b in self.batches],
                "length_m": self.tour_lengths(),
                "duration_s": self.tour_durations(),
            }
        )
