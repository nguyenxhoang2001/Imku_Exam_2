"""Solution of an instance: batches and their tours (Task 5).

Both heuristics (Task 4 and Task 7) return a Solution, so evaluation,
feasibility check and visualization work the same for both.
"""

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.instance import Instance
from src.warehouse_graph import WarehouseGraph


def tour_length(tour: np.ndarray, D: np.ndarray) -> float:
    """Return the walking distance of a tour in metres.

    Args:
        tour: tour as matrix indices, starting and ending at the depot
        D: distance matrix

    Returns:
        sum of the distances between consecutive stops
    """
    return float(D[tour[:-1], tour[1:]].sum())


def stop_labels(tour: np.ndarray, warehouse: WarehouseGraph) -> str:
    """Stops of a tour as "aisle-position" in walking order, e.g. "3-12 3-15 4-2".

    Args:
        tour: tour as matrix indices, starting and ending at the depot
        warehouse: warehouse graph (node labels ("pick", aisle, position))

    Returns:
        the stops between the depot visits, separated by spaces
    """
    return " ".join(f"{warehouse.nodes[i][1]}-{warehouse.nodes[i][2]}" for i in tour[1:-1])


@dataclass
class Solution:
    """Batches and tours for one instance.

    batches[b] holds the order positions of batch b (instance.order_ids[k]
    is the order ID), tours[b] the tour [depot, t_1, ..., t_k, depot] of
    batch b as matrix indices.
    """

    instance: Instance
    batches: list[np.ndarray]
    tours: list[np.ndarray]
    heuristic: str
    runtime_s: float

    @property
    def n_batches(self) -> int:
        """Number of batches (= number of tours)."""
        return len(self.batches)

    def tour_lengths(self) -> np.ndarray:
        """Walking distance of every tour in metres."""
        return np.array([tour_length(tour, self.instance.D) for tour in self.tours])

    def tour_durations(self) -> np.ndarray:
        """Duration of every tour in seconds: setup time + walking time +
        picking time of all order lines of the batch."""
        config = self.instance.config
        walking_times = self.tour_lengths() / config.walking_speed_m_per_s
        pick_times = np.array([self.instance.order_pick_times[b].sum() for b in self.batches])
        return config.setup_time_per_tour_s + walking_times + pick_times

    def total_distance(self) -> float:
        """Walking distance of all tours in metres."""
        return float(self.tour_lengths().sum())

    def total_duration(self) -> float:
        """Duration of all tours in seconds."""
        return float(self.tour_durations().sum())

    def summary(self) -> dict:
        """Key figures of the whole solution (one row of the evaluation table)."""
        n_orders = self.instance.n_orders
        return {
            "instance": self.instance.name,
            "date": self.instance.day,
            "slotting": self.instance.slotting,
            "heuristic": self.heuristic,
            "n_orders": n_orders,
            "n_tours": self.n_batches,
            "distance_m": self.total_distance(),
            "distance_per_order_m": self.total_distance() / n_orders,
            "duration_s": self.total_duration(),
            "runtime_s": self.runtime_s,
        }

    def to_dataframe(self) -> pl.DataFrame:
        """One row per tour with the orders and stops a picker has to walk."""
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