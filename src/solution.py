"""Solution representation (Task 5).

A Solution stores the result of a heuristic in a form that does not depend
on the heuristic's internals: batches as lists of order IDs and tours as
lists of graph node labels (DEPOT, ("pick", aisle, position)).
"""

from dataclasses import dataclass, field

import numpy as np

from src.instance import Instance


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
