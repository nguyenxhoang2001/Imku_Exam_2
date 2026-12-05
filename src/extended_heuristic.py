"""Extended picking heuristic (Task 7).

The construction phase is the same as in Algorithm 1 (batches and
nearest-neighbour tours). The improvement phase is replaced by a randomized
local search: in every iteration a random number decides whether
    - the relocate operator moves a random order to another batch, or
    - 2-opt improves a random tour that changed since its last 2-opt.
Only moves that shorten the total walking distance are applied. The phase
ends after max_no_improvement iterations in a row without improvement.
"""

import time

import numpy as np

from src.heuristic import EPSILON, batch_nodes, construct_batches, construct_tours, two_opt
from src.instance import Instance
from src.solution import Solution, tour_length


def remove_stops(tour: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Return the tour without the given stops; the other stops keep their order.

    Args:
        tour: tour as matrix indices
        nodes: stops to remove (never the depot)

    Returns:
        the shortened tour
    """
    return tour[~np.isin(tour, nodes)]


def insert_stops(tour: np.ndarray, nodes: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Insert each node where it adds the least walking distance (cheapest insertion).

    Inserting node v between t_p and t_p+1 adds d(t_p, v) + d(v, t_p+1) - d(t_p, t_p+1).

    Args:
        tour: tour as matrix indices, starting and ending at the depot
        nodes: stops to insert (not yet in the tour)
        D: distance matrix

    Returns:
        the extended tour
    """
    for node in nodes:
        detour = D[tour[:-1], node] + D[node, tour[1:]] - D[tour[:-1], tour[1:]]
        tour = np.insert(tour, int(detour.argmin()) + 1, node)
    return tour


class ExtendedHeuristic:
    """Batches and tours of one instance during the randomized improvement phase.

    batches[b]   order positions of batch b (empty list if the batch was dropped)
    tours[b]     tour of batch b ([depot, depot] if the batch is empty)
    lengths[b]   walking distance of tours[b]
    loads[b]     total weight of batch b
    batch_of[k]  batch of order k
    changed[b]   True if tours[b] changed since its last 2-opt
    """

    def __init__(self, instance: Instance, batches: list[np.ndarray], seed: int):
        """Start from the given batches with nearest-neighbour tours.

        Args:
            instance: the instance to solve
            batches: start batches (order positions), e.g. from construct_batches
            seed: seed of the random number generator
        """
        self.instance = instance
        self.rng = np.random.default_rng(seed)
        D = instance.D
        self.batches = [[int(k) for k in batch] for batch in batches]
        self.tours = construct_tours(instance, self.batches)
        self.lengths = np.array([tour_length(tour, D) for tour in self.tours])
        self.loads = np.array([instance.order_weights[batch].sum() for batch in self.batches])
        self.batch_of = np.empty(instance.n_orders, dtype=int)
        for b, batch in enumerate(self.batches):
            self.batch_of[batch] = b
        self.changed = np.ones(len(self.batches), dtype=bool)

    def relocate(self, order: int) -> bool:
        """Relocate operator: move the order to the batch where it shortens the
        total walking distance most.

        The order's stops are removed from the source tour unless another order
        of the batch still needs them, and inserted into the target tour by
        cheapest insertion. A batch that becomes empty is dropped.

        Args:
            order: position of the order to move

        Returns:
            True if the order was moved
        """
        instance = self.instance
        config = instance.config
        source = self.batch_of[order]
        nodes = instance.order_nodes[order]
        weight = instance.order_weights[order]

        # Possible targets: other, not empty batches with a free bin and enough payload
        n_orders = np.array([len(batch) for batch in self.batches])
        fits = (
            (n_orders > 0)
            & (n_orders < config.cart_bins)
            & (self.loads + weight <= config.cart_max_weight_kg)
        )
        fits[source] = False
        targets = np.flatnonzero(fits)
        if len(targets) == 0:
            return False

        # Source tour without the order
        others = [k for k in self.batches[source] if k != order]
        if others:
            still_needed = batch_nodes(instance, others)
            source_tour = remove_stops(self.tours[source], np.setdiff1d(nodes, still_needed))
        else:
            source_tour = self.tours[source][[0, -1]]  # batch becomes empty
        saving = self.lengths[source] - tour_length(source_tour, instance.D)

        # Best target: largest decrease of the total walking distance
        best_delta, best_target, best_tour = -EPSILON, None, None
        for target in targets:
            new_stops = np.setdiff1d(nodes, self.tours[target])  # shared stops are free
            target_tour = insert_stops(self.tours[target], new_stops, instance.D)
            delta = tour_length(target_tour, instance.D) - self.lengths[target] - saving
            if delta < best_delta:
                best_delta, best_target, best_tour = delta, target, target_tour
        if best_target is None:
            return False

        self.batches[source].remove(order)
        self.batches[best_target].append(order)
        self.batch_of[order] = best_target
        self.loads[source] -= weight
        self.loads[best_target] += weight
        for b, tour in ((source, source_tour), (best_target, best_tour)):
            self.tours[b] = tour
            self.lengths[b] = tour_length(tour, instance.D)
            self.changed[b] = True
        return True

    def improve_random_tour(self) -> bool:
        """Apply 2-opt to a random tour that changed since its last 2-opt.

        Returns:
            True if the tour became shorter
        """
        candidates = np.flatnonzero(self.changed)
        if len(candidates) == 0:
            return False
        b = int(self.rng.choice(candidates))
        self.changed[b] = False
        tour = two_opt(self.tours[b], self.instance.D)
        length = tour_length(tour, self.instance.D)
        if length < self.lengths[b] - EPSILON:
            self.tours[b], self.lengths[b] = tour, length
            return True
        return False

    def run(self, p_relocate: float, max_no_improvement: int) -> None:
        """Randomized improvement phase (replaces lines 11-15 of Algorithm 1).

        Args:
            p_relocate: probability of choosing the relocate operator instead of 2-opt
            max_no_improvement: stop after this many iterations in a row
                without improvement
        """
        no_improvement = 0
        while no_improvement < max_no_improvement:
            if self.rng.random() < p_relocate:
                order = int(self.rng.integers(self.instance.n_orders))
                improved = self.relocate(order)
            else:
                improved = self.improve_random_tour()
            no_improvement = 0 if improved else no_improvement + 1

    def to_solution(self, runtime_s: float) -> Solution:
        """Return the current batches and tours as a Solution; empty batches are dropped."""
        kept = [b for b, batch in enumerate(self.batches) if batch]
        return Solution(
            self.instance,
            batches=[np.array(self.batches[b]) for b in kept],
            tours=[self.tours[b] for b in kept],
            heuristic="extended",
            runtime_s=runtime_s,
        )


def extended_picking_heuristic(
    instance: Instance, seed: int, p_relocate: float, max_no_improvement: int
) -> Solution:
    """Solve an instance with the construction phase of Algorithm 1 and the
    randomized improvement phase (relocate operator or 2-opt).

    Args:
        instance: the instance to solve
        seed: seed of the random number generator
        p_relocate: probability of choosing the relocate operator instead of 2-opt
        max_no_improvement: stop after this many iterations in a row without improvement

    Returns:
        the solution with the batches and their improved tours
    """
    start_time = time.perf_counter()
    search = ExtendedHeuristic(instance, construct_batches(instance), seed)
    search.run(p_relocate, max_no_improvement)
    return search.to_solution(time.perf_counter() - start_time)