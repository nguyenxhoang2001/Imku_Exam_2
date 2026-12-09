"""Extended picking heuristic (Task 7).

The construction phase is the same as in Algorithm 1 (batches and
nearest-neighbour tours). The improvement phase is replaced by a randomized
local search: in every iteration a random number decides whether
    - the relocate operator moves a random order to another batch (and, if
      that cart is full, moves one of its orders back), or
    - 2-opt improves a random tour that changed since its last 2-opt.
Only moves that shorten the total walking distance are applied, so every
solution stays feasible. The phase ends after max_no_improvement iterations
in a row without improvement.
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
    savings[k]   estimated shortening of k's tour if order k is taken out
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
        self.D = instance.D
        self.rng = np.random.default_rng(seed)
        self.batches = [[int(k) for k in batch] for batch in batches]
        self.tours = construct_tours(instance, self.batches)
        self.lengths = np.array([tour_length(tour, self.D) for tour in self.tours])
        self.loads = np.array([instance.order_weights[batch].sum() for batch in self.batches])
        self.batch_of = np.empty(instance.n_orders, dtype=int)
        for b, batch in enumerate(self.batches):
            self.batch_of[batch] = b
        self.changed = np.ones(len(self.batches), dtype=bool)

        # All pick locations of all orders as one flat array (as in construct_batches),
        # so that a value per location can be summed per order with one bincount
        n_nodes = np.array([len(nodes) for nodes in instance.order_nodes])
        self.owner = np.repeat(np.arange(instance.n_orders), n_nodes)
        self.all_nodes = np.concatenate(instance.order_nodes)
        self.savings = np.zeros(instance.n_orders)
        for b in range(len(self.batches)):
            self.update_savings(b)
        self.update_edges()

    # ------------------------------------------------------------------
    # Bookkeeping
    # ------------------------------------------------------------------
    def update_savings(self, b: int) -> None:
        """Estimate for every order of batch b how much its tour shortens without it.

        A stop saves d(prev, stop) + d(stop, next) - d(prev, next) when it is
        removed alone. An order saves the sum over the stops that no other
        order of the batch needs.
        """
        if not self.batches[b]:
            return
        tour = self.tours[b]
        stop_saving = np.zeros(len(self.D))
        before, stops, after = tour[:-2], tour[1:-1], tour[2:]
        stop_saving[stops] = (
            self.D[before, stops] + self.D[stops, after] - self.D[before, after]
        )
        batch_nodes_all = np.concatenate([self.instance.order_nodes[k] for k in self.batches[b]])
        n_orders_at = np.bincount(batch_nodes_all, minlength=len(self.D))
        for k in self.batches[b]:
            nodes = self.instance.order_nodes[k]
            self.savings[k] = stop_saving[nodes[n_orders_at[nodes] == 1]].sum()

    def update_edges(self) -> None:
        """Store all edges (consecutive stops) of all tours in flat arrays."""
        self.edge_from = np.concatenate([tour[:-1] for tour in self.tours])
        self.edge_to = np.concatenate([tour[1:] for tour in self.tours])
        self.edge_length = self.D[self.edge_from, self.edge_to]
        # index of the first edge of every tour (each tour has at least one edge)
        self.edge_start = np.cumsum([0] + [len(tour) - 1 for tour in self.tours[:-1]])

    def tour_without(self, b: int, order: int) -> np.ndarray:
        """Tour of batch b without the stops that only the order needs."""
        others = [k for k in self.batches[b] if k != order]
        if not others:
            return self.tours[b][[0, -1]]  # batch becomes empty
        nodes = np.setdiff1d(self.instance.order_nodes[order], batch_nodes(self.instance, others))
        return remove_stops(self.tours[b], nodes)

    def tour_with(self, tour: np.ndarray, order: int) -> np.ndarray:
        """Tour with the order's stops inserted (stops already in the tour are free)."""
        new_stops = np.setdiff1d(self.instance.order_nodes[order], tour)
        return insert_stops(tour, new_stops, self.D)

    # ------------------------------------------------------------------
    # Relocate operator
    # ------------------------------------------------------------------
    def relocate(self, order: int) -> bool:
        """Relocate operator: move the order to another batch; if that cart is
        full, move one of its orders back (exchange).

        1. Estimate the change of the total walking distance for every
           possible move (target batches with a free bin) and every possible
           exchange partner (orders of other batches) at once.
        2. Build the two new tours only for the best estimate.
        3. Apply it if the exact total walking distance becomes shorter.
        Infeasible moves (bins or payload exceeded) are never evaluated. A
        batch that becomes empty is dropped.

        Args:
            order: position of the order to move

        Returns:
            True if the solution was changed
        """
        instance, D = self.instance, self.D
        config = instance.config
        weights = instance.order_weights
        source = self.batch_of[order]
        source_tour = self.tour_without(source, order)
        saving = self.lengths[source] - tour_length(source_tour, D)

        # Detour of inserting the order's stops into every tour: for each stop the
        # cheapest edge of the tour, summed over the stops (reduceat: min per tour)
        nodes = instance.order_nodes[order]
        detours = D[nodes][:, self.edge_from] + D[nodes][:, self.edge_to] - self.edge_length
        insert_order = np.minimum.reduceat(detours, self.edge_start, axis=1).sum(axis=0)

        # Detour of inserting every other order into the source tour without the order
        node_detours = (
            D[:, source_tour[:-1]] + D[:, source_tour[1:]] - D[source_tour[:-1], source_tour[1:]]
        ).min(axis=1)
        insert_into_source = np.bincount(
            self.owner, weights=node_detours[self.all_nodes], minlength=instance.n_orders
        )

        # Move: target batches with a free bin and enough payload
        n_orders = np.array([len(batch) for batch in self.batches])
        can_move = (
            (n_orders > 0)
            & (n_orders < config.cart_bins)
            & (self.loads + weights[order] <= config.cart_max_weight_kg)
        )
        can_move[source] = False
        move_estimate = np.where(can_move, insert_order - saving, np.inf)

        # Exchange: partner q from another batch, both carts within the payload
        partner_batch = self.batch_of
        can_swap = (
            (partner_batch != source)
            & (self.loads[source] - weights[order] + weights <= config.cart_max_weight_kg)
            & (self.loads[partner_batch] - weights + weights[order] <= config.cart_max_weight_kg)
        )
        swap_estimate = np.where(
            can_swap,
            insert_order[partner_batch] - self.savings + insert_into_source - saving,
            np.inf,
        )

        target = int(move_estimate.argmin())
        partner = int(swap_estimate.argmin())
        if min(move_estimate[target], swap_estimate[partner]) >= -EPSILON:
            return False  # not even the best estimate shortens the tours
        if move_estimate[target] <= swap_estimate[partner]:
            partner = None
            target_tour = self.tour_with(self.tours[target], order)
        else:
            target = int(partner_batch[partner])
            source_tour = self.tour_with(source_tour, partner)
            target_tour = self.tour_with(self.tour_without(target, partner), order)

        delta = (
            tour_length(source_tour, D)
            + tour_length(target_tour, D)
            - self.lengths[source]
            - self.lengths[target]
        )
        if delta >= -EPSILON:
            return False
        self.apply(order, source, target, partner, source_tour, target_tour)
        return True

    def apply(
        self,
        order: int,
        source: int,
        target: int,
        partner: int | None,
        source_tour: np.ndarray,
        target_tour: np.ndarray,
    ) -> None:
        """Move the order from source to target (and the partner back) and store the new tours."""
        weights = self.instance.order_weights
        moves = [(order, source, target)]
        if partner is not None:
            moves.append((partner, target, source))
        for k, from_batch, to_batch in moves:
            self.batches[from_batch].remove(k)
            self.batches[to_batch].append(k)
            self.batch_of[k] = to_batch
            self.loads[from_batch] -= weights[k]
            self.loads[to_batch] += weights[k]
        for b, tour in ((source, source_tour), (target, target_tour)):
            self.tours[b] = tour
            self.lengths[b] = tour_length(tour, self.D)
            self.changed[b] = True
            self.update_savings(b)
        self.update_edges()

    # ------------------------------------------------------------------
    # 2-opt and improvement phase
    # ------------------------------------------------------------------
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
        tour = two_opt(self.tours[b], self.D)
        length = tour_length(tour, self.D)
        if length < self.lengths[b] - EPSILON:
            self.tours[b], self.lengths[b] = tour, length
            self.update_savings(b)
            self.update_edges()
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