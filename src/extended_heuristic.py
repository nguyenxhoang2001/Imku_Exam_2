"""Extended picking heuristic (Task 7).

The heuristic builds its batches and nearest-neighbour tours exactly as
Algorithm 1 does. The difference is in the improvement phase, which becomes a
randomized local search. In every iteration a random number decides between
two steps:
    - the relocate operator moves a random order to another batch. If that
      cart is already full, one of its orders is moved back in exchange.
    - 2-opt improves a random tour that has changed since its last 2-opt.
Moves that would break the cart limits are never considered, and a move is
only applied if it shortens the total walking distance. The phase ends after
max_no_improvement iterations in a row without any improvement.
"""

import time

import numpy as np

from src.heuristic import (
    EPSILON,
    batch_nodes,
    construct_batches,
    construct_tours,
    flatten_order_nodes,
    two_opt,
)
from src.instance import Instance
from src.solution import Solution, tour_length


def remove_stops(tour: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Takes the given stops out of a tour; the remaining stops keep their order.

    Args:
        tour: The tour as matrix indices.
        nodes: The stops to remove. The depot must not be among them.

    Returns:
        The shortened tour.
    """
    return tour[~np.isin(tour, nodes)]


def insert_stops(tour: np.ndarray, nodes: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Inserts each node where it adds the least walking distance (cheapest insertion).

    Putting node v between t_p and t_p+1 adds d(t_p, v) + d(v, t_p+1) - d(t_p, t_p+1)
    to the tour. The nodes are inserted one after another, so later nodes can
    also be placed next to earlier ones.

    Args:
        tour: The tour as matrix indices, starting and ending at the depot.
        nodes: The stops to insert. None of them may be in the tour yet.
        D: Distance matrix.

    Returns:
        The extended tour.
    """
    for node in nodes:
        detour = D[tour[:-1], node] + D[node, tour[1:]] - D[tour[:-1], tour[1:]]
        tour = np.insert(tour, int(detour.argmin()) + 1, node)
    return tour


class ExtendedHeuristic:
    """Holds the batches and tours of one instance during the improvement phase.

    Several values are kept up to date after every move, so the operators
    don't have to recompute them from scratch each time.

    Attributes:
        batches: Order positions of each batch. A batch that has been emptied
            stays as an empty list until to_solution drops it.
        tours: The tour of each batch; an empty batch has the tour [depot, depot].
        lengths: Walking distance of each tour.
        loads: Total weight of each batch.
        batch_of: For each order, the batch it currently belongs to.
        savings: For each order, an estimate of how much shorter its tour
            would become without it.
        changed: For each batch, whether its tour changed since its last 2-opt.
    """

    def __init__(self, instance: Instance, batches: list[np.ndarray], seed: int):
        """Sets up the search from the given batches with nearest-neighbour tours.

        Args:
            instance: The instance to solve.
            batches: Start batches as order positions, usually from construct_batches.
            seed: Seed of the random number generator.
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

        # The same flat arrays as in construct_batches, so that a value per pick
        # location can be summed per order with a single bincount
        _, self.owner, self.all_nodes = flatten_order_nodes(instance)
        self.savings = np.zeros(instance.n_orders)
        for b in range(len(self.batches)):
            self.update_savings(b)
        self.update_edges()

    # Bookkeeping, called after every change to a tour

    def update_savings(self, b: int) -> None:
        """Estimates, for every order in batch b, how much shorter its tour gets without it.

        Removing a single stop saves d(prev, stop) + d(stop, next) - d(prev, next).
        An order can only free the stops that no other order of its batch needs,
        so its saving is the sum over those stops. This is an estimate, because
        removing several stops at once can save slightly more or less.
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
        """Stores the edges of all tours in flat arrays, so relocate can scan them in one go."""
        self.edge_from = np.concatenate([tour[:-1] for tour in self.tours])
        self.edge_to = np.concatenate([tour[1:] for tour in self.tours])
        self.edge_length = self.D[self.edge_from, self.edge_to]
        # Where each tour's edges start in the flat arrays. Every tour has at
        # least one edge, which np.minimum.reduceat in relocate relies on.
        self.edge_start = np.cumsum([0] + [len(tour) - 1 for tour in self.tours[:-1]])

    def tour_without(self, b: int, order: int) -> np.ndarray:
        """Returns the tour of batch b without the stops that only this order needs."""
        others = [k for k in self.batches[b] if k != order]
        if not others:
            return self.tours[b][[0, -1]]  # the batch becomes empty
        nodes = np.setdiff1d(self.instance.order_nodes[order], batch_nodes(self.instance, others))
        return remove_stops(self.tours[b], nodes)

    def tour_with(self, tour: np.ndarray, order: int) -> np.ndarray:
        """Returns the tour with the order's stops inserted; stops already in it cost nothing."""
        new_stops = np.setdiff1d(self.instance.order_nodes[order], tour)
        return insert_stops(tour, new_stops, self.D)

    # Relocate operator

    def relocate(self, order: int) -> bool:
        """Moves the order to another batch, or exchanges it with an order of a full one.

        The operator works in three steps. First it estimates, all at once, how
        the total walking distance would change for every possible move (to a
        batch with a free bin) and every possible exchange partner (an order of
        another batch). Then it builds the two new tours, but only for the best
        estimate. Finally it applies that change if the exact total walking
        distance really becomes shorter.

        Moves that would exceed the bins or the payload are never evaluated.
        A batch that becomes empty is dropped at the end.

        Args:
            order: Position of the order to move.

        Returns:
            True if the solution was changed, otherwise False.
        """
        instance, D = self.instance, self.D
        config = instance.config
        weights = instance.order_weights
        source = self.batch_of[order]
        source_tour = self.tour_without(source, order)
        saving = self.lengths[source] - tour_length(source_tour, D)

        # The detour of inserting the order's stops into each tour. For every stop,
        # reduceat takes the cheapest edge within each tour, and these minima are
        # summed over the stops.
        nodes = instance.order_nodes[order]
        detours = D[nodes][:, self.edge_from] + D[nodes][:, self.edge_to] - self.edge_length
        insert_order = np.minimum.reduceat(detours, self.edge_start, axis=1).sum(axis=0)

        # The detour of inserting each other order into the source tour, once
        # the order itself has left it
        node_detours = (
            D[:, source_tour[:-1]] + D[:, source_tour[1:]] - D[source_tour[:-1], source_tour[1:]]
        ).min(axis=1)
        insert_into_source = np.bincount(
            self.owner, weights=node_detours[self.all_nodes], minlength=instance.n_orders
        )

        # Plain move: possible into any other batch with a free bin and enough payload
        n_orders = np.array([len(batch) for batch in self.batches])
        can_move = (
            (n_orders > 0)
            & (n_orders < config.cart_bins)
            & (self.loads + weights[order] <= config.cart_max_weight_kg)
        )
        can_move[source] = False
        move_estimate = np.where(can_move, insert_order - saving, np.inf)

        # Exchange: the partner comes from another batch, and both carts must
        # stay within the payload afterwards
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
            return False  # not even the best estimate makes the tours shorter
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
        """Moves the order from source to target (and the partner back) and stores the new tours."""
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

    # 2-opt and the improvement phase

    def improve_random_tour(self) -> bool:
        """Applies 2-opt to a random tour that has changed since its last 2-opt.

        Tours that haven't changed are skipped, since 2-opt would find nothing new.

        Returns:
            True if the tour became shorter, otherwise False.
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
        """Runs the randomized improvement phase, which replaces lines 11-15 of Algorithm 1.

        Args:
            p_relocate: Probability of trying the relocate operator instead of
                2-opt in an iteration.
            max_no_improvement: The phase stops after this many iterations in
                a row without an improvement.
        """
        no_improvement = 0
        while no_improvement < max_no_improvement:
            if self.rng.random() < p_relocate:
                order = int(self.rng.integers(self.instance.n_orders))
                improved = self.relocate(order)
            else:
                improved = self.improve_random_tour()
            no_improvement = 0 if improved else no_improvement + 1
            
        for b in np.flatnonzero(self.changed):
            self.changed[b] = False
            if not self.batches[b]:
                continue  # empty batches are dropped in to_solution anyway
            tour = two_opt(self.tours[b], self.D)
            length = tour_length(tour, self.D)
            if length < self.lengths[b] - EPSILON:
                self.tours[b], self.lengths[b] = tour, length

    def to_solution(self, runtime_s: float) -> Solution:
        """Packs the current batches and tours into a Solution, leaving out empty batches."""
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
    """Solves an instance with the construction phase of Algorithm 1 and the
    randomized improvement phase (relocate operator or 2-opt).

    Args:
        instance: The instance to solve.
        seed: Seed of the random number generator.
        p_relocate: Probability of trying the relocate operator instead of
            2-opt in an iteration.
        max_no_improvement: The search stops after this many iterations in a
            row without an improvement.

    Returns:
        A solution with the batches, their improved tours and the runtime.
    """
    start_time = time.perf_counter()
    search = ExtendedHeuristic(instance, construct_batches(instance), seed)
    search.run(p_relocate, max_no_improvement)
    return search.to_solution(time.perf_counter() - start_time)
