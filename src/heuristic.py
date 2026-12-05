"""Picking heuristic of Algorithm 1 (Task 4).

Orders are referred to by their position k in the instance
(instance.order_ids[k] is the order ID), pick locations by their index in
the distance matrix D.
"""
import time

import numpy as np

from src.instance import Instance
from src.solution import Solution

# Tolerance for "delta < 0", so that rounding noise is not seen as an improvement
EPSILON = 1e-9

def construct_batches(instance: Instance) -> list[np.ndarray]:
    """Group all orders of the instance into batches (Algorithm 1, lines 1-8).

    Args:
        instance: the instance whose orders are batched

    Returns:
        list of batches, each an array of order positions in the order in
        which they were added
    """
    D = instance.D
    weights = instance.order_weights
    max_orders = instance.config.cart_bins
    max_weight = instance.config.cart_max_weight_kg

    # Computed once: all pick locations as one flat array and the order each
    # entry belongs to. This turns the score of all orders into one bincount.
    n_nodes = np.array([len(nodes) for nodes in instance.order_nodes])
    owner = np.repeat(np.arange(instance.n_orders), n_nodes)
    all_nodes = np.concatenate(instance.order_nodes)
    # distance from the depot to the farthest pick location of each order
    depot_dist = D[instance.depot_idx]
    farthest = np.array([depot_dist[nodes].max() for nodes in instance.order_nodes])

    unassigned = np.ones(instance.n_orders, dtype=bool)
    batches = []
    while unassigned.any():
        # Start order: farthest pick location (argmax -> smallest ID on ties)
        start = int(np.where(unassigned, farthest, -np.inf).argmax())
        batch = [start]
        unassigned[start] = False
        load = weights[start]
        # distance from every node to the nearest pick location of the batch
        dist_to_batch = D[:, instance.order_nodes[start]].min(axis=1)

        while len(batch) < max_orders:
            fits = unassigned & (load + weights <= max_weight)
            if not fits.any():
                break
            # mean distance of each order's pick locations to the batch
            sums = np.bincount(owner, weights=dist_to_batch[all_nodes])
            score = sums / n_nodes
            best = int(np.where(fits, score, np.inf).argmin())  # smallest ID on ties
            batch.append(best)
            unassigned[best] = False
            load += weights[best]
            new_dist = D[:, instance.order_nodes[best]].min(axis=1)
            dist_to_batch = np.minimum(dist_to_batch, new_dist)
        batches.append(np.array(batch))
    return batches


def batch_nodes(instance: Instance, batch: np.ndarray | list[int]) -> np.ndarray:
    """Return the pick locations N_b of all orders in the batch.

    Each location appears only once, even if several orders share it, and
    the locations are sorted by matrix index, i.e. by aisle and position.

    Args:
        instance: the instance the batch belongs to
        batch: order positions of the batch

    Returns:
        sorted unique matrix indices of the batch's pick locations
    """
    return np.unique(np.concatenate([instance.order_nodes[k] for k in batch]))


def nearest_neighbor_tour(nodes: np.ndarray, D: np.ndarray, depot: int) -> np.ndarray:
    """Build a tour over the given pick locations with nearest neighbour
    (Algorithm 1, line 10).

    Starting at the depot, the closest unvisited location is visited next.
    nodes must be sorted by aisle and position (see batch_nodes), so that
    argmin picks the location that comes first on ties.

    Args:
        nodes: pick locations to visit (matrix indices)
        D: distance matrix
        depot: matrix index of the depot

    Returns:
        tour [depot, t_1, ..., t_k, depot] as matrix indices
    """
    tour = [depot]
    unvisited = np.ones(len(nodes), dtype=bool)
    current = depot
    while unvisited.any():
        dist = np.where(unvisited, D[current, nodes], np.inf)
        nearest = int(dist.argmin())
        unvisited[nearest] = False
        current = int(nodes[nearest])
        tour.append(current)
    tour.append(depot)
    return np.array(tour)


def construct_tours(
    instance: Instance, batches: list[np.ndarray] | list[list[int]]
) -> list[np.ndarray]:
    """Build a nearest-neighbour tour for every batch (Algorithm 1, lines 9-10).

    Args:
        instance: the instance the batches belong to
        batches: order positions per batch

    Returns:
        one tour [depot, t_1, ..., t_k, depot] per batch
    """
    return [
        nearest_neighbor_tour(batch_nodes(instance, batch), instance.D, instance.depot_idx)
        for batch in batches
    ]

def best_two_opt_move(tour: np.ndarray, D: np.ndarray) -> tuple[int, int, float]:
    """Find the 2-opt move with the smallest length change delta(i, j).

    Reversing t_i, ..., t_j only changes the two transitions at the ends of
    the segment, so for all pairs 1 <= i < j <= k at once:
        delta(i, j) = d(t_i-1, t_j) + d(t_i, t_j+1) - d(t_i-1, t_i) - d(t_j, t_j+1)

    Args:
        tour: tour [depot, t_1, ..., t_k, depot] as matrix indices
        D: distance matrix

    Returns:
        (i, j, delta) of the best move; on ties the smallest i, then the
        smallest j. delta = 0.0 if the tour has fewer than two stops.
    """
    k = len(tour) - 2
    if k < 2:
        return 0, 0, 0.0
    before = tour[:-2]  # t_i-1 for i = 1, ..., k
    stops = tour[1:-1]  # t_i
    after = tour[2:]  # t_j+1 for j = 1, ..., k
    # row = i, column = j
    delta = (
        D[before[:, None], stops[None, :]]
        + D[stops[:, None], after[None, :]]
        - D[before, stops][:, None]
        - D[stops, after][None, :]
    )
    # only pairs with i < j (upper triangle without diagonal) are valid moves
    delta[np.tril_indices(k)] = np.inf
    # argmin searches row by row: smallest i first, then smallest j
    row, col = np.unravel_index(delta.argmin(), delta.shape)
    return int(row) + 1, int(col) + 1, float(delta[row, col])


def two_opt(tour: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Improve a tour with 2-opt (Algorithm 1, lines 12-15).

    In every iteration the move with the largest shortening is applied,
    until no move shortens the tour any more.

    Args:
        tour: tour [depot, t_1, ..., t_k, depot] as matrix indices
        D: distance matrix

    Returns:
        the improved tour (the input tour is not changed)
    """
    tour = tour.copy()
    i, j, delta = best_two_opt_move(tour, D)
    while delta < -EPSILON:
        tour[i : j + 1] = tour[i : j + 1][::-1]  # reverse t_i, ..., t_j
        i, j, delta = best_two_opt_move(tour, D)
    return tour


def picking_heuristic(instance: Instance) -> Solution:
    """Solve an instance with Algorithm 1: batching, nearest neighbour, 2-opt.

    Args:
        instance: the instance to solve

    Returns:
        the solution with the batches and their improved tours
    """
    start_time = time.perf_counter()
    batches = construct_batches(instance)
    tours = [two_opt(tour, instance.D) for tour in construct_tours(instance, batches)]
    runtime = time.perf_counter() - start_time
    return Solution(instance, batches, tours, heuristic="basic", runtime_s=runtime)