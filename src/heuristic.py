"""The picking heuristic of Algorithm 1 (Task 4).

It runs in three phases: orders are grouped into batches, each batch gets a
nearest-neighbour tour, and 2-opt then shortens every tour.

Throughout this module, an order is referred to by its position k in the
instance (its ID is instance.order_ids[k]), and a pick location by its index
in the distance matrix D.
"""

import time

import numpy as np

from src.instance import Instance
from src.solution import Solution

# Tolerance for "delta < 0", so that rounding noise never counts as an improvement
EPSILON = 1e-9


def flatten_order_nodes(instance: Instance) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lays out the pick locations of all orders in one flat array.

    Along with it comes the order each entry belongs to. With these two
    arrays, a value per pick location can be summed per order in a single
    call, np.bincount(owner, weights=...), instead of a loop over all orders.

    Args:
        instance: The instance whose orders are laid out.

    Returns:
        A tuple (n_nodes, owner, all_nodes): the number of pick locations of
        each order, the order position of each entry in all_nodes, and the
        pick locations of all orders one after another.
    """
    n_nodes = np.array([len(nodes) for nodes in instance.order_nodes])
    owner = np.repeat(np.arange(instance.n_orders), n_nodes)
    all_nodes = np.concatenate(instance.order_nodes)
    return n_nodes, owner, all_nodes


def construct_batches(instance: Instance) -> list[np.ndarray]:
    """Groups all orders of the instance into batches (Algorithm 1, lines 1-8).

    Each batch starts with the unassigned order whose farthest pick location
    is farthest from the depot. It is then filled with the order that is
    closest to the batch on average, as long as one still fits on the cart.

    Args:
        instance: The instance whose orders are batched.

    Returns:
        The batches, each an array of order positions in the order in which
        they were added.
    """
    D = instance.D
    weights = instance.order_weights
    max_orders = instance.config.cart_bins
    max_weight = instance.config.cart_max_weight_kg

    # Prepared once, so that scoring all orders later takes a single bincount
    n_nodes, owner, all_nodes = flatten_order_nodes(instance)
    # How far each order's farthest pick location is from the depot
    depot_dist = D[instance.depot_idx]
    farthest = np.array([depot_dist[nodes].max() for nodes in instance.order_nodes])

    unassigned = np.ones(instance.n_orders, dtype=bool)
    batches = []
    while unassigned.any():
        # Start with the order that reaches farthest from the depot. argmax returns
        # the first maximum, so ties go to the smallest order ID.
        start = int(np.where(unassigned, farthest, -np.inf).argmax())
        batch = [start]
        unassigned[start] = False
        load = weights[start]
        # For every node, the distance to the nearest pick location in the batch.
        # Adding an order can only lower these values, so they are updated
        # with np.minimum instead of being recomputed.
        dist_to_batch = D[:, instance.order_nodes[start]].min(axis=1)

        while len(batch) < max_orders:
            fits = unassigned & (load + weights <= max_weight)
            if not fits.any():
                break
            # Score of each order: the mean distance of its pick locations to the batch
            sums = np.bincount(owner, weights=dist_to_batch[all_nodes])
            score = sums / n_nodes
            best = int(np.where(fits, score, np.inf).argmin())  # ties go to the smallest ID
            batch.append(best)
            unassigned[best] = False
            load += weights[best]
            new_dist = D[:, instance.order_nodes[best]].min(axis=1)
            dist_to_batch = np.minimum(dist_to_batch, new_dist)
        batches.append(np.array(batch))
    return batches


def batch_nodes(instance: Instance, batch: np.ndarray | list[int]) -> np.ndarray:
    """Collects the pick locations N_b of all orders in the batch.

    A location shared by several orders appears only once. The locations are
    sorted by matrix index, which is the same as sorting by aisle and position.

    Args:
        instance: The instance the batch belongs to.
        batch: Order positions of the batch.

    Returns:
        The matrix indices of the batch's pick locations, unique and sorted.
    """
    return np.unique(np.concatenate([instance.order_nodes[k] for k in batch]))


def nearest_neighbor_tour(nodes: np.ndarray, D: np.ndarray, depot: int) -> np.ndarray:
    """Builds a tour over the given pick locations with nearest neighbour
    (Algorithm 1, line 10).

    Starting at the depot, the picker always walks to the closest location
    not yet visited. The nodes have to be sorted by aisle and position (as
    batch_nodes returns them), because argmin then picks the location that
    comes first whenever two are equally close.

    Args:
        nodes: Matrix indices of the pick locations to visit.
        D: Distance matrix.
        depot: Matrix index of the depot.

    Returns:
        The tour [depot, t_1, ..., t_k, depot] as matrix indices.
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
    """Builds a nearest-neighbour tour for every batch (Algorithm 1, lines 9-10).

    Args:
        instance: The instance the batches belong to.
        batches: Order positions of each batch.

    Returns:
        One tour [depot, t_1, ..., t_k, depot] per batch.
    """
    return [
        nearest_neighbor_tour(batch_nodes(instance, batch), instance.D, instance.depot_idx)
        for batch in batches
    ]


def best_two_opt_move(tour: np.ndarray, D: np.ndarray) -> tuple[int, int, float]:
    """Finds the 2-opt move that shortens the tour the most.

    Reversing the segment t_i, ..., t_j changes only the two edges at its
    ends, so the change in length can be computed for all pairs
    1 <= i < j <= k at once:
        delta(i, j) = d(t_i-1, t_j) + d(t_i, t_j+1) - d(t_i-1, t_i) - d(t_j, t_j+1)

    Args:
        tour: The tour [depot, t_1, ..., t_k, depot] as matrix indices.
        D: Distance matrix.

    Returns:
        The best move as (i, j, delta). On ties the smallest i wins, then the
        smallest j. A tour with fewer than two stops has no move, and then
        delta is 0.0.
    """
    k = len(tour) - 2
    if k < 2:
        return 0, 0, 0.0
    before = tour[:-2]  # t_i-1 for i = 1, ..., k
    stops = tour[1:-1]  # t_i
    after = tour[2:]  # t_j+1 for j = 1, ..., k
    # Row i, column j holds delta(i, j)
    delta = (
        D[before[:, None], stops[None, :]]
        + D[stops[:, None], after[None, :]]
        - D[before, stops][:, None]
        - D[stops, after][None, :]
    )
    # Only pairs with i < j are real moves, i.e. the upper triangle without the diagonal
    delta[np.tril_indices(k)] = np.inf
    # argmin scans row by row, so on ties the smallest i wins, then the smallest j
    row, col = np.unravel_index(delta.argmin(), delta.shape)
    return int(row) + 1, int(col) + 1, float(delta[row, col])


def two_opt(tour: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Improves a tour with 2-opt (Algorithm 1, lines 12-15).

    Each iteration applies the move that shortens the tour the most, and the
    loop stops once no move makes it shorter.

    Args:
        tour: The tour [depot, t_1, ..., t_k, depot] as matrix indices.
        D: Distance matrix.

    Returns:
        The improved tour. The tour passed in is left unchanged.
    """
    tour = tour.copy()
    i, j, delta = best_two_opt_move(tour, D)
    while delta < -EPSILON:
        tour[i : j + 1] = tour[i : j + 1][::-1]  # reverse the segment t_i, ..., t_j
        i, j, delta = best_two_opt_move(tour, D)
    return tour


def picking_heuristic(instance: Instance) -> Solution:
    """Solves an instance with Algorithm 1: batching, nearest neighbour, then 2-opt.

    Args:
        instance: The instance to solve.

    Returns:
        A solution with the batches, their improved tours and the runtime.
    """
    start_time = time.perf_counter()
    batches = construct_batches(instance)
    tours = [two_opt(tour, instance.D) for tour in construct_tours(instance, batches)]
    runtime = time.perf_counter() - start_time
    return Solution(instance, batches, tours, heuristic="basic", runtime_s=runtime)
