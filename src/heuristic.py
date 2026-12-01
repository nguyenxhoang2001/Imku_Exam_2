"""Batching and routing heuristic from Algorithm 1 (Task 4).

Phases:
    1. build_batches          start order = farthest pick location from the
                              depot, then repeatedly add the fitting order
                              with the smallest mean distance to the batch
    2. nearest_neighbor_tour  one tour per batch, starting at the depot
    3. two_opt                best-improvement 2-opt until no move shortens

All functions work on matrix indices (see WarehouseGraph): D[i, j] is the
shortest walking distance. Pick nodes have the smallest indices, sorted by
(aisle, position), so "first index" = "first by aisle and position".

Floating point: distances are sums of config values (e.g. 0.1 m spacing would
not be exact), so "equal" and "< 0" are compared with tolerance EPS.
"""

import time

import numpy as np

from src.instance import Instance
from src.solution import Solution

EPS = 1e-9


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def first_min(values: np.ndarray) -> int:
    """Index of the smallest value; ties (within EPS) -> smallest index."""
    return int(np.flatnonzero(values <= values.min() + EPS)[0])


def first_max(values: np.ndarray) -> int:
    """Index of the largest value; ties (within EPS) -> smallest index."""
    return int(np.flatnonzero(values >= values.max() - EPS)[0])


def tour_length(D: np.ndarray, tour: np.ndarray) -> float:
    """Sum of the distances between consecutive nodes of the tour."""
    tour = np.asarray(tour)
    return float(D[tour[:-1], tour[1:]].sum())


def batch_nodes(instance: Instance, batch: list[int]) -> np.ndarray:
    """N_b: sorted unique pick-location indices of all orders in the batch."""
    return np.unique(np.concatenate([instance.order_nodes[k] for k in batch]))


# ---------------------------------------------------------------------------
# Phase 1: batch construction
# ---------------------------------------------------------------------------
def build_batches(instance: Instance) -> list[list[int]]:
    """Group the orders into batches (lists of order positions 0..n-1).

    Orders are sorted by ID in the instance, so "smallest index" on ties is
    "smallest order ID".

    Vectorisation: the pick locations of all orders are stored in one flat
    array `flat` with start offsets `starts` (order k owns
    flat[starts[k] : starts[k] + counts[k]]). np.add.reduceat then sums any
    per-node value per order in one call.

    dmin[n] = min over m in N_b of d(n, m) is kept up to date while the batch
    grows, so the score of every candidate is mean(dmin[N_o]).
    """
    D, depot = instance.D, instance.depot_idx
    cfg = instance.config
    weights = instance.order_weights
    n = instance.n_orders

    counts = np.array([len(nodes) for nodes in instance.order_nodes])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    flat = np.concatenate(instance.order_nodes)

    # max_{n in N_o} d(depot, n) for every order
    farthest = np.maximum.reduceat(D[depot, flat], starts)

    unassigned = np.ones(n, dtype=bool)
    batches = []
    while unassigned.any():
        # --- start order: farthest pick location from the depot -----------
        start = first_max(np.where(unassigned, farthest, -np.inf))
        batch = [start]
        unassigned[start] = False
        load = weights[start]
        dmin = D[:, instance.order_nodes[start]].min(axis=1)

        # --- add the best fitting order until none fits -------------------
        while len(batch) < cfg.cart_bins:
            fits = unassigned & (load + weights <= cfg.cart_max_weight_kg + EPS)
            if not fits.any():
                break
            scores = np.add.reduceat(dmin[flat], starts) / counts
            best = first_min(np.where(fits, scores, np.inf))
            batch.append(best)
            unassigned[best] = False
            load += weights[best]
            dmin = np.minimum(dmin, D[:, instance.order_nodes[best]].min(axis=1))
        batches.append(batch)
    return batches


# ---------------------------------------------------------------------------
# Phase 2: nearest neighbour
# ---------------------------------------------------------------------------
def nearest_neighbor_tour(D: np.ndarray, depot: int, nodes: np.ndarray) -> np.ndarray:
    """Tour [depot, t1, ..., tk, depot] over the given unique pick nodes.

    `nodes` must be sorted ascending (= by aisle, then position) so that
    first_min picks the right node on ties.
    """
    remaining = np.sort(np.asarray(nodes, dtype=np.int64))
    tour = [depot]
    current = depot
    while remaining.size > 0:
        k = first_min(D[current, remaining])
        current = int(remaining[k])
        tour.append(current)
        remaining = np.delete(remaining, k)
    tour.append(depot)
    return np.array(tour, dtype=np.int64)


# ---------------------------------------------------------------------------
# Phase 3: 2-opt
# ---------------------------------------------------------------------------
def two_opt_deltas(D: np.ndarray, tour: np.ndarray) -> np.ndarray:
    """Matrix delta[i-1, j-1] = Delta(i, j) for all 1 <= i < j <= k.

    Delta(i, j) = d(t[i-1], t[j]) + d(t[i], t[j+1]) - d(t[i-1], t[i]) - d(t[j], t[j+1])
    Entries with i >= j are +inf. Built with broadcasting: rows = i, cols = j.
    """
    k = len(tour) - 2
    prev = tour[0:k]  # t[i-1] for i = 1..k
    cur = tour[1:k + 1]  # t[i]
    nxt = tour[2:k + 2]  # t[i+1]
    old_edge = D[prev, cur]  # d(t[i-1], t[i]) (also d(t[j-1], t[j]) shifted)
    next_edge = D[cur, nxt]  # d(t[j], t[j+1])
    delta = (
        D[prev[:, None], cur[None, :]]  # d(t[i-1], t[j])
        + D[cur[:, None], nxt[None, :]]  # d(t[i], t[j+1])
        - old_edge[:, None]
        - next_edge[None, :]
    )
    delta[np.tril_indices(k)] = np.inf  # keep only i < j
    return delta


def two_opt(D: np.ndarray, tour: np.ndarray) -> np.ndarray:
    """Best-improvement 2-opt: apply the move with the most negative Delta
    (ties: smallest i, then smallest j) until no move shortens the tour."""
    tour = np.array(tour, dtype=np.int64)
    if len(tour) - 2 < 2:
        return tour
    while True:
        delta = two_opt_deltas(D, tour)
        best = delta.min()
        if best >= -EPS:
            return tour
        # row-major first index within tolerance -> smallest i, then j
        flat = int(np.flatnonzero(delta.ravel() <= best + EPS)[0])
        i, j = divmod(flat, delta.shape[1])
        i, j = i + 1, j + 1  # matrix row/col 0 is tour position 1
        tour[i:j + 1] = tour[i:j + 1][::-1]


# ---------------------------------------------------------------------------
# Algorithm 1
# ---------------------------------------------------------------------------
def construct_tours(instance: Instance, batches: list[list[int]]) -> list[np.ndarray]:
    """Nearest-neighbour tour for every batch."""
    return [
        nearest_neighbor_tour(instance.D, instance.depot_idx, batch_nodes(instance, b))
        for b in batches
    ]


def solve_basic(instance: Instance) -> Solution:
    """Algorithm 1: batching -> nearest neighbour -> 2-opt."""
    t0 = time.perf_counter()
    batches = build_batches(instance)
    initial_tours = construct_tours(instance, batches)
    tours = [two_opt(instance.D, t) for t in initial_tours]
    runtime = time.perf_counter() - t0
    return Solution.from_indices(
        instance, batches, tours, heuristic="basic", runtime_s=runtime,
        initial_tours=initial_tours,
    )
