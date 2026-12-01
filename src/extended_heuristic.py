"""Extended heuristic (Task 7).

Weakness of Algorithm 1: an order, once assigned to a batch, never moves.

Relocate operator
    Take one order out of its batch and put it into another batch.
    - only feasible targets: free box and payload not exceeded
    - source tour: stops that no other order of the batch needs are removed
      (the remaining stops keep their sequence); an empty batch disappears
    - target tour: the order's new stops are added by cheapest insertion
    - the target with the largest saving is chosen (ties: smallest batch index)

Improvement phase (replaces the 2-opt-only phase of Algorithm 1)
    Start: batches from Algorithm 1 + nearest-neighbour tours.
    Each iteration draws a random number:
        with probability p_relocate -> relocate a randomly chosen order
        otherwise                   -> 2-opt (full descent) on a random tour
    Acceptance: only improving moves are applied (a relocation with
    saving <= 0 is rejected; 2-opt never makes a tour longer).
    Termination: `max_no_improvement` consecutive iterations without
    improvement, or `max_iterations` in total.
    Finally 2-opt is applied once to every tour, so every returned tour is
    2-opt optimal like in Algorithm 1.

All randomness comes from one np.random.default_rng(seed).
"""

import time
from dataclasses import dataclass

import numpy as np

from src.heuristic import EPS, build_batches, construct_tours, first_min, tour_length, two_opt
from src.instance import Instance
from src.solution import Solution


def cheapest_insertion(D: np.ndarray, tour: np.ndarray, node: int) -> np.ndarray:
    """Insert `node` between the two consecutive tour nodes where it adds the
    least distance (ties: earliest position)."""
    added = D[tour[:-1], node] + D[node, tour[1:]] - D[tour[:-1], tour[1:]]
    pos = first_min(added) + 1
    return np.insert(tour, pos, node)


@dataclass
class BatchState:
    """Mutable working state of the improvement phase.

    batches[b]  order positions (0..n-1) of batch b
    tours[b]    tour of batch b as node indices [depot, ..., depot]
    lengths[b]  length of tours[b]
    loads[b]    total weight of batch b
    batch_of[k] index of the batch that contains order k
    """

    instance: Instance
    batches: list[list[int]]
    tours: list[np.ndarray]
    lengths: list[float]
    loads: list[float]
    batch_of: np.ndarray

    @classmethod
    def from_batches(cls, instance: Instance, batches, tours) -> "BatchState":
        batch_of = np.empty(instance.n_orders, dtype=np.int64)
        for b, batch in enumerate(batches):
            batch_of[batch] = b
        return cls(
            instance=instance,
            batches=[list(b) for b in batches],
            tours=[np.asarray(t, dtype=np.int64) for t in tours],
            lengths=[tour_length(instance.D, t) for t in tours],
            loads=[float(instance.order_weights[b].sum()) for b in batches],
            batch_of=batch_of,
        )

    def total_length(self) -> float:
        return float(sum(self.lengths))

    def needed_nodes(self, orders: list[int]) -> set[int]:
        if not orders:
            return set()
        return set(np.concatenate([self.instance.order_nodes[k] for k in orders]).tolist())


def _tour_without_order(state: BatchState, k: int) -> np.ndarray:
    """Source tour after removing order k (unneeded stops dropped)."""
    b = state.batch_of[k]
    keep = state.needed_nodes([o for o in state.batches[b] if o != k])
    tour = state.tours[b]
    inner = [n for n in tour[1:-1] if n in keep]
    return np.array([tour[0], *inner, tour[-1]], dtype=np.int64)


def _tour_with_order(state: BatchState, b: int, k: int) -> np.ndarray:
    """Target tour b after inserting the missing stops of order k."""
    tour = state.tours[b]
    present = set(tour.tolist())
    for node in state.instance.order_nodes[k]:
        if node not in present:
            tour = cheapest_insertion(state.instance.D, tour, int(node))
            present.add(int(node))
    return tour


def evaluate_relocation(state: BatchState, k: int) -> tuple[int | None, float]:
    """Best feasible target batch for order k and the change of the total
    distance (negative = shorter). (None, 0.0) if no other batch can take k."""
    inst, cfg, D = state.instance, state.instance.config, state.instance.D
    source = state.batch_of[k]
    weight = inst.order_weights[k]

    candidates = [
        b for b in range(len(state.batches))
        if b != source
        and len(state.batches[b]) < cfg.cart_bins
        and state.loads[b] + weight <= cfg.cart_max_weight_kg + EPS
    ]
    if not candidates:
        return None, 0.0

    removal = tour_length(D, _tour_without_order(state, k)) - state.lengths[source]
    insertion = np.array(
        [tour_length(D, _tour_with_order(state, b, k)) - state.lengths[b] for b in candidates]
    )
    best = first_min(insertion)
    return candidates[best], float(removal + insertion[best])


def apply_relocation(state: BatchState, k: int, target: int) -> None:
    """Move order k into batch `target`; a batch that becomes empty is removed."""
    D = state.instance.D
    source = int(state.batch_of[k])
    weight = float(state.instance.order_weights[k])

    new_target = _tour_with_order(state, target, k)
    state.tours[target] = new_target
    state.lengths[target] = tour_length(D, new_target)
    state.batches[target].append(k)
    state.loads[target] += weight

    new_source = _tour_without_order(state, k)
    state.batches[source].remove(k)
    state.loads[source] -= weight
    state.batch_of[k] = target

    if state.batches[source]:
        state.tours[source] = new_source
        state.lengths[source] = tour_length(D, new_source)
    else:
        # drop the empty batch and shift the batch indices behind it
        for lst in (state.batches, state.tours, state.lengths, state.loads):
            del lst[source]
        state.batch_of[state.batch_of > source] -= 1


def improve_two_opt(state: BatchState, b: int) -> float:
    """2-opt descent on tour b; returns the saving (>= 0)."""
    new = two_opt(state.instance.D, state.tours[b])
    new_length = tour_length(state.instance.D, new)
    saving = state.lengths[b] - new_length
    state.tours[b], state.lengths[b] = new, new_length
    return saving


def solve_extended(
    instance: Instance,
    seed: int = 42,
    p_relocate: float = 0.5,
    max_no_improvement: int = 1000,
    max_iterations: int = 50_000,
) -> Solution:
    """Algorithm 1 construction + randomised relocate / 2-opt improvement."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    batches = build_batches(instance)
    state = BatchState.from_batches(instance, batches, construct_tours(instance, batches))

    iterations = no_improvement = 0
    accepted = {"relocate": 0, "two_opt": 0}
    while no_improvement < max_no_improvement and iterations < max_iterations:
        iterations += 1
        saving = 0.0
        if rng.random() < p_relocate:
            k = int(rng.integers(instance.n_orders))
            target, delta = evaluate_relocation(state, k)
            if target is not None and delta < -EPS:  # accept only improvements
                apply_relocation(state, k, target)
                saving = -delta
                accepted["relocate"] += 1
        else:
            b = int(rng.integers(len(state.batches)))
            saving = improve_two_opt(state, b)
            if saving > EPS:
                accepted["two_opt"] += 1
        no_improvement = 0 if saving > EPS else no_improvement + 1

    # final polish: every tour 2-opt optimal
    for b in range(len(state.batches)):
        improve_two_opt(state, b)

    runtime = time.perf_counter() - t0
    return Solution.from_indices(
        instance, state.batches, state.tours, heuristic="extended", runtime_s=runtime,
        info={"iterations": iterations, "accepted": accepted, "seed": seed},
    )
