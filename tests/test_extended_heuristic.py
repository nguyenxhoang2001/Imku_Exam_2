"""Tests for the extended heuristic (Task 7): relocate operator and the
randomised improvement phase. Distances: see test_heuristic.py."""

import numpy as np
import pytest

from src.extended_heuristic import (
    BatchState,
    apply_relocation,
    cheapest_insertion,
    evaluate_relocation,
    solve_extended,
)
from src.heuristic import build_batches, construct_tours, solve_basic, tour_length
from src.solution import check_solution
from src.warehouse_graph import WarehouseGraph, pick_node
from tests.conftest import make_instance, make_small_config


@pytest.fixture(scope="module")
def warehouse():
    return WarehouseGraph.from_config(make_small_config())


def idx(warehouse, *aisle_pos):
    return [warehouse.index[pick_node(a, p)] for a, p in aisle_pos]


def test_cheapest_insertion_inserts_at_the_cheapest_position(warehouse):
    D, depot = warehouse.D, warehouse.depot_idx
    a, b, c = idx(warehouse, (1, 1), (4, 6), (1, 2))
    tour = np.array([depot, a, b, depot])
    new = cheapest_insertion(D, tour, c)
    assert new.tolist() == [depot, a, c, b, depot]


def state_for(warehouse, config, orders, batches):
    inst = make_instance(config, orders, warehouse)
    tours = construct_tours(inst, batches)
    return inst, BatchState.from_batches(inst, batches, tours)


def test_relocation_that_empties_a_batch_removes_its_tour(warehouse):
    inst, state = state_for(
        warehouse, make_small_config(cart_bins=3),
        {1: [(4, 6, 1, 1.0)], 2: [(4, 5, 1, 1.0)], 3: [(1, 1, 1, 1.0)]},
        batches=[[0, 2], [1]],  # 1 and 3 together, 2 alone
    )
    before = state.total_length()
    target, delta = evaluate_relocation(state, 1)  # move order 2 (alone, 34 m tour)
    assert target == 0
    # tour 0 was depot-(1,1)-(4,6)-depot = 9 + 21 + 18 = 48; adding (4,5) costs 0
    # extra (it lies on the way back) and the 34 m tour of batch 1 disappears
    assert delta == pytest.approx(-34.0)
    apply_relocation(state, 1, target)
    assert len(state.batches) == 1
    assert sorted(state.batches[0]) == [0, 1, 2]
    assert state.total_length() == pytest.approx(before + delta)
    assert state.lengths[0] == pytest.approx(tour_length(inst.D, state.tours[0]))


def test_relocation_respects_the_number_of_boxes(warehouse):
    _, state = state_for(
        warehouse, make_small_config(cart_bins=2),
        {1: [(4, 6, 1, 1.0)], 2: [(4, 5, 1, 1.0)], 3: [(1, 1, 1, 1.0)]},
        batches=[[0, 2], [1]],
    )
    assert evaluate_relocation(state, 1) == (None, 0.0)


def test_relocation_respects_the_payload(warehouse):
    _, state = state_for(
        warehouse, make_small_config(cart_bins=3, cart_max_weight_kg=20.0),
        {1: [(4, 6, 1, 10.0)], 2: [(4, 5, 1, 11.0)], 3: [(1, 1, 1, 1.0)]},
        batches=[[0, 2], [1]],
    )
    assert evaluate_relocation(state, 1) == (None, 0.0)


def test_relocation_removes_stops_no_longer_needed(warehouse):
    inst, state = state_for(
        warehouse, make_small_config(cart_bins=3),
        {1: [(4, 6, 1, 1.0)], 2: [(4, 5, 1, 1.0)], 3: [(1, 1, 1, 1.0)], 4: [(1, 2, 1, 1.0)]},
        batches=[[0, 3], [1, 2]],  # (4,6)+(1,2) and (4,5)+(1,1): both cross the warehouse
    )
    target, delta = evaluate_relocation(state, 2)  # order 3 at (1,1) -> batch 0
    assert target == 0 and delta < 0
    apply_relocation(state, 2, target)
    assert state.tours[1].tolist() == [inst.depot_idx, *idx(warehouse, (4, 5)), inst.depot_idx]


def random_instance(warehouse, n=30, seed=0):
    rng = np.random.default_rng(seed)
    orders = {
        500000 + k: [(int(rng.integers(1, 5)), int(rng.integers(1, 7)), 1,
                      float(rng.integers(1, 8))) for _ in range(int(rng.integers(1, 4)))]
        for k in range(n)
    }
    return make_instance(make_small_config(cart_bins=4, cart_max_weight_kg=25.0), orders, warehouse)


def test_extended_solution_is_feasible_and_not_worse_than_construction(warehouse):
    inst = random_instance(warehouse)
    sol = solve_extended(inst, seed=1)
    report = check_solution(sol)
    assert report.feasible, report.violations
    batches = build_batches(inst)
    nn_length = sum(tour_length(inst.D, t) for t in construct_tours(inst, batches))
    assert report.total_distance <= nn_length + 1e-9
    assert sol.heuristic == "extended"
    assert sol.info["iterations"] > 0


def test_extended_is_reproducible_with_the_same_seed(warehouse):
    inst = random_instance(warehouse, seed=3)
    a = solve_extended(inst, seed=7)
    b = solve_extended(inst, seed=7)
    assert a.batches == b.batches and a.tours == b.tours


def test_extended_can_beat_basic_by_relocating(warehouse):
    # Seeded example (not a general guarantee): on this instance with slack in
    # the carts, relocating orders must at least match the basic heuristic.
    inst = random_instance(warehouse, n=40, seed=5)
    basic = check_solution(solve_basic(inst)).total_distance
    extended = check_solution(solve_extended(inst, seed=0)).total_distance
    assert extended <= basic + 1e-9
