"""Tests for Algorithm 1 (Task 4) on the hand-checkable Figure 1 warehouse.

Useful hand-computed distances (depot in front of aisle 2):
    depot -> (4,6) 18    depot -> (4,5) 17    depot -> (1,2) 10
    depot -> (1,1)  9    depot -> (3,1)  9    depot -> (2,3)  7
    depot -> (2,1)  5    (4,6) -> (4,5)  1    (4,6) -> (1,1) 21
    (4,6) -> (2,1) 17    (1,1) -> (1,2)  1    (2,1) -> (1,2)  9
"""

import itertools

import numpy as np
import pytest

from src.heuristic import (
    build_batches,
    nearest_neighbor_tour,
    solve_basic,
    tour_length,
    two_opt,
)
from src.warehouse_graph import DEPOT, WarehouseGraph, pick_node
from tests.conftest import make_instance, make_small_config


@pytest.fixture(scope="module")
def warehouse():
    return WarehouseGraph.from_config(make_small_config())


def ids(inst, batches):
    return [[int(inst.order_ids[k]) for k in b] for b in batches]


def idx(warehouse, *aisle_pos):
    return [warehouse.index[pick_node(a, p)] for a, p in aisle_pos]


# ---------------------------------------------------------------------------
# Batch construction
# ---------------------------------------------------------------------------
def test_batches_start_far_and_add_closest_order(warehouse):
    inst = make_instance(
        make_small_config(),
        {
            1: [(4, 6, 1, 1.0)],
            2: [(4, 5, 1, 1.0)],
            3: [(1, 1, 1, 1.0)],
            4: [(1, 2, 1, 1.0)],
            5: [(2, 1, 1, 1.0)],
        },
        warehouse,
    )
    # batch 1: start 1 (18 m), closest is 2 (1 m); batch 2: start 4 (10 m),
    # closest is 3 (1 m); batch 3: the rest
    assert ids(inst, build_batches(inst)) == [[1, 2], [4, 3], [5]]


def test_start_order_tie_goes_to_smallest_id(warehouse):
    inst = make_instance(
        make_small_config(cart_bins=1),
        {7: [(3, 1, 1, 1.0)], 3: [(1, 1, 1, 1.0)]},  # both 9 m from the depot
        warehouse,
    )
    assert ids(inst, build_batches(inst)) == [[3], [7]]


def test_candidate_score_is_the_mean_distance_over_its_pick_locations(warehouse):
    inst = make_instance(
        make_small_config(cart_bins=2),
        {
            1: [(4, 6, 1, 1.0)],
            # mean of (4,5)=1 m and (1,1)=21 m -> 11 m
            2: [(4, 5, 1, 1.0), (1, 1, 1, 1.0)],
            # 17 m: the maximum would prefer this order, the mean does not
            3: [(2, 1, 1, 1.0)],
        },
        warehouse,
    )
    assert ids(inst, build_batches(inst))[0] == [1, 2]


def test_candidate_score_is_not_the_minimum_distance(warehouse):
    inst = make_instance(
        make_small_config(cart_bins=2),
        {
            1: [(4, 6, 1, 1.0)],
            2: [(4, 5, 1, 1.0), (1, 1, 1, 1.0)],  # min 1 m, mean 11 m
            3: [(4, 2, 1, 1.0)],  # 4 m
        },
        warehouse,
    )
    assert ids(inst, build_batches(inst))[0] == [1, 3]


def test_candidate_score_tie_goes_to_smallest_id(warehouse):
    inst = make_instance(
        make_small_config(cart_bins=2),
        {1: [(4, 6, 1, 1.0)], 3: [(4, 5, 1, 1.0)], 2: [(4, 5, 1, 1.0)]},
        warehouse,
    )
    assert ids(inst, build_batches(inst))[0] == [1, 2]


def test_orders_that_exceed_payload_are_skipped(warehouse):
    inst = make_instance(
        make_small_config(cart_bins=3, cart_max_weight_kg=20.0),
        {
            1: [(4, 6, 1, 10.0)],
            2: [(4, 5, 1, 15.0)],  # closest but 10 + 15 > 20
            3: [(1, 1, 1, 5.0)],
            4: [(2, 1, 2, 2.5)],  # weight 5, (2,1) is closer than (1,1)
        },
        warehouse,
    )
    batches = ids(inst, build_batches(inst))
    assert batches[0] == [1, 4, 3]  # 10 + 5 + 5 = 20 <= 20
    assert batches[1] == [2]


def test_batches_cover_every_order_once_and_respect_boxes(warehouse):
    rng = np.random.default_rng(0)
    orders = {
        500000 + k: [(int(rng.integers(1, 5)), int(rng.integers(1, 7)), 1, 1.0)
                     for _ in range(int(rng.integers(1, 4)))]
        for k in range(25)
    }
    inst = make_instance(make_small_config(cart_bins=4), orders, warehouse)
    batches = build_batches(inst)
    flat = sorted(k for b in batches for k in b)
    assert flat == list(range(25))
    assert all(1 <= len(b) <= 4 for b in batches)


# ---------------------------------------------------------------------------
# Nearest neighbour
# ---------------------------------------------------------------------------
def test_nearest_neighbor_tour_with_aisle_position_tie_break(warehouse):
    D, depot = warehouse.D, warehouse.depot_idx
    nodes = np.array(sorted(idx(warehouse, (3, 1), (1, 1), (2, 3))))
    # depot -> (2,3) 7; then (1,1) and (3,1) both 10 m -> aisle 1 first
    tour = nearest_neighbor_tour(D, depot, nodes)
    assert tour.tolist() == [depot, *idx(warehouse, (2, 3), (1, 1), (3, 1)), depot]
    assert tour_length(D, tour) == pytest.approx(7 + 10 + 12 + 9)


def test_nearest_neighbor_tour_of_empty_batch_is_depot_only(warehouse):
    tour = nearest_neighbor_tour(warehouse.D, warehouse.depot_idx, np.array([], dtype=int))
    assert tour.tolist() == [warehouse.depot_idx, warehouse.depot_idx]


# ---------------------------------------------------------------------------
# 2-opt
# ---------------------------------------------------------------------------
def test_two_opt_applies_best_move_with_smallest_i_on_ties(warehouse):
    D, depot = warehouse.D, warehouse.depot_idx
    a, b, c = idx(warehouse, (1, 1), (3, 1), (1, 2))
    tour = np.array([depot, a, b, c, depot])  # length 9 + 12 + 13 + 10 = 44
    # Delta(1,2) = Delta(2,3) = -12 -> (1,2) wins -> [depot, b, a, c, depot]
    improved = two_opt(D, tour)
    assert improved.tolist() == [depot, b, a, c, depot]
    assert tour_length(D, improved) == pytest.approx(32)


def test_two_opt_result_has_no_improving_move(warehouse):
    D, depot = warehouse.D, warehouse.depot_idx
    rng = np.random.default_rng(1)
    picks = rng.choice(24, size=10, replace=False)
    tour = two_opt(D, np.array([depot, *picks, depot]))
    k = len(tour) - 2
    for i, j in itertools.combinations(range(1, k + 1), 2):
        new = np.concatenate([tour[:i], tour[i:j + 1][::-1], tour[j + 1:]])
        assert tour_length(D, new) >= tour_length(D, tour) - 1e-9


# ---------------------------------------------------------------------------
# Whole heuristic
# ---------------------------------------------------------------------------
def test_solve_basic_returns_solution_with_ids_and_node_labels(warehouse):
    inst = make_instance(
        make_small_config(),
        {1: [(4, 6, 1, 1.0), (4, 6, 1, 1.0)], 2: [(4, 5, 1, 1.0)], 3: [(1, 1, 1, 1.0)]},
        warehouse,
    )
    sol = solve_basic(inst)
    assert sol.batches == [[1, 2], [3]]
    # shared pick location (4,6) is visited once
    assert sol.tours[0] == [DEPOT, pick_node(4, 5), pick_node(4, 6), DEPOT] or sol.tours[0] == [
        DEPOT, pick_node(4, 6), pick_node(4, 5), DEPOT
    ]
    assert sol.tours[1] == [DEPOT, pick_node(1, 1), DEPOT]
    assert sol.heuristic == "basic"
    assert len(sol.initial_tours) == 2
