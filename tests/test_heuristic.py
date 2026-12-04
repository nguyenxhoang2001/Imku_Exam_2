"""Tests for the picking heuristic of Algorithm 1 (Task 4).

All expected results are computed by hand for the Figure 1 warehouse
(see conftest.make_small_config): 2 bins and 20 kg per cart, depot 3 m in
front of aisle 2. Distances used below:
    depot -> (1, 1): 9    depot -> (1, 2): 10   depot -> (2, 5): 9
    depot -> (3, 1): 9    depot -> (3, 2): 10   depot -> (4, 5): 17
    depot -> (4, 6): 18   (2, 5) -> (3, 1): 12  (2, 5) -> (4, 6): 13
    (3, 1) -> (4, 6): 13  (1, 2) -> (3, 2): 14
"""

import numpy as np
import pytest

from src.heuristic import (
    batch_nodes,
    best_two_opt_move,
    construct_batches,
    nearest_neighbor_tour,
    picking_heuristic,
    two_opt,
)
from src.instance import Instance
from tests.conftest import make_instance, to_tour
from src.solution import tour_length

# Example used for batching and nearest neighbour (positions 0-4)
EXAMPLE_ORDERS = [
    ([(1, 2)], 5.0),  # 0: farthest location 10 m
    ([(4, 6)], 8.0),  # 1: farthest location 18 m
    ([(2, 3), (2, 5)], 15.0),  # 2: farthest location 9 m
    ([(4, 5)], 4.0),  # 3: farthest location 17 m
    ([(1, 1), (3, 2)], 6.0),  # 4: farthest location 10 m
]


@pytest.fixture
def example(warehouse) -> Instance:
    return make_instance(warehouse, EXAMPLE_ORDERS)


# Batch construction
def test_construct_batches_example(example):
    # Batch 1: start 1 (18 m); 2 does not fit (8 + 15 > 20 kg); 3 is 1 m away.
    # Batch 2: start 0 (tie with 4 at 10 m -> smaller ID); then 4 (7.5 m)
    #          is closer than 2 (12 m).
    # Batch 3: only 2 is left.
    batches = construct_batches(example)
    assert [batch.tolist() for batch in batches] == [[1, 3], [0, 4], [2]]


def test_construct_batches_respects_cart_limits(warehouse, small_config):
    rng = np.random.default_rng(0)
    orders = [
        ([(int(rng.integers(1, 5)), int(rng.integers(1, 7)))], float(rng.integers(1, 15)))
        for _ in range(30)
    ]
    instance = make_instance(warehouse, orders)
    batches = construct_batches(instance)

    # every order exactly once
    assert sorted(np.concatenate(batches).tolist()) == list(range(30))
    for batch in batches:
        assert len(batch) <= small_config.cart_bins
        assert instance.order_weights[batch].sum() <= small_config.cart_max_weight_kg


# Tour construction 

def test_nearest_neighbor_tours_example(example, warehouse):
    expected = {
        (1, 3): ([(4, 5), (4, 6)], 36.0),  # 17 + 1 + 18
        (0, 4): ([(1, 1), (1, 2), (3, 2)], 34.0),  # 9 + 1 + 14 + 10
        (2,): ([(2, 3), (2, 5)], 18.0),  # 7 + 2 + 9
    }
    for batch in construct_batches(example):
        stops, length = expected[tuple(batch.tolist())]
        tour = nearest_neighbor_tour(batch_nodes(example, batch), warehouse.D, warehouse.depot_idx)
        assert tour.tolist() == to_tour(warehouse, stops).tolist()
        assert tour_length(tour, warehouse.D) == pytest.approx(length)


def test_nearest_neighbor_tie_and_shared_location(warehouse):
    # (1, 2) and (3, 2) are both 10 m from the depot -> aisle 1 comes first.
    # (1, 2) belongs to both orders but is visited only once.
    instance = make_instance(warehouse, [([(3, 2), (1, 2)], 1.0), ([(1, 2)], 1.0)])
    nodes = batch_nodes(instance, np.array([0, 1]))
    tour = nearest_neighbor_tour(nodes, warehouse.D, warehouse.depot_idx)
    assert tour.tolist() == to_tour(warehouse, [(1, 2), (3, 2)]).tolist()


# Tour improvement 

def test_best_two_opt_move_example(warehouse):
    # delta(1, 2) = 0, delta(1, 3) = 0, delta(2, 3) = 13 + 9 - 12 - 18 = -8
    tour = to_tour(warehouse, [(2, 5), (3, 1), (4, 6)])
    assert best_two_opt_move(tour, warehouse.D) == (2, 3, -8.0)


def test_two_opt_example(warehouse):
    initial = to_tour(warehouse, [(2, 5), (3, 1), (4, 6)])  # 52 m
    improved = two_opt(initial, warehouse.D)
    assert improved.tolist() == to_tour(warehouse, [(2, 5), (4, 6), (3, 1)]).tolist()
    assert tour_length(improved, warehouse.D) == pytest.approx(44.0)
    # the nearest-neighbour tour itself is not changed
    assert initial.tolist() == to_tour(warehouse, [(2, 5), (3, 1), (4, 6)]).tolist()


@pytest.mark.parametrize("stops", [[], [(3, 4)]])
def test_two_opt_without_possible_move(warehouse, stops):
    tour = to_tour(warehouse, stops)
    assert best_two_opt_move(tour, warehouse.D)[2] == 0.0
    assert two_opt(tour, warehouse.D).tolist() == tour.tolist()


# Whole heuristic


def test_picking_heuristic_example(example, warehouse):
    solution = picking_heuristic(example)
    assert [batch.tolist() for batch in solution.batches] == [[1, 3], [0, 4], [2]]
    for batch, tour in zip(solution.batches, solution.tours):
        nodes = batch_nodes(example, batch)
        initial = nearest_neighbor_tour(nodes, warehouse.D, warehouse.depot_idx)
        # starts and ends at the depot, visits exactly N_b, never longer than NN
        assert tour[0] == tour[-1] == warehouse.depot_idx
        assert sorted(tour[1:-1].tolist()) == nodes.tolist()
        assert tour_length(tour, warehouse.D) <= tour_length(initial, warehouse.D)


def test_picking_heuristic_on_generated_instance(generator, warehouse):
    # Day 1 of the conftest data: 500001 at (1, 1), 7 kg; 500002 at (1, 2), 6 kg;
    # 500003 at (1, 1), 2 kg. Start: 500002 (10 m from the depot). 500001 and
    # 500003 are both 1 m away -> smaller ID 500001. 500003 is left alone.
    instance = generator.generate(day=1)
    solution = picking_heuristic(instance)
    assert [instance.order_ids[batch].tolist() for batch in solution.batches] == [
        [500002, 500001],
        [500003],
    ]
    assert solution.tours[0].tolist() == to_tour(warehouse, [(1, 1), (1, 2)]).tolist()
    assert solution.tour_lengths() == pytest.approx([20.0, 18.0])