"""Tests for the extended heuristic (Task 7).

Figure 1 warehouse from conftest.py: 2 bins and 20 kg per cart. Distances used:
    depot -> (1, 6): 14   depot -> (4, 1): 13   depot -> (2, 5): 9
    depot -> (3, 1): 9    (1, 6) -> (4, 1): 21  (2, 5) -> (3, 1): 12
    (2, 5) -> (4, 6): 13  (3, 1) -> (4, 6): 13  depot -> (4, 6): 18
"""

import numpy as np
import pytest

from src.extended_heuristic import (
    ExtendedHeuristic,
    extended_picking_heuristic,
    insert_stops,
    remove_stops,
)
from src.heuristic import batch_nodes, construct_batches
from src.warehouse_graph import pick_node
from tests.conftest import make_instance, to_tour

# Construction gives [[0, 1], [2]]: order 2 does not fit next to order 0 (25 kg)
SHARED_STOP_ORDERS = [
    ([(1, 6)], 12.0),  # 0: start order (14 m from the depot)
    ([(4, 1)], 4.0),  # 1
    ([(4, 1)], 13.0),  # 2: same pick location as order 1
]


@pytest.fixture
def search(warehouse) -> ExtendedHeuristic:
    instance = make_instance(warehouse, SHARED_STOP_ORDERS)
    return ExtendedHeuristic(instance, construct_batches(instance), seed=0)


def test_remove_stops_keeps_order_of_other_stops(warehouse):
    tour = to_tour(warehouse, [(1, 2), (3, 2), (4, 6)])
    removed = np.array([warehouse.index[pick_node(3, 2)]])
    assert remove_stops(tour, removed).tolist() == to_tour(warehouse, [(1, 2), (4, 6)]).tolist()


def test_insert_stops_uses_cheapest_position(warehouse):
    # Detour of (3, 1): before (2, 5): 9 + 12 - 9 = 12; between (2, 5) and
    # (4, 6): 12 + 13 - 13 = 12; between (4, 6) and the depot: 13 + 9 - 18 = 4
    tour = to_tour(warehouse, [(2, 5), (4, 6)])
    new = np.array([warehouse.index[pick_node(3, 1)]])
    expected = to_tour(warehouse, [(2, 5), (4, 6), (3, 1)])
    assert insert_stops(tour, new, warehouse.D).tolist() == expected.tolist()


def test_start_solution_has_nearest_neighbour_tours(search):
    # [0, 1]: depot -> (4, 1) -> (1, 6) -> depot = 13 + 21 + 14; [2]: 13 + 13
    assert search.batches == [[0, 1], [2]]
    assert search.lengths.tolist() == pytest.approx([48.0, 26.0])


def test_relocate_moves_order_to_shared_stop(search, warehouse):
    # Order 1 joins order 2 at (4, 1): the stop is already in the target tour,
    # so the target tour stays 26 m and the source tour shrinks to 28 m (-20 m).
    assert search.relocate(1)
    assert search.batches == [[0], [2, 1]]
    assert search.batch_of.tolist() == [0, 1, 1]
    assert search.loads.tolist() == pytest.approx([12.0, 17.0])
    assert search.tours[0].tolist() == to_tour(warehouse, [(1, 6)]).tolist()
    assert search.lengths.tolist() == pytest.approx([28.0, 26.0])


def test_relocate_exchanges_with_full_cart(search, warehouse):
    # Batch 0 is full (2 bins). Order 2 goes to batch 0, where (4, 1) is already
    # visited, and order 0 comes back: [1, 2] = 13 + 13 = 26 m, [0] = 14 + 14 = 28 m
    # instead of 48 + 26 m (-20 m). Payload: 4 + 13 = 17 kg and 12 kg.
    assert search.relocate(2)
    assert search.batches == [[1, 2], [0]]
    assert search.batch_of.tolist() == [1, 0, 0]
    assert search.loads.tolist() == pytest.approx([17.0, 12.0])
    assert search.lengths.tolist() == pytest.approx([26.0, 28.0])


def test_relocate_without_improvement_changes_nothing(search):
    # After the exchange no move or exchange shortens the tours any more
    assert search.relocate(2)
    for order in range(3):
        assert not search.relocate(order)
    assert search.batches == [[1, 2], [0]]


def test_relocate_drops_empty_batch(warehouse):
    instance = make_instance(warehouse, [([(4, 1)], 4.0), ([(4, 1)], 4.0)])
    search = ExtendedHeuristic(instance, [np.array([0]), np.array([1])], seed=0)
    assert search.relocate(1)
    solution = search.to_solution(runtime_s=0.0)
    assert [batch.tolist() for batch in solution.batches] == [[0, 1]]
    assert solution.tour_lengths() == pytest.approx([26.0])


def test_extended_heuristic_is_feasible_and_reproducible(warehouse, small_config):
    rng = np.random.default_rng(0)
    orders = [
        ([(int(rng.integers(1, 5)), int(rng.integers(1, 7)))], float(rng.integers(1, 15)))
        for _ in range(30)
    ]
    instance = make_instance(warehouse, orders)
    solution = extended_picking_heuristic(instance, seed=1, p_relocate=0.5, max_no_improvement=200)
    again = extended_picking_heuristic(instance, seed=1, p_relocate=0.5, max_no_improvement=200)

    assert solution.heuristic == "extended"
    assert sorted(np.concatenate(solution.batches).tolist()) == list(range(30))
    for batch, tour in zip(solution.batches, solution.tours):
        assert len(batch) <= small_config.cart_bins
        assert instance.order_weights[batch].sum() <= small_config.cart_max_weight_kg
        assert tour[0] == tour[-1] == warehouse.depot_idx
        assert sorted(tour[1:-1].tolist()) == batch_nodes(instance, batch).tolist()
    # same seed -> same solution
    assert [b.tolist() for b in again.batches] == [b.tolist() for b in solution.batches]
    assert again.total_distance() == solution.total_distance()