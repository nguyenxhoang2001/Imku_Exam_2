"""Tests for the warehouse graph and distance matrix (Task 3).

All expected distances are computed by hand for the Figure 1 warehouse
(see conftest.make_small_config):
    front cross aisle at y = 0, position p at y = 2 + (p - 1),
    back cross aisle at y = 2 + 5 + 2 = 9, depot at y = -3 below aisle 2.
"""

import pytest

from src.warehouse_graph import DEPOT, WarehouseGraph, pick_node


def test_graph_has_depot_pick_and_cross_nodes(warehouse):
    # 4 * 6 pick locations + 4 front + 4 back cross points + depot
    assert warehouse.graph.number_of_nodes() == 33


def test_graph_edges_are_only_walkable_paths(warehouse):
    # per aisle: 5 between positions + 1 to front + 1 to back = 7 -> 28
    # cross aisles: 3 front + 3 back = 6, depot: 1
    assert warehouse.graph.number_of_edges() == 35


def test_node_coordinates_are_stored_as_attribute(warehouse):
    pos = warehouse.graph.nodes
    assert pos[DEPOT]["pos"] == (4.0, -3.0)
    assert pos[pick_node(1, 1)]["pos"] == (0.0, 2.0)
    assert pos[pick_node(4, 6)]["pos"] == (12.0, 7.0)
    assert pos[("front", 3)]["pos"] == (8.0, 0.0)
    assert pos[("back", 3)]["pos"] == (8.0, 9.0)


@pytest.mark.parametrize(
    "a, b, expected",
    [
        (DEPOT, pick_node(2, 1), 5.0),  # straight up aisle 2
        (DEPOT, pick_node(1, 1), 9.0),  # 3 + 4 + 2
        (pick_node(1, 6), pick_node(2, 6), 8.0),  # via back cross aisle
        (pick_node(1, 3), pick_node(2, 3), 12.0),  # via front: 4 + 4 + 4
        (pick_node(2, 2), pick_node(2, 5), 3.0),  # same aisle
        (DEPOT, ("back", 2), 12.0),
    ],
)
def test_shortest_path_distances(warehouse, a, b, expected):
    # Translate the node labels to matrix indices, then read D
    i, j = warehouse.index[a], warehouse.index[b]
    assert warehouse.D[i, j] == pytest.approx(expected)
    assert warehouse.D[j, i] == pytest.approx(expected)  # undirected


def test_pick_nodes_are_indexed_in_aisle_position_order(warehouse):
    # The heuristic's nearest-neighbour tie-break relies on this order.
    picks = [warehouse.index[pick_node(a, p)] for a in range(1, 5) for p in range(1, 7)]
    assert picks == list(range(24))


def test_graph_size_comes_from_config(small_config):
    from tests.conftest import make_small_config

    wh = WarehouseGraph.from_config(make_small_config(num_aisles=20, positions_per_aisle=40,
                                                      depot_in_front_of_aisle=10))
    assert wh.graph.number_of_nodes() == 20 * 40 + 2 * 20 + 1
    assert wh.D.shape == (841, 841)
