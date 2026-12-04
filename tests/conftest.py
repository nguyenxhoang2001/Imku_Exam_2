"""Shared test fixtures: a tiny warehouse that can be checked by hand.

The small warehouse has the dimensions of Figure 1 in the exam:
4 aisles, 6 positions, 1 m between positions, 4 m between aisles,
2 m from a cross aisle to the first/last position, depot 3 m in front
of aisle 2.
"""

from datetime import date

import numpy as np
import polars as pl
import pytest

from src.data_loader import WarehouseConfig, WarehouseData, add_line_weights
from src.instance import Instance, InstanceGenerator
from src.warehouse_graph import WarehouseGraph, pick_node


def make_small_config(**overrides) -> WarehouseConfig:
    params = dict(
        num_aisles=4,
        positions_per_aisle=6,
        levels=3,
        position_spacing_m=1.0,
        aisle_spacing_m=4.0,
        cross_aisle_to_position_m=2.0,
        depot_in_front_of_aisle=2,
        depot_to_cross_aisle_m=3.0,
        setup_time_per_tour_s=120.0,
        pick_time_per_line_s=15.0,
        pick_time_per_unit_s=3.0,
        cart_bins=2,
        cart_max_weight_kg=20.0,
        walking_speed_m_per_s=0.8,
    )
    params.update(overrides)
    return WarehouseConfig(**params)


@pytest.fixture
def small_config() -> WarehouseConfig:
    return make_small_config()


@pytest.fixture
def warehouse(small_config) -> WarehouseGraph:
    return WarehouseGraph.from_config(small_config)


def make_storage_locations(config: WarehouseConfig) -> pl.DataFrame:
    """All storage locations in the same ID order as storage_locations.csv:
    aisle, then side (L before R), then position, then level."""
    rows = []
    location_id = 1
    for aisle in range(1, config.num_aisles + 1):
        for side in ("L", "R"):
            for position in range(1, config.positions_per_aisle + 1):
                for level in range(1, config.levels + 1):
                    rows.append((location_id, aisle, side, position, level))
                    location_id += 1
    return pl.DataFrame(
        rows, schema=["location_id", "aisle", "side", "position", "level"], orient="row"
    )


# Small data set for the instance generator 


def make_data(config, articles, orders, order_lines) -> WarehouseData:
    """Small WarehouseData from plain row lists (no cleaning needed)."""
    articles = pl.DataFrame(
        articles, schema=["article_id", "description", "weight_kg", "location_id"], orient="row"
    )
    orders = pl.DataFrame(orders, schema=["order_id", "order_date"], orient="row")
    lines = pl.DataFrame(order_lines, schema=["order_id", "article_id", "quantity"], orient="row")
    empty = pl.DataFrame()
    return WarehouseData(
        config=config,
        storage_locations=make_storage_locations(config),
        articles=articles,
        orders=orders,
        order_lines=add_line_weights(lines, articles),
        removed_orders=empty,
        removed_order_lines=empty,
        overweight_orders=empty,
    )


DAY1, DAY2 = date(2026, 12, 7), date(2026, 12, 8)

# Location IDs in the small warehouse (36 per aisle: L pos1..6 x 3 levels, then R):
#   1 = aisle 1, L, pos 1;  4 = aisle 1, L, pos 2;  37 = aisle 2, L, pos 1;
#   109 = aisle 4, L, pos 1
ARTICLES = [
    (10001, "A", 2.0, 1),  # aisle 1, pos 1
    (10002, "B", 1.5, 4),  # aisle 1, pos 2
    (10003, "C", 3.0, 2),  # aisle 1, pos 1 (same pick location as A)
    (10004, "D", 0.5, 109),  # aisle 4, pos 1
]
ORDERS = [(500003, DAY1), (500001, DAY1), (500002, DAY1), (500004, DAY2)]
LINES = [
    (500001, 10001, 2),
    (500001, 10003, 1),
    (500002, 10002, 4),
    (500003, 10001, 1),
    (500004, 10003, 1),
    (500004, 10001, 1),
]


@pytest.fixture
def generator(small_config, warehouse) -> InstanceGenerator:
    data = make_data(small_config, ARTICLES, ORDERS, LINES)
    return InstanceGenerator(data, warehouse)


# Instances and tours given directly by pick locations 


def make_instance(warehouse: WarehouseGraph, orders: list[tuple[list, float]]) -> Instance:
    """Small instance from (pick locations as (aisle, position), weight) per order.

    Only the fields used by the heuristics are filled; order IDs are 1, 2, ...
    """
    order_nodes = [
        np.unique([warehouse.index[pick_node(a, p)] for a, p in locations])
        for locations, _ in orders
    ]
    return Instance(
        name="test",
        day=DAY1,
        slotting="chaotic",
        warehouse=warehouse,
        order_ids=np.arange(1, len(orders) + 1),
        order_lines=pl.DataFrame(),
        order_weights=np.array([weight for _, weight in orders], dtype=float),
        order_pick_times=np.zeros(len(orders)),
        order_nodes=order_nodes,
    )


def to_tour(warehouse: WarehouseGraph, stops: list[tuple[int, int]]) -> np.ndarray:
    """Tour [depot, stops..., depot] as matrix indices."""
    nodes = [warehouse.index[pick_node(a, p)] for a, p in stops]
    return np.array([warehouse.depot_idx, *nodes, warehouse.depot_idx])
