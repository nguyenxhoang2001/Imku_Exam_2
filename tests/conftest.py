"""Shared test fixtures: a tiny warehouse that can be checked by hand.

The small warehouse has the dimensions of Figure 1 in the exam:
4 aisles, 6 positions, 1 m between positions, 4 m between aisles,
2 m from a cross aisle to the first/last position, depot 3 m in front
of aisle 2.
"""

import polars as pl
import pytest

from src.data_loader import WarehouseConfig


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


def make_data(config, articles, orders, order_lines):
    """Small WarehouseData from plain row lists (no cleaning needed)."""
    from src.data_loader import WarehouseData, add_line_weights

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


def make_instance(config, orders: dict, warehouse=None):
    """Instance from {order_id: [(aisle, position, quantity, unit_weight), ...]}.

    Every line gets its own article, stored on the left shelf at the given
    aisle/position (levels 1-3, then the right shelf).
    """
    from datetime import date

    from src.instance import InstanceGenerator
    from src.warehouse_graph import WarehouseGraph

    per_aisle = 2 * config.positions_per_aisle * config.levels
    used = {}
    articles, order_rows, lines = [], [], []
    article_id = 10001
    for order_id, order_lines in orders.items():
        order_rows.append((order_id, date(2026, 12, 7)))
        for aisle, position, quantity, weight in order_lines:
            slot = used.get((aisle, position), 0)
            used[(aisle, position)] = slot + 1
            side_offset = 0 if slot < config.levels else config.positions_per_aisle * config.levels
            location_id = (
                (aisle - 1) * per_aisle + side_offset + (position - 1) * config.levels
                + slot % config.levels + 1
            )
            articles.append((article_id, "x", weight, location_id))
            lines.append((order_id, article_id, quantity))
            article_id += 1
    data = make_data(config, articles, order_rows, lines)
    if warehouse is None:
        warehouse = WarehouseGraph.from_config(config)
    else:
        # reuse the (same-layout) graph and matrix, but with this test's cart
        import dataclasses

        warehouse = dataclasses.replace(warehouse, config=config)
    return InstanceGenerator(data, warehouse).generate(day=1)
