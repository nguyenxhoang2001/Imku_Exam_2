"""Tests for the instance generator (Task 3)."""

from datetime import date

import numpy as np
import polars as pl
import pytest

from src.data_loader import WarehouseData, add_line_weights
from src.instance import InstanceGenerator
from src.warehouse_graph import WarehouseGraph, pick_node
from tests.conftest import make_storage_locations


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
def generator(small_config):
    data = make_data(small_config, ARTICLES, ORDERS, LINES)
    return InstanceGenerator(data, WarehouseGraph.from_config(small_config))


def test_days_are_sorted_dates(generator):
    assert generator.days == [DAY1, DAY2]


def test_instance_contains_orders_of_the_chosen_day_sorted_by_id(generator):
    inst = generator.generate(day=1)
    assert inst.order_ids.tolist() == [500001, 500002, 500003]


def test_n_orders_takes_the_first_orders_by_id(generator):
    inst = generator.generate(day=1, n_orders=2)
    assert inst.order_ids.tolist() == [500001, 500002]
    assert set(inst.order_lines["order_id"]) == {500001, 500002}


def test_order_weight_is_sum_of_quantity_times_unit_weight(generator):
    inst = generator.generate(day=1)
    # 500001: 2 * 2.0 + 1 * 3.0 = 7.0; 500002: 4 * 1.5; 500003: 1 * 2.0
    np.testing.assert_allclose(inst.order_weights, [7.0, 6.0, 2.0])


def test_order_pick_time_is_charged_per_line(generator):
    inst = generator.generate(day=1)
    # 500001 has two lines at the SAME pick location: (15 + 3*2) + (15 + 3*1)
    np.testing.assert_allclose(inst.order_pick_times, [39.0, 27.0, 18.0])


def test_shared_pick_location_appears_once_per_order(generator):
    inst = generator.generate(day=1)
    wh = inst.warehouse
    assert inst.order_nodes[0].tolist() == [wh.index[pick_node(1, 1)]]
    assert inst.order_nodes[1].tolist() == [wh.index[pick_node(1, 2)]]


def test_chaotic_slotting_uses_locations_from_articles(generator):
    inst = generator.generate(day=2, slotting="chaotic")
    assert sorted(inst.order_lines["location_id"].to_list()) == [1, 2]


def test_frequency_slotting_puts_frequent_articles_next_to_depot(generator):
    # Lines per article over ALL days: A=3, C=2, B=1, D=0.
    # Locations nearest to the depot (in front of aisle 2): aisle 2, position 1,
    # ties by ID -> 37, 38, 39 (L levels 1-3), 55 (R level 1).
    loc = generator.article_locations("frequency")
    got = dict(zip(loc["article_id"], loc["location_id"]))
    assert got == {10001: 37, 10003: 38, 10002: 39, 10004: 55}


def test_frequency_instance_uses_new_pick_locations(generator):
    inst = generator.generate(day=1, slotting="frequency")
    wh = inst.warehouse
    # A and C both moved to aisle 2, position 1 -> one pick location
    assert inst.order_nodes[0].tolist() == [wh.index[pick_node(2, 1)]]


def test_unknown_slotting_raises(generator):
    with pytest.raises(ValueError):
        generator.generate(day=1, slotting="abc")
