"""Tests for the main pipeline helpers (Task 1)."""

import matplotlib

matplotlib.use("Agg")

import main
from src.instance import InstanceGenerator
from src.warehouse_graph import WarehouseGraph
from tests.conftest import make_data, make_small_config
from tests.test_instance import ARTICLES, LINES, ORDERS


def test_route_plots_are_skipped_instead_of_aborting_the_run(tmp_path, small_config):
    # cart with 1 box -> one tour per order; allow at most 1 tour in a plot
    config = make_small_config(cart_bins=1)
    generator = InstanceGenerator(make_data(config, ARTICLES, ORDERS, LINES),
                                  WarehouseGraph.from_config(config))
    written, skipped = main.make_route_plots(generator, day=1, n_orders=None,
                                             fig_dir=tmp_path, max_tours=1)
    assert skipped  # too many tours -> reported, not raised
    assert all(p.exists() for p in written)
