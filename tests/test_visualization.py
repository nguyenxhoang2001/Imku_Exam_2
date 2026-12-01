"""Tests for the route plots (Task 5). Plots are checked for the walked path
and for being written to disk; the look is checked by eye."""

import matplotlib

matplotlib.use("Agg")

import pytest

from src.heuristic import solve_basic
from src.visualization import (
    expand_path,
    plot_slotting_comparison,
    plot_solution_tours,
    plot_two_opt_comparison,
)
from src.warehouse_graph import DEPOT, WarehouseGraph, pick_node
from tests.conftest import make_instance, make_small_config


@pytest.fixture(scope="module")
def solution():
    inst = make_instance(
        make_small_config(cart_bins=2),
        {k: [(1 + k % 4, 1 + k % 6, 1, 1.0), (1 + (k * 3) % 4, 1 + (k * 5) % 6, 1, 1.0)]
         for k in range(1, 9)},
    )
    return solve_basic(inst)


def test_expand_path_follows_the_aisles(small_config):
    wh = WarehouseGraph.from_config(small_config)
    path = expand_path(wh.graph, [DEPOT, pick_node(1, 1), DEPOT])
    assert path == [
        DEPOT, ("front", 2), ("front", 1), pick_node(1, 1),
        ("front", 1), ("front", 2), DEPOT,
    ]


def test_two_opt_plot_is_written(solution, tmp_path):
    out = plot_two_opt_comparison(solution, 0, tmp_path / "two_opt.png")
    assert out.exists() and out.stat().st_size > 0


def test_solution_tours_plot_is_written(solution, tmp_path):
    out = plot_solution_tours(solution, tmp_path / "tours.png")
    assert out.exists()


def test_large_solutions_are_not_plotted(solution, tmp_path):
    with pytest.raises(ValueError):
        plot_solution_tours(solution, tmp_path / "x.png", max_tours=2)


def test_slotting_comparison_plot_is_written(solution, tmp_path):
    out = plot_slotting_comparison(solution, solution, tmp_path / "cmp.png")
    assert out.exists()


def test_most_improved_batch_is_the_tour_with_largest_two_opt_gain(solution):
    from src.visualization import most_improved_batch, tour_distance

    wh = solution.instance.warehouse
    gains = [tour_distance(wh, a) - tour_distance(wh, b)
             for a, b in zip(solution.initial_tours, solution.tours)]
    assert gains[most_improved_batch(solution)] == max(gains)
