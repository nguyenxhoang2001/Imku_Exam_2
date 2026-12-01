"""Tests for the evaluation tables and figures (Task 6)."""

import matplotlib

matplotlib.use("Agg")

import polars as pl
import pytest

from src.evaluation import (
    RunResult,
    heuristic_comparison,
    plot_distance_and_duration,
    plot_heuristic_comparison,
    plot_tour_length_distribution,
    scenario_overview,
    summary_by_instance,
    tour_records,
)
from src.heuristic import solve_basic
from src.solution import check_solution
from src.warehouse_graph import WarehouseGraph
from tests.conftest import make_instance, make_small_config


@pytest.fixture(scope="module")
def solution():
    inst = make_instance(
        make_small_config(),  # 2 boxes, 20 kg
        {1: [(4, 6, 1, 4.0)], 2: [(4, 5, 2, 3.0)], 3: [(1, 1, 1, 1.0)]},
    )
    return solve_basic(inst)


def test_solution_tour_table_matches_independent_check(solution):
    own = solution.tour_table().sort("batch")
    checked = check_solution(solution).tours.sort("batch")
    assert own.select(checked.columns).equals(checked)


def results(solution):
    # two fake "days" with the same solution, for two slottings
    return [
        RunResult(solution=solution, day=day, slotting=slotting, heuristic="basic")
        for day in (1, 2) for slotting in ("chaotic", "frequency")
    ]


def test_tour_records_have_one_row_per_tour_and_run(solution):
    tours = tour_records(results(solution))
    assert tours.height == 4 * solution.n_batches
    assert {"slotting", "heuristic", "day", "distance_m", "duration_s", "payload_util"} <= set(
        tours.columns
    )
    # batch 0: orders 1 + 2 = 4 + 6 = 10 kg of 20 kg
    first = tours.filter((pl.col("batch") == 0) & (pl.col("day") == 1)).row(0, named=True)
    assert first["payload_util"] == pytest.approx(0.5)


def test_summary_by_instance_aggregates_per_day(solution):
    summary = summary_by_instance(results(solution))
    row = summary.filter((pl.col("day") == 1) & (pl.col("slotting") == "chaotic")).row(0, named=True)
    # tours: 36 m and 18 m, 3 orders
    assert row["n_orders"] == 3
    assert row["n_tours"] == 2
    assert row["total_distance_m"] == pytest.approx(54.0)
    assert row["distance_per_order_m"] == pytest.approx(18.0)


def test_scenario_overview_sums_over_all_days(solution):
    overview = scenario_overview(results(solution))
    row = overview.filter(pl.col("slotting") == "chaotic").row(0, named=True)
    assert row["n_orders"] == 6
    assert row["total_distance_m"] == pytest.approx(108.0)
    assert row["distance_per_order_m"] == pytest.approx(18.0)


def test_heuristic_comparison_pairs_basic_and_extended(solution):
    runs = [
        RunResult(solution=solution, day=1, slotting="chaotic", heuristic=h) for h in ("basic", "extended")
    ]
    cmp = heuristic_comparison(runs)
    assert cmp.height == 1
    assert cmp["distance_change_pct"][0] == pytest.approx(0.0)


def test_figures_are_written(solution, tmp_path):
    runs = results(solution) + [
        RunResult(solution=solution, day=1, slotting="chaotic", heuristic="extended")
    ]
    for fn in (plot_distance_and_duration, plot_tour_length_distribution):
        assert fn(results(solution), tmp_path / f"{fn.__name__}.png").exists()
    assert plot_heuristic_comparison(runs, tmp_path / "cmp.png").exists()
