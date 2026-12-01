"""Tests for the feasibility check and the independent recomputation (Task 5)."""

import copy

import pytest

from src.heuristic import solve_basic
from src.solution import check_solution
from src.warehouse_graph import DEPOT, pick_node
from tests.conftest import make_instance, make_small_config


@pytest.fixture
def solution():
    # bins = 2, payload = 20 kg
    inst = make_instance(
        make_small_config(),
        {
            1: [(4, 6, 1, 1.0)],
            2: [(4, 5, 2, 1.0)],
            3: [(1, 1, 1, 1.0)],
        },
    )
    return solve_basic(inst)


def broken(solution, **changes):
    sol = copy.copy(solution)
    sol.batches = copy.deepcopy(solution.batches)
    sol.tours = copy.deepcopy(solution.tours)
    for key, value in changes.items():
        setattr(sol, key, value)
    return sol


def test_valid_solution_is_feasible(solution):
    report = check_solution(solution)
    assert report.feasible, report.violations
    assert report.violations == []
    assert "feasible" in str(report).lower()


def test_distance_and_duration_are_recomputed_from_the_graph(solution):
    report = check_solution(solution)
    tours = report.tours.sort("batch")
    # batch 0: depot -> (4,5) -> (4,6) -> depot = 17 + 1 + 18 = 36 m
    # duration = 120 setup + 36 / 0.8 walk + (15 + 3*1) + (15 + 3*2) pick = 204 s
    assert tours["distance_m"].to_list() == pytest.approx([36.0, 18.0])
    assert tours["duration_s"].to_list() == pytest.approx([204.0, 120 + 22.5 + 18])
    assert report.total_distance == pytest.approx(54.0)


def test_missing_order_is_reported(solution):
    report = check_solution(broken(solution, batches=[[1, 2], []], tours=solution.tours))
    assert not report.feasible
    assert any("3" in v and "not assigned" in v for v in report.violations)
    assert any("empty" in v for v in report.violations)


def test_duplicate_and_unknown_orders_are_reported(solution):
    report = check_solution(broken(solution, batches=[[1, 2], [3, 1, 999]]))
    text = " ".join(report.violations)
    assert "more than once" in text and "unknown" in text


def test_too_many_orders_per_batch_is_reported(solution):
    report = check_solution(
        broken(solution, batches=[[1, 2, 3]],
               tours=[[DEPOT, pick_node(4, 5), pick_node(4, 6), pick_node(1, 1), DEPOT]])
    )
    assert any("boxes" in v for v in report.violations)


def test_overweight_batch_is_reported(solution):
    sol = broken(solution)
    sol.instance = copy.copy(solution.instance)
    sol.instance.warehouse = copy.copy(solution.instance.warehouse)
    from dataclasses import replace

    sol.instance.warehouse.config = replace(solution.instance.config, cart_max_weight_kg=2.5)
    report = check_solution(sol)
    assert any("payload" in v for v in report.violations)


def test_tour_must_start_and_end_at_depot(solution):
    sol = broken(solution)
    sol.tours[1] = [pick_node(1, 1), DEPOT]
    report = check_solution(sol)
    assert any("start" in v for v in report.violations)


def test_missing_and_duplicate_stops_are_reported(solution):
    sol = broken(solution)
    sol.tours[0] = [DEPOT, pick_node(4, 5), pick_node(4, 5), DEPOT]  # (4,6) missing
    text = " ".join(check_solution(sol).violations)
    assert "misses pick location" in text and "more than once" in text


def test_unnecessary_and_invalid_stops_are_reported(solution):
    sol = broken(solution)
    sol.tours[1] = [DEPOT, pick_node(1, 1), pick_node(3, 3), ("pick", 99, 1), DEPOT]
    text = " ".join(check_solution(sol).violations)
    assert "not needed" in text and "not a node" in text


def test_number_of_tours_must_match_batches(solution):
    report = check_solution(broken(solution, tours=solution.tours[:1]))
    assert any("tours" in v for v in report.violations)


def test_solution_export_lists_orders_and_stop_sequence(solution):
    df = solution.to_frame()
    assert df.columns == ["batch", "n_orders", "order_ids", "n_stops", "stops"]
    row = df.row(1, named=True)
    assert row["order_ids"] == "3"
    assert row["stops"] == "depot > (1,1) > depot"
