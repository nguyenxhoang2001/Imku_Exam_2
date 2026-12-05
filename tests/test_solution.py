"""Tests for the Solution class (Task 5).

Uses day 1 of the conftest data (cart: 2 bins, 20 kg, 0.8 m/s, 120 s setup):
    batch 0 = [500002, 500001], tour depot -> (1, 1) -> (1, 2) -> depot = 20 m,
              pick time 27 + 39 = 66 s
    batch 1 = [500003], tour depot -> (1, 1) -> depot = 18 m, pick time 18 s
"""

import numpy as np
import pytest

from src.solution import Solution
from tests.conftest import to_tour


@pytest.fixture
def solution(generator, warehouse) -> Solution:
    instance = generator.generate(day=1)
    batches = [np.array([1, 0]), np.array([2])]
    tours = [to_tour(warehouse, [(1, 1), (1, 2)]), to_tour(warehouse, [(1, 1)])]
    return Solution(instance, batches, tours, heuristic="test", runtime_s=0.0)


def test_tour_lengths_and_total_distance(solution):
    assert solution.tour_lengths() == pytest.approx([20.0, 18.0])
    assert solution.total_distance() == pytest.approx(38.0)


def test_tour_durations_include_setup_walking_and_picking(solution):
    # 120 + 20 / 0.8 + 66 = 211;  120 + 18 / 0.8 + 18 = 160.5
    assert solution.tour_durations() == pytest.approx([211.0, 160.5])
    assert solution.total_duration() == pytest.approx(371.5)


def test_to_dataframe_has_one_row_per_tour(solution):
    df = solution.to_dataframe()
    assert df.height == solution.n_batches == 2
    assert df["order_ids"].to_list() == ["500002 500001", "500003"]
    assert df["stops"].to_list() == ["1-1 1-2", "1-1"]
    assert df["n_stops"].to_list() == [2, 1]
    assert df["weight_kg"].to_list() == pytest.approx([13.0, 2.0])


def test_summary_of_the_whole_solution(solution):
    summary = solution.summary()
    assert summary["n_orders"] == 3
    assert summary["n_tours"] == 2
    assert summary["distance_m"] == pytest.approx(38.0)
    assert summary["distance_per_order_m"] == pytest.approx(38.0 / 3)
    assert summary["duration_s"] == pytest.approx(371.5)