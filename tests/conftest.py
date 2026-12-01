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
