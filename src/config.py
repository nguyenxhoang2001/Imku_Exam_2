from dataclasses import dataclass


@dataclass(frozen=True)
class WarehouseConfig:
    num_aisles: int
    positions_per_aisle: int
    levels: int
    position_spacing_m: float
    aisle_spacing_m: float
    cross_aisle_to_position_m: float
    depot_in_front_of_aisle: int
    depot_to_cross_aisle_m: float
    setup_time_per_tour_s: float
    pick_time_per_line_s: float
    pick_time_per_unit_s: float
    cart_bins: int
    cart_max_weight_kg: float
    walking_speed_m_per_s: float
