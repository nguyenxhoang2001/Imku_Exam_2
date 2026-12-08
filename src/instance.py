"""Instances and the instance generator (Task 3).

An Instance holds everything a solution method needs: the orders with their
lines, weights and pick locations, the cart parameters (config) and the
distances d(n, m) (via the shared WarehouseGraph). The generator does not
know anything about the heuristic.

Generator parameters:
    day        1-based index into the sorted order dates (1 = first day)
    n_orders   the first n orders of the day by order ID (None = all)
    slotting   "chaotic"   = storage locations from articles.csv (status quo)
               "frequency" = frequency-based slotting (see article_locations)
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from src.data_loader import WarehouseConfig, WarehouseData
from src.warehouse_graph import DEPOT, WarehouseGraph, pick_node

SLOTTINGS = ("chaotic", "frequency")


@dataclass
class Instance:
    """One problem instance. Orders are sorted by ID; per-order arrays use
    the same order (order_ids[k] belongs to order_weights[k], ...).

    order_lines       order_id, article_id, quantity, weight_kg [ADDED - Task 5],
                      line_weight_kg, location_id, aisle, position,
                      node (matrix index)
    order_weights     total weight per order in kg
    order_pick_times  sum over the order's lines of (fixed + per-unit time)
    order_nodes       sorted unique matrix indices of the order's pick locations
    """

    name: str
    day: date
    slotting: str
    warehouse: WarehouseGraph
    order_ids: np.ndarray
    order_lines: pl.DataFrame
    order_weights: np.ndarray
    order_pick_times: np.ndarray
    order_nodes: list[np.ndarray] = field(repr=False)

    @property
    def config(self) -> WarehouseConfig:
        return self.warehouse.config

    @property
    def D(self) -> np.ndarray:
        return self.warehouse.D

    @property
    def depot_idx(self) -> int:
        return self.warehouse.index[DEPOT]

    @property
    def n_orders(self) -> int:
        return len(self.order_ids)


class InstanceGenerator:
    """Creates instances from the cleaned data and the warehouse graph."""

    def __init__(self, data: WarehouseData, warehouse: WarehouseGraph):
        self.data = data
        self.warehouse = warehouse
        self.days: list[date] = sorted(data.orders["order_date"].unique().to_list())
        self._locations_cache: dict[str, pl.DataFrame] = {}

    # ------------------------------------------------------------------
    # Storage assignment
    # ------------------------------------------------------------------
    def article_locations(self, slotting: str) -> pl.DataFrame:
        """Return article_id -> location_id for the given slotting strategy.

        frequency: in-stock articles sorted descending by their number of
        order lines over ALL days (ties: ascending article ID) are assigned
        one by one to the storage locations sorted ascending by distance to
        the depot (ties: ascending location ID).
        """
        if slotting not in SLOTTINGS:
            raise ValueError(f"Unknown slotting {slotting!r}, use one of {SLOTTINGS}")
        if slotting in self._locations_cache:
            return self._locations_cache[slotting]

        articles = self.data.articles.select("article_id", "location_id")
        if slotting == "frequency":
            # Number of order lines per article over all five days
            line_counts = self.data.order_lines.group_by("article_id").agg(
                pl.len().alias("n_lines")
            )
            ranked_articles = (
                articles.join(line_counts, on="article_id", how="left")
                .with_columns(pl.col("n_lines").fill_null(0))
                .sort(["n_lines", "article_id"], descending=[True, False])
            )
            # Distance from the depot to each location's pick location
            depot_row = self.warehouse.D[self.warehouse.depot_idx]
            locs = self.data.storage_locations
            dist = [
                depot_row[self.warehouse.index[pick_node(a, p)]]
                for a, p in zip(locs["aisle"], locs["position"])
            ]
            ranked_locations = locs.with_columns(pl.Series("depot_dist", dist)).sort(
                ["depot_dist", "location_id"]
            )
            # i-th article -> i-th location
            n = ranked_articles.height
            articles = pl.DataFrame(
                {
                    "article_id": ranked_articles["article_id"],
                    "location_id": ranked_locations["location_id"].head(n),
                }
            )
        self._locations_cache[slotting] = articles
        return articles

    # ------------------------------------------------------------------
    # Instance creation
    # ------------------------------------------------------------------
    def generate(self, day: int, n_orders: int | None = None, slotting: str = "chaotic") -> Instance:
        """Create the instance for day `day` (1-based), the first `n_orders`
        orders by ID (None = all orders of the day) and the given slotting."""
        order_date = self.days[day - 1]
        orders = self.data.orders.filter(pl.col("order_date") == order_date).sort("order_id")
        if n_orders is not None:
            orders = orders.head(n_orders)
        order_ids = orders["order_id"].to_numpy()

        # Order lines with their storage location and pick location node
        index = self.warehouse.index
        lines = (
            self.data.order_lines.filter(pl.col("order_id").is_in(orders["order_id"].implode()))
            # [REPLACED - Task 5: feasibility check] old line kept as comment:
            # .select("order_id", "article_id", "quantity", "line_weight_kg")
            # [NEW] additionally keep weight_kg (weight per unit), so that the
            # feasibility check can recompute weights as quantity * weight_kg
            # without using the precomputed values of the instance.
            .select("order_id", "article_id", "quantity", "weight_kg", "line_weight_kg")
            # [END REPLACED]
            .join(self.article_locations(slotting), on="article_id", how="left")
            .join(
                self.data.storage_locations.select("location_id", "aisle", "position"),
                on="location_id",
                how="left",
            )
            .sort(["order_id", "article_id"])
        )
        nodes = [index[pick_node(a, p)] for a, p in zip(lines["aisle"], lines["position"])]
        lines = lines.with_columns(pl.Series("node", nodes, dtype=pl.Int64))

        # Per-order aggregates, in the same (ascending ID) order as order_ids
        cfg = self.warehouse.config
        per_order = (
            lines.group_by("order_id", maintain_order=True)
            .agg(
                pl.col("line_weight_kg").sum().alias("weight"),
                (cfg.pick_time_per_line_s + cfg.pick_time_per_unit_s * pl.col("quantity"))
                .sum()
                .alias("pick_time"),
                pl.col("node").unique().sort().alias("nodes"),
            )
            .sort("order_id")
        )
        assert per_order["order_id"].to_list() == order_ids.tolist()

        name = f"day{day}_{slotting}" + ("" if n_orders is None else f"_n{n_orders}")
        return Instance(
            name=name,
            day=order_date,
            slotting=slotting,
            warehouse=self.warehouse,
            order_ids=order_ids,
            order_lines=lines,
            order_weights=per_order["weight"].to_numpy(),
            order_pick_times=per_order["pick_time"].to_numpy().astype(float),
            order_nodes=[np.asarray(n, dtype=np.int64) for n in per_order["nodes"].to_list()],
        )
