"""Problem instances and the instance generator (Task 3).

An Instance holds everything a solution method needs: the orders with their
lines, weights and pick locations, the cart parameters, and the distances
d(n, m) through the shared WarehouseGraph. The generator knows nothing about
the heuristics, so any solution method can use its instances.

The generator takes three parameters:
    day       which day to use, counted from 1 in date order
    n_orders  only the first n orders of that day by order ID (None for all)
    slotting  "chaotic" keeps the storage locations from articles.csv (the
              status quo); "frequency" reassigns them by access frequency
              (see article_locations)
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl

from src.data_loader import WarehouseConfig, WarehouseData
from src.warehouse_graph import WarehouseGraph, pick_node

VALID_SLOTTINGS = ("chaotic", "frequency")


@dataclass
class Instance:
    """One problem instance: the orders of one day under one slotting.

    The orders are sorted by ID, and all per-order arrays follow that same
    order. The order at position k has the ID order_ids[k], the weight
    order_weights[k], and so on.

    Attributes:
        name: Short name used in outputs, e.g. "day1_chaotic".
        day: Date of the orders.
        slotting: "chaotic" or "frequency".
        warehouse: The shared warehouse graph with its distance matrix.
        order_ids: Order IDs in ascending order.
        order_lines: One row per order line, with order_id, article_id,
            quantity, weight_kg, line_weight_kg, location_id, aisle,
            position and node (the matrix index of its pick location).
        order_weights: Total weight of each order in kg.
        order_pick_times: Picking time of each order in seconds, summed over
            all its lines (fixed time per line plus time per unit).
        order_nodes: For each order, the matrix indices of its pick
            locations, each listed once and sorted.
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
        """Warehouse and cart parameters."""
        return self.warehouse.config

    @property
    def D(self) -> np.ndarray:
        """Distance matrix of the warehouse."""
        return self.warehouse.D

    @property
    def depot_idx(self) -> int:
        """Matrix index of the depot."""
        return self.warehouse.depot_idx

    @property
    def n_orders(self) -> int:
        """Number of orders in the instance."""
        return len(self.order_ids)


class InstanceGenerator:
    """Creates instances from the cleaned data and the warehouse graph."""

    def __init__(self, data: WarehouseData, warehouse: WarehouseGraph):
        self.data = data
        self.warehouse = warehouse
        self.days: list[date] = sorted(data.orders["order_date"].unique().to_list())
        self._locations_cache: dict[str, pl.DataFrame] = {}

    def article_locations(self, slotting: str) -> pl.DataFrame:
        """Works out which storage location each article uses under a slotting.

        With "chaotic" the locations from articles.csv are kept. With
        "frequency" the in-stock articles are ranked by how many order lines
        they have over all five days, most first, with ties going to the
        smaller article ID. The storage locations are ranked by their distance
        to the depot, nearest first, with ties going to the smaller location
        ID. The first article then gets the first location, the second article
        the second, and so on. The result is cached for each slotting.

        Args:
            slotting: "chaotic" or "frequency".

        Returns:
            A DataFrame with the columns article_id and location_id.
        """
        if slotting not in VALID_SLOTTINGS:
            raise ValueError(f"Unknown slotting {slotting!r}, use one of {VALID_SLOTTINGS}")
        if slotting in self._locations_cache:
            return self._locations_cache[slotting]

        articles = self.data.articles.select("article_id", "location_id")
        if slotting == "frequency":
            # Count the order lines of each article over all five days
            line_counts = self.data.order_lines.group_by("article_id").agg(
                pl.len().alias("n_lines")
            )
            ranked_articles = (
                articles.join(line_counts, on="article_id", how="left")
                .with_columns(pl.col("n_lines").fill_null(0))
                .sort(["n_lines", "article_id"], descending=[True, False])
            )
            # Each storage location is as far from the depot as its pick location
            depot_row = self.warehouse.D[self.warehouse.depot_idx]
            locs = self.data.storage_locations
            dist = [
                depot_row[self.warehouse.index[pick_node(a, p)]]
                for a, p in zip(locs["aisle"], locs["position"])
            ]
            ranked_locations = locs.with_columns(pl.Series("depot_dist", dist)).sort(
                ["depot_dist", "location_id"]
            )
            # The i-th article in the ranking gets the i-th location
            n = ranked_articles.height
            articles = pl.DataFrame(
                {
                    "article_id": ranked_articles["article_id"],
                    "location_id": ranked_locations["location_id"].head(n),
                }
            )
        self._locations_cache[slotting] = articles
        return articles

    def generate(self, day: int, n_orders: int | None = None, slotting: str = "chaotic") -> Instance:
        """Creates the instance for one day, order count and slotting.

        Args:
            day: Which day to use, counted from 1 in date order.
            n_orders: Use only the first n orders of the day by order ID;
                None uses all of them.
            slotting: "chaotic" or "frequency".

        Returns:
            The new instance.
        """
        if not 1 <= day <= len(self.days):
            raise ValueError(f"Unknown day {day!r}, use a day from 1 to {len(self.days)}")
        if n_orders is not None and n_orders < 1:
            raise ValueError(
                f"n_orders must be at least 1 or None (all orders), got {n_orders!r}"
            )
        order_date = self.days[day - 1]
        orders = self.data.orders.filter(pl.col("order_date") == order_date).sort("order_id")
        if n_orders is not None:
            orders = orders.head(n_orders)
        order_ids = orders["order_id"].to_numpy()

        # Look up the storage location of every order line and the matrix
        # index of its pick location
        index = self.warehouse.index
        lines = (
            self.data.order_lines.filter(pl.col("order_id").is_in(orders["order_id"].implode()))
            # weight_kg (per unit) is kept so that the feasibility check can
            # recompute weights as quantity * weight_kg on its own
            .select("order_id", "article_id", "quantity", "weight_kg", "line_weight_kg")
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

        # Sum up weight and picking time per order, and collect its pick
        # locations, keeping the same ascending ID order as order_ids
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
