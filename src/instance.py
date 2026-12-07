"""Instances and the instance generator (Task 3).

An Instance is one concrete problem (e.g. "all orders of day 2 with
frequency slotting") and holds everything a solution method needs: the orders
with their weights, pick times and pick locations, the cart parameters
(config) and the distances d(n, m) (via the shared WarehouseGraph).

The InstanceGenerator is the factory: it is built once from the cleaned data
and the warehouse graph and creates one Instance per call of generate(). For
every order line it follows the chain

    article -> storage location -> (aisle, position) -> pick node -> matrix index

and then condenses the lines to one weight, pick time and node array per
order. The generator knows nothing about the heuristic, and the heuristic
knows nothing about articles, locations or slotting.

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
    """One problem instance.

    Orders are sorted by ID and all per-order arrays are aligned: position k
    always means the same order (order_ids[k], order_weights[k],
    order_nodes[k], ...). The heuristic therefore identifies an order by k
    and a batch by an array of k's.

    order_lines       order_id, article_id, quantity, line_weight_kg,
                      location_id, aisle, position, node (matrix index)
    order_weights     total weight per order in kg
    order_pick_times  sum over the order's lines of (fixed + per-unit time)
    order_nodes       sorted unique matrix indices of the order's pick locations
                      (a list, because orders have different numbers of stops)
    """

    name: str
    day: date
    slotting: str
    warehouse: WarehouseGraph
    order_ids: np.ndarray
    order_lines: pl.DataFrame
    order_weights: np.ndarray
    order_pick_times: np.ndarray
    order_nodes: list[np.ndarray] = field(repr=False)  # too long for print()

    # Shortcuts, so the heuristic can write instance.D instead of
    # instance.warehouse.D. Nothing is copied: all instances share one D.
    @property
    def config(self) -> WarehouseConfig:
        return self.warehouse.config

    @property
    def D(self) -> np.ndarray:
        return self.warehouse.D

    @property
    def depot_idx(self) -> int:
        return self.warehouse.depot_idx

    @property
    def n_orders(self) -> int:
        return len(self.order_ids)


class InstanceGenerator:
    """Creates instances from the cleaned data and the warehouse graph."""

    def __init__(self, data: WarehouseData, warehouse: WarehouseGraph):
        self.data = data
        self.warehouse = warehouse
        # All order dates in ascending order; generate(day=1) uses self.days[0]
        self.days: list[date] = sorted(data.orders["order_date"].unique().to_list())
        # slotting -> article_locations() result, computed only once per slotting
        self._locations_cache: dict[str, pl.DataFrame] = {}

    # ------------------------------------------------------------------
    # Storage assignment
    # ------------------------------------------------------------------
    def article_locations(self, slotting: str) -> pl.DataFrame:
        """Return article_id -> location_id for the given slotting strategy.

        chaotic:   the locations from articles.csv (status quo).
        frequency: the most often ordered articles get the locations closest
        to the depot. Two ranked lists are matched position by position:
            articles  sorted descending by number of order lines over ALL
                      days (ties: ascending article ID)
            locations sorted ascending by distance to the depot
                      (ties: ascending location ID)
        The result uses all days, so it is the same for every day and is
        cached.
        """
        if slotting not in SLOTTINGS:
            raise ValueError(f"Unknown slotting {slotting!r}, use one of {SLOTTINGS}")
        if slotting in self._locations_cache:
            return self._locations_cache[slotting]

        articles = self.data.articles.select("article_id", "location_id")
        if slotting == "frequency":
            # 1. Rank the articles: number of order lines per article over all
            #    five days. The left join keeps articles that were never ordered
            #    (n_lines = null), fill_null(0) turns them into 0 lines.
            line_counts = self.data.order_lines.group_by("article_id").agg(
                pl.len().alias("n_lines")
            )
            ranked_articles = (
                articles.join(line_counts, on="article_id", how="left")
                .with_columns(pl.col("n_lines").fill_null(0))
                .sort(["n_lines", "article_id"], descending=[True, False])
            )
            # 2. Rank the locations by walking distance from the depot, read
            #    from the depot row of D. Only aisle and position matter (side
            #    and level are not in the graph), so the 6 locations of one
            #    pick node share the same distance.
            depot_row = self.warehouse.D[self.warehouse.depot_idx]
            locs = self.data.storage_locations
            dist = [
                depot_row[self.warehouse.index[pick_node(a, p)]]
                for a, p in zip(locs["aisle"], locs["position"])
            ]  # same row order as locs, so it can be attached as a column
            ranked_locations = locs.with_columns(pl.Series("depot_dist", dist)).sort(
                ["depot_dist", "location_id"]
            )
            # 3. i-th article -> i-th location. There are more locations than
            #    articles, so only the n closest ones are used.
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
    def generate(
        self, day: int, n_orders: int | None = None, slotting: str = "chaotic"
    ) -> Instance:
        """Create the instance for day `day` (1-based), the first `n_orders`
        orders by ID (None = all orders of the day) and the given slotting."""
        order_date = self.days[day - 1]
        orders = self.data.orders.filter(pl.col("order_date") == order_date).sort(
            "order_id"
        )
        if n_orders is not None:
            orders = orders.head(n_orders)
        order_ids = orders["order_id"].to_numpy()  # defines position k of each order

        # Order lines of these orders: article -> location_id (depends on the
        # slotting, the only step where the two scenarios differ) -> aisle,
        # position -> matrix index of the pick node
        index = self.warehouse.index
        lines = (
            self.data.order_lines.filter(
                pl.col("order_id").is_in(orders["order_id"].implode())
            )
            .select("order_id", "article_id", "quantity", "line_weight_kg")
            .join(self.article_locations(slotting), on="article_id", how="left")
            .join(
                self.data.storage_locations.select("location_id", "aisle", "position"),
                on="location_id",
                how="left",
            )
            .sort(["order_id", "article_id"])
        )
        nodes = [
            index[pick_node(a, p)] for a, p in zip(lines["aisle"], lines["position"])
        ]
        lines = lines.with_columns(pl.Series("node", nodes, dtype=pl.Int64))

        # One row per order, in the same (ascending ID) order as order_ids:
        #   weight     sum of the line weights
        #   pick_time  fixed time per line + time per unit, summed over the lines
        #   nodes      distinct pick nodes (two lines can share one node)
        # group_by alone does not keep the order, hence maintain_order + sort.
        cfg = self.warehouse.config
        per_order = (
            lines.group_by("order_id", maintain_order=True)
            .agg(
                pl.col("line_weight_kg").sum().alias("weight"),
                (
                    cfg.pick_time_per_line_s
                    + cfg.pick_time_per_unit_s * pl.col("quantity")
                )
                .sum()
                .alias("pick_time"),
                pl.col("node").unique().sort().alias("nodes"),
            )
            .sort("order_id")
        )
        # Safety check: the per-order arrays must be aligned with order_ids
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
            order_nodes=[
                np.asarray(n, dtype=np.int64) for n in per_order["nodes"].to_list()
            ],
        )
