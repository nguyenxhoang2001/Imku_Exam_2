"""Loading and cleaning of the warehouse input data (Task 2).

Pipeline (see load_data):
    1. read the config and the four CSV tables
    2. remove order lines of out-of-stock articles and orders that become empty
    3. add the weight of every order line (quantity * unit weight)
    4. remove orders heavier than the cart payload (cannot be picked at all)

Everything removed is kept in WarehouseData so it can be reported and saved
to the output folder (save_cleaning_report).
"""

from dataclasses import dataclass, fields
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class WarehouseConfig:
    """Warehouse and cart parameters from warehouse_config.csv.

    Field names are identical to the `parameter` column of the CSV, so the
    config can be built with WarehouseConfig(**params) (see load_config).
    Counts / indices are int, measurements with a unit (_m, _s, _kg) are float.
    frozen=True: the config is input data and must not change during a run.
    """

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


@dataclass
class WarehouseData:
    """All cleaned input data plus everything that was removed during cleaning.

    articles     only in-stock articles (with a storage location)
    orders       order_id, order_date (pl.Date)
    order_lines  order_id, article_id, quantity, weight_kg, line_weight_kg
    """

    config: WarehouseConfig
    storage_locations: pl.DataFrame
    articles: pl.DataFrame
    orders: pl.DataFrame
    order_lines: pl.DataFrame
    removed_orders: pl.DataFrame  # orders that became empty (out of stock)
    removed_order_lines: pl.DataFrame  # lines of out-of-stock articles
    overweight_orders: pl.DataFrame  # order_id, order_weight_kg (> cart payload)


def load_config(path: Path) -> WarehouseConfig:
    """Read warehouse_config.csv into a typed WarehouseConfig.

    Polars reads the whole `value` column as float (because of 0.8), so each
    value is converted to the type declared in the dataclass (f.type is int
    or float).
    """
    df = pl.read_csv(path)
    raw = dict(zip(df["parameter"], df["value"]))
    params = {f.name: f.type(raw[f.name]) for f in fields(WarehouseConfig)}
    return WarehouseConfig(**params)


def remove_out_of_stock(
    articles: pl.DataFrame, orders: pl.DataFrame, order_lines: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Remove order lines of out-of-stock articles and orders that become empty.

    An article is out of stock if it has no storage location (location_id is null).
    An order is only removed if ALL its lines were removed.

    Returns:
        in_stock:       articles that have a storage location
        kept_orders:    orders with at least one remaining line
        kept_lines:     order lines whose article is in stock
        removed_orders: orders that became empty
        removed_lines:  order lines of out-of-stock articles

    Pattern used in every step:
        mask = pl.col(...).is_in(list)   -> True/False per row
        df.filter(mask)                  -> rows where True  (kept)
        df.filter(~mask)                 -> rows where False (~ means NOT)
    """
    # Step 1: split articles by whether they have a storage location
    has_location = pl.col("location_id").is_not_null()
    in_stock = articles.filter(has_location)
    out_of_stock = articles.filter(~has_location)

    # Step 2: split order lines by whether their article is out of stock.
    # implode() packs the column into one list, which is what is_in() expects.
    oos_ids = out_of_stock["article_id"].implode()
    is_oos_line = pl.col("article_id").is_in(oos_ids)  # True/False per line
    removed_lines = order_lines.filter(is_oos_line)
    kept_lines = order_lines.filter(~is_oos_line)

    # Step 3: an order stays if its ID still appears in at least one kept line.
    kept_ids = kept_lines["order_id"].implode()
    has_kept_line = pl.col("order_id").is_in(kept_ids)
    kept_orders = orders.filter(has_kept_line)
    removed_orders = orders.filter(~has_kept_line)

    return in_stock, kept_orders, kept_lines, removed_orders, removed_lines


def add_line_weights(order_lines: pl.DataFrame, articles: pl.DataFrame) -> pl.DataFrame:
    """Return order_lines with two new columns: weight_kg and line_weight_kg.

    line_weight_kg = quantity * weight_kg; the box weight is
    ignored as stated in the task.
    """
    # Only the join key and the column we want
    id_weight = articles.select("article_id", "weight_kg")
    new_order_lines = order_lines.join(id_weight, on="article_id", how="left")
    new_order_lines = new_order_lines.with_columns(
        (pl.col("quantity") * pl.col("weight_kg")).alias("line_weight_kg")
    )
    return new_order_lines


def remove_overweight_orders(
    orders: pl.DataFrame, order_lines: pl.DataFrame, max_weight_kg: float
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Remove orders that are heavier than the cart payload (and their lines).

    An order cannot be split across carts, so an order heavier than the max
    payload can never be picked -> it is removed and reported.
    Requires the column line_weight_kg (see add_line_weights).

    Returns:
        kept_orders:       orders that fit on a cart
        kept_lines:        order lines of the kept orders
        overweight_orders: order_id + order_weight_kg of the removed orders
    """
    # Step 1: total weight per order (one row per order)
    #
    #   group_by("order_id") -> put all lines of the same order into one group
    #   agg(...)             -> reduce every group to ONE row, using:
    #   weight_sum           -> sum of line_weight_kg within the group,
    #                           stored in a new column named order_weight_kg
    #
    #   Example:
    #     order_lines                          order_weights
    #     order_id  line_weight_kg             order_id  order_weight_kg
    #     500001    27.40           ──►        500001    29.42  (27.40 + 2.02)
    #     500001     2.02                      500002     1.56
    #     500002     1.56
    weight_sum = pl.col("line_weight_kg").sum().alias("sum_order_weight_kg")
    order_weights = order_lines.group_by("order_id").agg(weight_sum)

    # Step 2: orders above the limit (sorted for a report).
    overweight_orders = order_weights.filter(
        pl.col("sum_order_weight_kg") > max_weight_kg
    ).sort("order_id")

    # Step 3: remove them from orders AND order lines (same mask pattern)
    overweight_ids = overweight_orders["order_id"].implode()
    is_overweight = pl.col("order_id").is_in(overweight_ids)
    kept_orders = orders.filter(~is_overweight)
    kept_lines = order_lines.filter(~is_overweight)

    return kept_orders, kept_lines, overweight_orders


def load_data(data_dir: Path) -> WarehouseData:
    """Load all input files from data_dir and clean them (no files are written)."""
    # --- Raw data -----------------------------------------------------------
    config = load_config(data_dir / "warehouse_config.csv")
    storage_locations = pl.read_csv(data_dir / "storage_locations.csv")
    articles = pl.read_csv(data_dir / "articles.csv")
    orders = pl.read_csv(data_dir / "orders.csv", try_parse_dates=True)
    order_lines = pl.read_csv(data_dir / "order_lines.csv")

    # --- Cleaning -----------------------------------------------------------
    # Remove lines of out-of-stock articles and orders left without any line
    articles, orders, order_lines, removed_orders, removed_lines = remove_out_of_stock(
        articles, orders, order_lines
    )

    # Weight per order line
    order_lines = add_line_weights(order_lines, articles)

    # Orders that can never fit on a cart
    orders, order_lines, overweight_orders = remove_overweight_orders(
        orders, order_lines, config.cart_max_weight_kg
    )
    if overweight_orders.height > 0:
        print(
            f"Warning: {overweight_orders.height} orders exceed the cart payload "
            f"of {config.cart_max_weight_kg} kg and were removed."
        )

    return WarehouseData(
        config=config,
        storage_locations=storage_locations,
        articles=articles,
        orders=orders,
        order_lines=order_lines,
        removed_orders=removed_orders,
        removed_order_lines=removed_lines,
        overweight_orders=overweight_orders,
    )


def save_cleaning_report(data: WarehouseData, output_dir: Path) -> list[Path]:
    """Write all removed rows as CSV files to output_dir and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "removed_orders.csv": data.removed_orders,
        "removed_order_lines.csv": data.removed_order_lines,
        "overweight_orders.csv": data.overweight_orders,
    }
    paths = []
    for name, df in files.items():
        path = output_dir / name
        df.write_csv(path)
        paths.append(path)
    return paths
