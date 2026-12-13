"""Loads and cleans the warehouse input data (Task 2).

After reading the config and the four CSV tables, the data is cleaned in
three steps. Order lines of out-of-stock articles are dropped, along with any
order that has no lines left. Every remaining line then gets its weight
(quantity times unit weight). Finally, orders that are heavier than a whole
cart can carry are removed, because no tour could ever pick them.
"""

from dataclasses import dataclass, fields
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class WarehouseConfig:
    """Warehouse and cart parameters from warehouse_config.csv.

    The field names match the `parameter` column of the CSV exactly, which is
    what lets load_config build the object with WarehouseConfig(**params).
    Counts and indices are ints; measurements with a unit (_m, _s, _kg) are
    floats. The class is frozen because the config is input data and must not
    change while the program runs.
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
    """The cleaned input data, plus everything that was removed while cleaning.

    Attributes:
        config: Warehouse and cart parameters.
        storage_locations: All storage locations, unchanged from the CSV.
        articles: Only the articles in stock, i.e. those with a storage location.
        orders: Columns order_id and order_date (as pl.Date).
        order_lines: Columns order_id, article_id, quantity, weight_kg
            (per unit) and line_weight_kg (for the whole line).
        removed_orders: Orders that became empty because all their
            articles were out of stock.
        removed_order_lines: Lines of out-of-stock articles.
        overweight_orders: Orders heavier than the cart payload, with
            columns order_id and sum_order_weight_kg.
    """

    config: WarehouseConfig
    storage_locations: pl.DataFrame
    articles: pl.DataFrame
    orders: pl.DataFrame
    order_lines: pl.DataFrame
    removed_orders: pl.DataFrame
    removed_order_lines: pl.DataFrame
    overweight_orders: pl.DataFrame


def load_config(path: Path) -> WarehouseConfig:
    """Reads warehouse_config.csv and turns it into a typed WarehouseConfig."""
    df = pl.read_csv(path)
    raw = dict(zip(df["parameter"], df["value"]))
    # The CSV stores every value the same way, so each one is converted to the
    # type of the WarehouseConfig field with the same name
    params = {f.name: f.type(raw[f.name]) for f in fields(WarehouseConfig)}
    return WarehouseConfig(**params)


def remove_out_of_stock(
    articles: pl.DataFrame, orders: pl.DataFrame, order_lines: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Removes order lines of out-of-stock articles and the orders left empty.

    An article counts as out of stock when it has no storage location
    (location_id is null). An order is removed only if all of its lines were
    removed; an order that still has one line left is kept.

    Every step follows the same Polars pattern: a mask such as
    pl.col(...).is_in(list) is True or False for each row, df.filter(mask)
    keeps the rows where it is True, and df.filter(~mask) keeps the others
    (~ means "not").

    Args:
        articles: All articles, with location_id null when out of stock.
        orders: All orders.
        order_lines: All order lines.

    Returns:
        A tuple of five DataFrames: the in-stock articles, the kept orders,
        the kept order lines, the orders that became empty, and the removed
        order lines.
    """
    # Step 1: split the articles by whether they have a storage location
    has_location = pl.col("location_id").is_not_null()
    in_stock = articles.filter(has_location)
    out_of_stock = articles.filter(~has_location)

    # Step 2: split the order lines by whether their article is out of stock.
    # implode() packs the column into a single list, which is what is_in() expects.
    oos_ids = out_of_stock["article_id"].implode()
    is_oos_line = pl.col("article_id").is_in(oos_ids)
    removed_lines = order_lines.filter(is_oos_line)
    kept_lines = order_lines.filter(~is_oos_line)

    # Step 3: an order stays as long as at least one of its lines was kept
    kept_ids = kept_lines["order_id"].implode()
    has_kept_line = pl.col("order_id").is_in(kept_ids)
    kept_orders = orders.filter(has_kept_line)
    removed_orders = orders.filter(~has_kept_line)

    return in_stock, kept_orders, kept_lines, removed_orders, removed_lines


def add_line_weights(order_lines: pl.DataFrame, articles: pl.DataFrame) -> pl.DataFrame:
    """Adds the unit weight and the line weight to every order line.

    The line weight is quantity times unit weight. As the exam specifies, the
    weight of the box itself is ignored.

    Args:
        order_lines: Order lines with article_id and quantity.
        articles: Articles with their weight_kg per unit.

    Returns:
        The order lines with two extra columns, weight_kg and line_weight_kg.
    """
    # Only the join key and the weight are needed from the articles
    id_weight = articles.select("article_id", "weight_kg")
    # A left join keeps every order line and looks up its article's weight
    new_order_lines = order_lines.join(id_weight, on="article_id", how="left")
    new_order_lines = new_order_lines.with_columns(
        (pl.col("quantity") * pl.col("weight_kg")).alias("line_weight_kg")
    )
    return new_order_lines


def remove_overweight_orders(
    orders: pl.DataFrame, order_lines: pl.DataFrame, max_weight_kg: float
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Removes orders that are heavier than a cart can carry, with their lines.

    Such an order could never be picked, since orders may not be split.

    Args:
        orders: Orders to check.
        order_lines: Their lines, including line_weight_kg.
        max_weight_kg: Maximum payload of one cart.

    Returns:
        A tuple of the orders that fit on a cart, their order lines, and the
        removed orders (order_id and sum_order_weight_kg).
    """
    # Step 1: total weight of every order.
    # group_by("order_id") collects all lines of the same order into one group,
    # and agg(...) reduces each group to a single row. Here that row holds the
    # sum of line_weight_kg, stored in a new column sum_order_weight_kg.
    #
    #   Example:
    #     order_lines                          order_weights
    #     order_id  line_weight_kg             order_id  sum_order_weight_kg
    #     500001    27.40           ──►        500001    29.42  (27.40 + 2.02)
    #     500001     2.02                      500002     1.56
    #     500002     1.56
    weight_sum = pl.col("line_weight_kg").sum().alias("sum_order_weight_kg")
    order_weights = order_lines.group_by("order_id").agg(weight_sum)

    # Step 2: find the orders above the limit (sorted, so the report is easy to read)
    overweight_orders = order_weights.filter(
        pl.col("sum_order_weight_kg") > max_weight_kg
    ).sort("order_id")

    # Step 3: remove them from both the orders and the order lines
    overweight_ids = overweight_orders["order_id"].implode()
    is_overweight = pl.col("order_id").is_in(overweight_ids)
    kept_orders = orders.filter(~is_overweight)
    kept_lines = order_lines.filter(~is_overweight)

    return kept_orders, kept_lines, overweight_orders


def load_data(data_dir: Path) -> WarehouseData:
    """Loads all input files from data_dir and cleans them."""
    # Raw data
    config = load_config(data_dir / "warehouse_config.csv")
    storage_locations = pl.read_csv(data_dir / "storage_locations.csv")
    articles = pl.read_csv(data_dir / "articles.csv")
    orders = pl.read_csv(data_dir / "orders.csv", try_parse_dates=True)
    order_lines = pl.read_csv(data_dir / "order_lines.csv")

    # Cleaning: first out-of-stock lines and the orders they leave empty
    articles, orders, order_lines, removed_orders, removed_lines = remove_out_of_stock(
        articles, orders, order_lines
    )

    order_lines = add_line_weights(order_lines, articles)

    # Then orders that would not fit on any cart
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


def save_cleaning_report(data: WarehouseData, output_dir: Path) -> None:
    """Writes everything removed during cleaning, and the cleaned orders and
    order lines, to CSV files in output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "removed_orders.csv": data.removed_orders,
        "removed_order_lines.csv": data.removed_order_lines,
        "overweight_orders.csv": data.overweight_orders,
        "cleaned_orders.csv": data.orders,
        "cleaned_order_lines.csv": data.order_lines,
    }
    }
    for name, df in files.items():
        df.write_csv(output_dir / name)
