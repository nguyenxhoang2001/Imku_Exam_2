from dataclasses import dataclass, fields
import polars as pl
from pathlib import Path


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


@dataclass
class WarehouseData:
    config: WarehouseConfig
    storage_locations: pl.DataFrame
    articles: pl.DataFrame
    orders: pl.DataFrame
    order_lines: pl.DataFrame
    removed_orders: pl.DataFrame
    removed_order_lines: pl.DataFrame


def load_config(path: Path) -> WarehouseConfig:
    df = pl.read_csv(path)
    raw = dict(zip(df["parameter"], df["value"]))
    params = {f.name: f.type(raw[f.name]) for f in fields(WarehouseConfig)}
    return WarehouseConfig(**params)


def remove_out_of_stock(articles, orders, order_lines):
    """Remove order lines of out-of-stock articles and orders that become empty.

    An article is out of stock if it has no storage location (location_id is null).
    An order is only removed if ALL its lines were removed; an order that loses
    some lines but keeps at least one stays (with fewer lines).

    Returns:
        in_stock:       articles that have a storage location
        kept_orders:    orders with at least one remaining line
        kept_lines:     order lines whose article is in stock
        removed_orders: orders that became empty (saved to output later)
        removed_lines:  order lines of out-of-stock articles (saved to output later)

    Pattern used in every step:
        mask = pl.col(...).is_in(list)   -> True/False per row
        df.filter(mask)                  -> rows where True  (kept)
        df.filter(~mask)                 -> rows where False (~ means NOT)
    """
    # Step 1: split articles by whether they have a storage location
    has_location = pl.col("location_id").is_not_null()
    in_stock = articles.filter(has_location)
    out_of_stock = articles.filter(~has_location)  # ~ is NOT logical operator

    # Step 2: split order lines by whether their article is out of stock.
    # implode() packs the column into one list, which is what is_in() expects.
    oos_ids = out_of_stock["article_id"].implode()
    is_oos_line = pl.col("article_id").is_in(oos_ids)  # columm for polar's .filter
    removed_lines = order_lines.filter(is_oos_line)
    kept_lines = order_lines.filter(~is_oos_line)

    # Step 3: an order stays if its ID still appears in at least one kept line.
    # Example: kept_lines order_ids [1, 1, 3, 3, 3] -> orders 1 and 3 stay;
    #          order 2 does not appear, so it has no line left -> removed.
    # Duplicates (order 1 twice) don't matter: is_in() only asks "is it there?".
    kept_ids = kept_lines["order_id"].implode()
    has_kept_line = pl.col("order_id").is_in(kept_ids)
    kept_orders = orders.filter(has_kept_line)
    removed_orders = orders.filter(~has_kept_line)

    return in_stock, kept_orders, kept_lines, removed_orders, removed_lines


def add_line_weights(order_lines: pl.DataFrame, articles: pl.DataFrame) -> pl.DataFrame:
    id_weight = articles.select("article_id", "weight_kg")
    new_order_lines = order_lines.join(id_weight, on="article_id", how="left")
    new_order_lines = new_order_lines.with_columns(
        (pl.col("quantity") * pl.col("weight_kg")).alias("line_weight_kg")
    )

    return new_order_lines


def load_data(data_dir: Path) -> WarehouseData:
    """RAW DATA"""
    config = load_config(data_dir / "warehouse_config.csv")
    storage_locations = pl.read_csv(data_dir / "storage_locations.csv")
    articles = pl.read_csv(data_dir / "articles.csv")
    orders = pl.read_csv(data_dir / "orders.csv", try_parse_dates=True)
    order_lines = pl.read_csv(data_dir / "order_lines.csv")

    """CLEANING UP"""
    articles, orders, order_lines, removed_orders, removed_lines = remove_out_of_stock(
        articles, orders, order_lines
    )

    order_lines = add_line_weights(order_lines, articles)

    return WarehouseData(
        config=config,
        storage_locations=storage_locations,
        articles=articles,
        orders=orders,
        order_lines=order_lines,
        removed_orders=removed_orders,
        removed_order_lines=removed_lines,
    )
