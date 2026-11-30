from dataclasses import dataclass, fields
import polars as pl
from pathlib import Path
from src.config import WarehouseConfig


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
