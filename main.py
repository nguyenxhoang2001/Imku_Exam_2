from pathlib import Path
from src.data_loader import load_data

data = load_data(Path("data"))
print(data.config)
print(data.orders.schema)
print(
    data.storage_locations.height,
    data.articles.height,
    data.orders.height,
    data.order_lines.height,
)
print("removed order lines:", data.removed_order_lines.height)
print(data.order_lines.height)
print(data.order_lines.head(3))

print(data.order_lines["weight_kg"].null_count())
print(data.order_lines["line_weight_kg"].sum())
