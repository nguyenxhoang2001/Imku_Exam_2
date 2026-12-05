"""Entry point: run with `uv run main.py`.

All settings live in the constants below; no command line arguments needed.
Every combination of DAYS and SLOTTINGS is solved with every heuristic in
HEURISTICS. All results are written to OUTPUT_DIR.
"""

from pathlib import Path

import polars as pl

from src.data_loader import load_data, save_cleaning_report
from src.extended_heuristic import extended_picking_heuristic
from src.heuristic import picking_heuristic
from src.instance import Instance, InstanceGenerator
from src.solution import Solution
from src.warehouse_graph import WarehouseGraph

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")

# Instances
DAYS = [1, 2, 3, 4, 5]  # 1 = first day in orders.csv
SLOTTINGS = ["chaotic", "frequency"]  # "chaotic" = status quo, "frequency" = access frequency
N_ORDERS = None  # first n orders of each day by order ID, None = all orders

# Heuristics: "basic" (Task 4) and/or "extended" (Task 7)
HEURISTICS = ["basic", "extended"]

# Extended heuristic (Task 7)
SEED = 42  # seed of the random number generator
P_RELOCATE = 0.5  # probability of the relocate operator instead of 2-opt per iteration
MAX_NO_IMPROVEMENT = 1000  # stop after this many iterations in a row without improvement


def solve(instance: Instance, heuristic: str) -> Solution:
    """Solve the instance with the heuristic named in HEURISTICS."""
    if heuristic == "basic":
        return picking_heuristic(instance)
    if heuristic == "extended":
        return extended_picking_heuristic(instance, SEED, P_RELOCATE, MAX_NO_IMPROVEMENT)
    raise ValueError(f"Unknown heuristic {heuristic!r}, use 'basic' or 'extended'")


def main() -> None:
    data = load_data(DATA_DIR)
    save_cleaning_report(data, OUTPUT_DIR / "cleaning")

    # The warehouse graph is the same for all instances -> built once
    warehouse = WarehouseGraph.from_config(data.config)
    generator = InstanceGenerator(data, warehouse)

    solutions = []
    for slotting in SLOTTINGS:
        for day in DAYS:
            instance = generator.generate(day, N_ORDERS, slotting)
            for heuristic in HEURISTICS:
                solution = solve(instance, heuristic)
                solutions.append(solution)
                print(
                    f"{instance.name:<16} {heuristic:<8} {solution.n_batches:>4} tours "
                    f"{solution.total_distance():>9.0f} m {solution.runtime_s:>6.2f} s"
                )

    # One row per tour (what the pickers walk) and one row per solution
    results_dir = OUTPUT_DIR / "solutions"
    results_dir.mkdir(parents=True, exist_ok=True)
    pl.concat([solution.to_dataframe() for solution in solutions]).write_csv(
        results_dir / "tours.csv"
    )
    pl.DataFrame([solution.summary() for solution in solutions]).write_csv(
        results_dir / "summary.csv"
    )


if __name__ == "__main__":
    main()