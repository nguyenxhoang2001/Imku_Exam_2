"""Entry point: run with `uv run main.py`.

All settings live in the constants below; no command line arguments needed.
One run loads the data, solves every configured instance with every
configured heuristic and writes all results to OUTPUT_DIR.
"""

import time
from pathlib import Path

from src.data_loader import load_data, save_cleaning_report
from src.evaluation import (
    RunResult,
    heuristic_comparison,
    plot_distance_and_duration,
    plot_heuristic_comparison,
    plot_tour_length_distribution,
    scenario_overview,
    summary_by_instance,
    tour_records,
)
from src.extended_heuristic import solve_extended
from src.heuristic import solve_basic
from src.instance import InstanceGenerator
from src.solution import GraphDistances, check_solution
from src.visualization import (
    TOUR_COLORS,
    most_improved_batch,
    plot_slotting_comparison,
    plot_solution_tours,
    plot_two_opt_comparison,
)
from src.warehouse_graph import WarehouseGraph

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")

# Instances: every combination of DAYS x SLOTTINGS is solved
DAYS = [1, 2, 3, 4, 5]  # 1 = first order date in orders.csv
N_ORDERS = None  # first n orders of each day by ID; None = all orders
SLOTTINGS = ["chaotic", "frequency"]  # "chaotic" (status quo) | "frequency"

# Heuristics: "basic" (Algorithm 1, Task 4) | "extended" (Task 7)
HEURISTICS = ["basic", "extended"]
SEED = 42  # seed of the random number generator (extended heuristic)
EXTENDED_SETTINGS = {
    "p_relocate": 0.5,  # probability to apply relocate instead of 2-opt
    "max_no_improvement": 1000,  # stop after this many iterations without improvement
    "max_iterations": 50_000,  # hard limit on iterations
}

# Switches
RUN_FEASIBILITY_CHECK = True
RUN_VISUALIZATION = True
RUN_EVALUATION = True

# Small test instance for the route plots (large instances are not plotted)
VIS_DAY = 1
VIS_N_ORDERS = 30


def solve(instance, heuristic: str):
    if heuristic == "basic":
        return solve_basic(instance)
    if heuristic == "extended":
        return solve_extended(instance, seed=SEED, **EXTENDED_SETTINGS)
    raise ValueError(f"Unknown heuristic {heuristic!r}")


def main() -> None:
    t_start = time.perf_counter()

    # --- Task 2: data ------------------------------------------------------
    data = load_data(DATA_DIR)
    save_cleaning_report(data, OUTPUT_DIR / "cleaning")
    print(f"Data: {data.orders.height} orders, {data.order_lines.height} order lines "
          f"({data.removed_orders.height} orders / {data.removed_order_lines.height} lines "
          "removed as out of stock)")

    # --- Task 3: warehouse graph (once) and instance generator ---------------
    warehouse = WarehouseGraph.from_config(data.config)
    generator = InstanceGenerator(data, warehouse)
    distances = GraphDistances(warehouse.graph)  # shared cache for the checks

    # --- Tasks 4, 5, 7: solve and check --------------------------------------
    results: list[RunResult] = []
    for heuristic in HEURISTICS:
        for slotting in SLOTTINGS:
            for day in DAYS:
                instance = generator.generate(day=day, n_orders=N_ORDERS, slotting=slotting)
                solution = solve(instance, heuristic)
                results.append(RunResult(solution, day, slotting, heuristic))
                solution.to_frame().write_csv(
                    _path(OUTPUT_DIR / "solutions" / heuristic / f"{instance.name}.csv")
                )
                line = (f"[{heuristic:8}] {instance.name:16} {instance.n_orders:4} orders, "
                        f"{solution.n_batches:3} tours, {solution.runtime_s:6.2f} s")
                if RUN_FEASIBILITY_CHECK:
                    report = check_solution(solution, distances)
                    line += f" | {report}"
                print(line)

    # --- Task 5 / 6: route plots of a small test instance --------------------
    if RUN_VISUALIZATION:
        fig_dir = OUTPUT_DIR / "figures" / "routes"
        written, skipped = make_route_plots(generator, VIS_DAY, VIS_N_ORDERS, fig_dir)
        print(f"Route plots: {len(written)} written to {fig_dir}")
        for message in skipped:
            print(f"  skipped: {message}")

    # --- Task 6 / 7: tables and figures --------------------------------------
    if RUN_EVALUATION and results:
        table_dir, fig_dir = OUTPUT_DIR / "tables", OUTPUT_DIR / "figures"
        tour_records(results).write_csv(_path(table_dir / "tours.csv"))
        summary_by_instance(results).write_csv(_path(table_dir / "summary_by_instance.csv"))
        overview = scenario_overview(results)
        overview.write_csv(_path(table_dir / "scenario_overview.csv"))
        print(overview.select("heuristic", "slotting", "n_orders", "n_tours", "total_distance_m",
                              "distance_per_order_m", "total_duration_h"))
        for heuristic in HEURISTICS:
            runs = [r for r in results if r.heuristic == heuristic]
            plot_distance_and_duration(runs, fig_dir / f"distance_and_duration_{heuristic}.png")
            plot_tour_length_distribution(runs, fig_dir / f"tour_lengths_{heuristic}.png")
        if {"basic", "extended"} <= set(HEURISTICS):
            cmp = heuristic_comparison(results)
            cmp.write_csv(_path(table_dir / "heuristic_comparison.csv"))
            plot_heuristic_comparison(results, fig_dir / "heuristic_comparison.png")
            print(cmp)
        print(f"Tables written to {table_dir}, figures to {fig_dir}")

    print(f"Done in {time.perf_counter() - t_start:.1f} s")


def make_route_plots(generator, day: int, n_orders: int | None, fig_dir: Path,
                     max_tours: int = len(TOUR_COLORS)) -> tuple[list[Path], list[str]]:
    """Route plots of a small test instance (Task 5 / 6).

    A plot whose solution has more than `max_tours` tours is skipped (and
    reported) instead of stopping the whole run."""
    small = {
        s: solve_basic(generator.generate(day=day, n_orders=n_orders, slotting=s))
        for s in ("chaotic", "frequency")
    }
    status_quo = small["chaotic"]
    plots = [
        lambda: plot_two_opt_comparison(status_quo, most_improved_batch(status_quo),
                                        fig_dir / "tour_before_after_2opt.png"),
        lambda: plot_solution_tours(status_quo, fig_dir / f"tours_{status_quo.instance.name}.png",
                                    max_tours),
        lambda: plot_slotting_comparison(small["chaotic"], small["frequency"],
                                         fig_dir / "tours_chaotic_vs_frequency.png", max_tours),
    ]
    if "extended" in HEURISTICS:
        ext = solve(generator.generate(day=day, n_orders=n_orders), "extended")
        plots.append(lambda: plot_solution_tours(
            ext, fig_dir / f"tours_{ext.instance.name}_extended.png", max_tours))

    written, skipped = [], []
    for plot in plots:
        try:
            written.append(plot())
        except ValueError as error:  # too many tours to draw readably
            skipped.append(str(error))
    return written, skipped


def _path(path: Path) -> Path:
    """Create the parent folder of `path` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    main()
