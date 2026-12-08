"""Entry point: run with `uv run main.py`.

All settings live in the constants below; no command line arguments needed.
Every combination of DAYS and SLOTTINGS is solved with every heuristic in
HEURISTICS. All results are written to OUTPUT_DIR.

[ADDED - Task 1/5/6] The switches RUN_FEASIBILITY_CHECK, RUN_VISUALIZATION
and RUN_EVALUATION turn the feasibility check, the plots and the evaluation
on or off.
"""

from pathlib import Path

# to run main -> "uv add polars" in terminal 
import polars as pl

from src.data_loader import load_data, save_cleaning_report

# [ADDED - Task 6: evaluation] new import
from src.evaluation import evaluate
from src.extended_heuristic import extended_picking_heuristic

# [ADDED - Task 5: feasibility check] new import
from src.feasibility import GraphDistances, check_feasibility
from src.heuristic import picking_heuristic
from src.instance import Instance, InstanceGenerator
from src.solution import Solution
from src.warehouse_graph import WarehouseGraph

# [ADDED - Task 5/6: visualization] new import
from src.visualization import (
    plot_slotting_comparison,
    plot_solution_tours,
    plot_two_opt_comparison,
    select_tour_for_two_opt,
)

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

# [ADDED - Task 1/5/6: switches] ------------------------------------------
RUN_FEASIBILITY_CHECK = True  # Task 5: check every solution, recompute tours with the graph
RUN_VISUALIZATION = True  # Task 5/6: plots of a small test instance
RUN_EVALUATION = True  # Task 6/7: Polars tables and Matplotlib figures

# Small test instance for the plots (large instances are never plotted)
VIS_DAY = 1  # day of the test instance
VIS_N_ORDERS = 30  # first n orders of that day
VIS_HEURISTIC = "basic"  # heuristic used for the plots: "basic" or "extended"
# [END ADDED] -------------------------------------------------------------


def solve(instance: Instance, heuristic: str) -> Solution:
    """Solve the instance with the heuristic named in HEURISTICS."""
    if heuristic == "basic":
        return picking_heuristic(instance)
    if heuristic == "extended":
        return extended_picking_heuristic(instance, SEED, P_RELOCATE, MAX_NO_IMPROVEMENT)
    raise ValueError(f"Unknown heuristic {heuristic!r}, use 'basic' or 'extended'")


# [ADDED - Task 5: feasibility check] ----------------------------------------
def run_feasibility_check(solutions: list[Solution], warehouse: WarehouseGraph) -> None:
    """Check every solution, print the result and save one row per solution."""
    print("\n=== Feasibility check (independent recomputation with the graph) ===")
    distances = GraphDistances(warehouse.graph)  # one cache for all checks
    reports = [check_feasibility(solution, distances) for solution in solutions]
    for report in reports:
        print(report.message())
    n_infeasible = sum(not report.is_feasible for report in reports)
    print(f"{len(reports) - n_infeasible} of {len(reports)} solutions are feasible.")
    check_dir = OUTPUT_DIR / "feasibility"
    check_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([report.summary() for report in reports]).write_csv(
        check_dir / "feasibility_check.csv"
    )
# [END ADDED] -----------------------------------------------------------------


# [ADDED - Task 5/6: visualization] -------------------------------------------
def run_visualization(generator: InstanceGenerator) -> None:
    """Create all plots for the small test instance (VIS_DAY, VIS_N_ORDERS)."""
    plot_dir = OUTPUT_DIR / "plots"
    # Task 5: one tour before and after 2-opt
    instance = generator.generate(VIS_DAY, VIS_N_ORDERS, "chaotic")
    nn_tour, improved_tour = select_tour_for_two_opt(instance)
    plot_two_opt_comparison(
        instance, nn_tour, improved_tour, plot_dir / f"{instance.name}_two_opt.png"
    )
    # Task 5: several tours of the small instance (one plot per slotting)
    # Task 6: status quo vs. frequency-based slotting side by side
    small_solutions = []
    for slotting in ("chaotic", "frequency"):
        small_instance = generator.generate(VIS_DAY, VIS_N_ORDERS, slotting)
        solution = solve(small_instance, VIS_HEURISTIC)
        plot_solution_tours(solution, plot_dir / f"{small_instance.name}_tours.png")
        small_solutions.append(solution)
    plot_slotting_comparison(
        small_solutions,
        plot_dir / f"day{VIS_DAY}_n{VIS_N_ORDERS}_slotting_comparison.png",
    )
    print(f"\nPlots saved to {plot_dir}")
# [END ADDED] -----------------------------------------------------------------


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

    # [ADDED - Task 5/6/7] optional steps, switched on/off at the top ----------
    if RUN_FEASIBILITY_CHECK:
        run_feasibility_check(solutions, warehouse)
    if RUN_VISUALIZATION:
        run_visualization(generator)
    if RUN_EVALUATION:
        evaluate(solutions, OUTPUT_DIR / "evaluation")
    print(f"\nAll results saved to {OUTPUT_DIR.resolve()}")
    # [END ADDED] ---------------------------------------------------------------


if __name__ == "__main__":
    main()
