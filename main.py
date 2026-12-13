"""Entry point of the program. Run it with `uv run main.py`.

There are no command line arguments: everything is controlled by the
constants below. Each day in DAYS is solved with each slotting in SLOTTINGS
and each heuristic in HEURISTICS, and all results end up in OUTPUT_DIR.

RUN_FEASIBILITY_CHECK, RUN_VISUALIZATION and RUN_EVALUATION switch the
feasibility check, the plots and the evaluation on or off.
"""

from pathlib import Path

import polars as pl

from src.data_loader import load_data, save_cleaning_report
from src.evaluation import evaluate
from src.extended_heuristic import extended_picking_heuristic
from src.feasibility import GraphDistances, check_feasibility
from src.heuristic import picking_heuristic
from src.instance import Instance, InstanceGenerator
from src.solution import Solution
from src.visualization import (
    MAX_TOURS_TO_PLOT,
    plot_slotting_comparison,
    plot_solution_tours,
    plot_two_opt_comparison,
    select_tour_for_two_opt,
)
from src.warehouse_graph import WarehouseGraph

# Settings
DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")

# Which instances to solve
DAYS = [1, 2, 3, 4, 5]  # day 1 is the earliest date in orders.csv
SLOTTINGS = ["chaotic", "frequency"]  # status quo, or slotting by access frequency
N_ORDERS = None  # only the first n orders of each day by order ID; None means all

# "basic" is Algorithm 1 (Task 4), "extended" adds the relocate operator (Task 7)
HEURISTICS = ["basic", "extended"]

# Extended heuristic (Task 7)
SEED = 42  # fixed seed, so every run gives the same result
P_RELOCATE = 0.5  # chance per iteration of trying the relocate operator instead of 2-opt
MAX_NO_IMPROVEMENT = 100  # stop once this many iterations in a row bring no improvement

# Optional steps (Task 5/6/7)
RUN_FEASIBILITY_CHECK = True  # Task 5: check every solution and recompute its tours on the graph
RUN_VISUALIZATION = True  # Task 5/6: plot the tours of a small test instance
RUN_EVALUATION = True  # Task 6/7: summary tables (Polars) and figures (Matplotlib)

# The plots use a small test instance, because full days have far too many tours to read
VIS_DAY = 1
VIS_N_ORDERS = 30  # the first 30 orders of that day
VIS_HEURISTIC = "basic"  # "basic" or "extended"


def solve(instance: Instance, heuristic: str) -> Solution:
    """Solves the instance with the heuristic of the given name ("basic" or "extended")."""
    if heuristic == "basic":
        return picking_heuristic(instance)
    if heuristic == "extended":
        return extended_picking_heuristic(instance, SEED, P_RELOCATE, MAX_NO_IMPROVEMENT)
    raise ValueError(f"Unknown heuristic {heuristic!r}, use 'basic' or 'extended'")


def run_feasibility_check(solutions: list[Solution], warehouse: WarehouseGraph) -> None:
    """Checks every solution, prints the outcome and saves one row per solution as CSV."""
    print("\n=== Feasibility check (independent recomputation with the graph) ===")
    distances = GraphDistances(warehouse.graph)  # shared, so its cache is reused across checks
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


def run_visualization(generator: InstanceGenerator) -> None:
    """Creates all plots for the small test instance given by VIS_DAY and VIS_N_ORDERS.

    Plots with more tours than MAX_TOURS_TO_PLOT would be unreadable, so they are
    skipped with a note instead of stopping the run before the evaluation.
    """
    plot_dir = OUTPUT_DIR / "plots"
    # Task 5: one tour before and after 2-opt (a single tour always fits)
    instance = generator.generate(VIS_DAY, VIS_N_ORDERS, "chaotic")
    nn_tour, improved_tour = select_tour_for_two_opt(instance)
    plot_two_opt_comparison(
        instance, nn_tour, improved_tour, plot_dir / f"{instance.name}_two_opt.png"
    )
    # Task 5: all tours of the small instance, one plot per slotting.
    # Task 6: the same orders under both slottings, side by side.
    small_solutions = []
    for slotting in ("chaotic", "frequency"):
        small_instance = generator.generate(VIS_DAY, VIS_N_ORDERS, slotting)
        solution = solve(small_instance, VIS_HEURISTIC)
        small_solutions.append(solution)
    too_large = [s for s in small_solutions if s.n_batches > MAX_TOURS_TO_PLOT]
    if too_large:
        for solution in too_large:
            print(
                f"Skipped tour plots: {solution.instance.name} has {solution.n_batches} tours, "
                f"at most {MAX_TOURS_TO_PLOT} can be told apart (lower VIS_N_ORDERS)"
            )
        print(f"\nPlots saved to {plot_dir}")
        return
    for solution in small_solutions:
        plot_solution_tours(solution, plot_dir / f"{solution.instance.name}_tours.png")
    plot_slotting_comparison(
        small_solutions,
        plot_dir / f"day{VIS_DAY}_n{VIS_N_ORDERS}_slotting_comparison.png",
    )
    print(f"\nPlots saved to {plot_dir}")


def main() -> None:
    """Loads the data, solves all configured instances and writes every result."""
    data = load_data(DATA_DIR)
    save_cleaning_report(data, OUTPUT_DIR / "cleaning")

    # The warehouse is the same for every instance, so its graph is built only once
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

    # tours.csv lists every tour a picker walks; summary.csv has one row per solution
    results_dir = OUTPUT_DIR / "solutions"
    results_dir.mkdir(parents=True, exist_ok=True)
    pl.concat([solution.to_dataframe() for solution in solutions]).write_csv(
        results_dir / "tours.csv"
    )
    pl.DataFrame([solution.summary() for solution in solutions]).write_csv(
        results_dir / "summary.csv"
    )

    # Optional steps, switched on or off at the top of this file
    if RUN_FEASIBILITY_CHECK:
        run_feasibility_check(solutions, warehouse)
    if RUN_VISUALIZATION:
        run_visualization(generator)
    if RUN_EVALUATION:
        evaluate(solutions, OUTPUT_DIR / "evaluation")
    print(f"\nAll results saved to {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
