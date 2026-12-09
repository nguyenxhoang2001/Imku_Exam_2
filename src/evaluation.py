"""Evaluates the scenarios and compares the two heuristics (Task 6 and Task 7).

The tables are Polars DataFrames, saved as CSV in output/evaluation/:
    per_instance.csv          one row per instance and heuristic, with all key figures
    scenario_summary.csv      one row per scenario (slotting and heuristic), all days together
    slotting_comparison.csv   status quo against frequency-based slotting, day by day
    heuristic_comparison.csv  basic against extended heuristic, instance by instance

The figures are made with Matplotlib and saved as PNG in the same folder:
    fig1_distance_per_order_and_duration.png   walking distance per order and total
                                               duration over all days, per scenario
    fig2_tour_length_distribution.png          boxplots of the tour lengths per scenario
    fig3_heuristic_comparison.png              improvement and runtime of the extended
                                               heuristic compared with the basic one
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from src.solution import Solution  # noqa: E402

# Each heuristic keeps the same color in every figure
HEURISTIC_COLORS = {"basic": "#257de0", "extended": "#f47230"}
SLOTTING_NAMES = {"chaotic": "Status quo (chaotic)", "frequency": "Frequency-based"}
TEXT_COLOR = "#191919"
GRID_COLOR = "#e6e6e6"


# Tables

def tours_table(solutions: list[Solution]) -> pl.DataFrame:
    """Puts all tours of all solutions into one DataFrame, one row per tour."""
    return pl.concat([solution.to_dataframe() for solution in solutions])


def per_instance_table(solutions: list[Solution], tours: pl.DataFrame) -> pl.DataFrame:
    """Builds one row per instance and heuristic: Solution.summary() plus tour statistics."""
    config = solutions[0].instance.config
    summary = pl.DataFrame([solution.summary() for solution in solutions])
    tour_stats = (
        tours.group_by("instance", "heuristic")
        .agg(
            pl.col("length_m").mean().alias("mean_tour_length_m"),
            pl.col("length_m").max().alias("max_tour_length_m"),
            (pl.col("duration_s").mean() / 60).alias("mean_tour_duration_min"),
            (pl.col("duration_s").max() / 60).alias("max_tour_duration_min"),
            pl.col("n_orders").mean().alias("mean_orders_per_tour"),
            pl.col("n_stops").mean().alias("mean_stops_per_tour"),
            # Payload utilization is the batch weight as a share of the maximum payload
            (pl.col("weight_kg") / config.cart_max_weight_kg * 100)
            .mean()
            .alias("mean_payload_utilization_pct"),
        )
    )
    return (
        summary.join(tour_stats, on=["instance", "heuristic"], how="left")
        .with_columns((pl.col("duration_s") / 3600).alias("duration_h"))
        .sort("slotting", "heuristic", "date")
    )


def scenario_table(tours: pl.DataFrame, per_instance: pl.DataFrame) -> pl.DataFrame:
    """Builds one row per scenario (slotting and heuristic), with all days added up."""
    totals = per_instance.group_by("slotting", "heuristic").agg(
        pl.len().alias("n_days"),
        pl.col("n_orders").sum(),
        pl.col("n_tours").sum(),
        (pl.col("distance_m").sum() / 1000).alias("distance_km"),
        # Distance per order over all days: total distance divided by total orders,
        # which is not the same as the mean of the daily values
        (pl.col("distance_m").sum() / pl.col("n_orders").sum()).alias("distance_per_order_m"),
        pl.col("duration_h").sum().alias("total_duration_h"),
        pl.col("runtime_s").sum().alias("total_runtime_s"),
    )
    tour_stats = (
        tours.group_by("slotting", "heuristic")
        .agg(
            pl.col("length_m").mean().alias("mean_tour_length_m"),
            pl.col("length_m").median().alias("median_tour_length_m"),
            pl.col("length_m").max().alias("max_tour_length_m"),
            (pl.col("duration_s").mean() / 60).alias("mean_tour_duration_min"),
            (pl.col("duration_s").max() / 60).alias("max_tour_duration_min"),
            pl.col("n_orders").mean().alias("mean_orders_per_tour"),
        )
    )
    return totals.join(tour_stats, on=["slotting", "heuristic"]).sort("slotting", "heuristic")


def slotting_comparison_table(per_instance: pl.DataFrame) -> pl.DataFrame | None:
    """Compares status quo and frequency-based slotting for each day and heuristic.

    Returns:
        The comparison table, or None if the run did not solve both slottings.
    """
    if set(per_instance["slotting"]) != {"chaotic", "frequency"}:
        return None
    keys = ["date", "heuristic"]

    def part(slotting: str) -> pl.DataFrame:
        return per_instance.filter(pl.col("slotting") == slotting).select(
            *keys,
            pl.col("distance_m").alias(f"distance_{slotting}_m"),
            pl.col("duration_h").alias(f"duration_{slotting}_h"),
            pl.col("mean_tour_length_m").alias(f"mean_tour_length_{slotting}_m"),
        )

    return (
        part("chaotic")
        .join(part("frequency"), on=keys)
        .with_columns(
            (100 * (1 - pl.col("distance_frequency_m") / pl.col("distance_chaotic_m"))).alias(
                "distance_saving_pct"
            ),
            (100 * (1 - pl.col("duration_frequency_h") / pl.col("duration_chaotic_h"))).alias(
                "duration_saving_pct"
            ),
        )
        .sort("heuristic", "date")
    )


def heuristic_comparison_table(per_instance: pl.DataFrame) -> pl.DataFrame | None:
    """Compares the basic and extended heuristic on each instance (Task 7).

    The comparison covers walking distance and computation time.

    Returns:
        The comparison table, or None if the run did not use both heuristics.
    """
    if set(per_instance["heuristic"]) != {"basic", "extended"}:
        return None
    keys = ["instance", "date", "slotting"]

    def part(heuristic: str) -> pl.DataFrame:
        return per_instance.filter(pl.col("heuristic") == heuristic).select(
            *keys,
            pl.col("n_tours").alias(f"tours_{heuristic}"),
            pl.col("distance_m").alias(f"distance_{heuristic}_m"),
            pl.col("runtime_s").alias(f"runtime_{heuristic}_s"),
        )

    return (
        part("basic")
        .join(part("extended"), on=keys)
        .with_columns(
            (pl.col("distance_basic_m") - pl.col("distance_extended_m")).alias("improvement_m"),
            (100 * (1 - pl.col("distance_extended_m") / pl.col("distance_basic_m"))).alias(
                "improvement_pct"
            ),
        )
        .sort("slotting", "date")
    )


# Figures

def _style(ax: plt.Axes) -> None:
    """Gives the axes a quiet look: no top or right frame, light grid lines behind the data."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)


def _grouped_bars(ax: plt.Axes, table: pl.DataFrame, column: str, fmt: str) -> None:
    """Draws a group of bars per slotting, one bar per heuristic, each labelled with its value."""
    slottings = [s for s in SLOTTING_NAMES if s in set(table["slotting"])]
    heuristics = [h for h in HEURISTIC_COLORS if h in set(table["heuristic"])]
    width = 0.8 / len(heuristics)
    x = np.arange(len(slottings))
    for k, heuristic in enumerate(heuristics):
        values = [
            table.filter((pl.col("slotting") == s) & (pl.col("heuristic") == heuristic))[
                column
            ].item()
            for s in slottings
        ]
        bars = ax.bar(
            x + (k - (len(heuristics) - 1) / 2) * width,
            values,
            width=width * 0.92,  # leaves a small gap between neighbouring bars
            color=HEURISTIC_COLORS[heuristic],
            label=f"{heuristic} heuristic",
        )
        ax.bar_label(bars, labels=[fmt.format(v) for v in values], fontsize=8,
                     color=TEXT_COLOR, padding=2)
    ax.set_xticks(x, [SLOTTING_NAMES[s] for s in slottings])
    _style(ax)


def plot_distance_and_duration(scenario: pl.DataFrame, path: Path) -> Path:
    """Draws figure 1: walking distance per order and total duration over all days, per scenario."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    _grouped_bars(axes[0], scenario, "distance_per_order_m", "{:.1f} m")
    axes[0].set_ylabel("Walking distance per order [m]")
    axes[0].set_title("Walking distance per order (all days)", fontsize=11)
    _grouped_bars(axes[1], scenario, "total_duration_h", "{:.0f} h")
    axes[1].set_ylabel("Total duration of all tours [h]")
    axes[1].set_title("Total duration over all days", fontsize=11)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_tour_length_distribution(tours: pl.DataFrame, path: Path) -> Path:
    """Draws figure 2: how the tour lengths are spread in each scenario, as boxplots."""
    slottings = [s for s in SLOTTING_NAMES if s in set(tours["slotting"])]
    heuristics = [h for h in HEURISTIC_COLORS if h in set(tours["heuristic"])]
    data, labels, colors = [], [], []
    for s in slottings:
        for h in heuristics:
            lengths = tours.filter((pl.col("slotting") == s) & (pl.col("heuristic") == h))
            data.append(lengths["length_m"].to_numpy())
            labels.append(f"{SLOTTING_NAMES[s]}\n{h}")
            colors.append(HEURISTIC_COLORS[h])
    fig, ax = plt.subplots(figsize=(2.4 * len(data) + 2, 5))
    boxes = ax.boxplot(data, patch_artist=True, widths=0.55,
                       medianprops={"color": TEXT_COLOR, "linewidth": 1.5},
                       flierprops={"markersize": 3, "markerfacecolor": "#9c9c9c",
                                   "markeredgecolor": "none"})
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(TEXT_COLOR)
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylabel("Tour length [m]")
    ax.set_title("Distribution of the tour lengths per scenario (all days)", fontsize=11)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_heuristic_comparison(comparison: pl.DataFrame, path: Path) -> Path:
    """Draws figure 3: the extended heuristic compared with the basic one on each instance.

    The left panel shows how much shorter the walking distance becomes, in
    percent. The right panel shows the computation time on a log scale.
    """
    names = [f"Day {d.day:02d}.{d.month:02d}\n{s}" for d, s in
             zip(comparison["date"], comparison["slotting"])]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

    bars = axes[0].bar(x, comparison["improvement_pct"], color=HEURISTIC_COLORS["extended"],
                       width=0.7)
    axes[0].bar_label(bars, labels=[f"{v:.1f}%" for v in comparison["improvement_pct"]],
                      fontsize=7, padding=2)
    axes[0].set_ylabel("Shorter walking distance [%]")
    axes[0].set_title("Extended vs. basic: reduction of the walking distance", fontsize=11)
    axes[0].set_xticks(x, names, fontsize=7)
    _style(axes[0])

    width = 0.4
    for k, heuristic in enumerate(("basic", "extended")):
        axes[1].bar(x + (k - 0.5) * width, comparison[f"runtime_{heuristic}_s"],
                    width=width * 0.92, color=HEURISTIC_COLORS[heuristic],
                    label=f"{heuristic} heuristic")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Computation time [s] (log scale)")
    axes[1].set_title("Computation time per instance", fontsize=11)
    axes[1].set_xticks(x, names, fontsize=7)
    axes[1].legend(frameon=False, fontsize=9)
    _style(axes[1])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# Everything together, called from main.py

def evaluate(solutions: list[Solution], output_dir: Path) -> dict[str, pl.DataFrame]:
    """Builds all tables and figures, saves them to output_dir and prints the
    most important tables to the console.

    Args:
        solutions: All solutions of the run.
        output_dir: Folder for the CSV files and figures.

    Returns:
        The tables by name, e.g. "scenario_summary".
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    tours = tours_table(solutions)  # built once and shared by tables and figures
    per_instance = per_instance_table(solutions, tours)
    tables = {
        "per_instance": per_instance,
        "scenario_summary": scenario_table(tours, per_instance),
    }
    slotting = slotting_comparison_table(per_instance)
    if slotting is not None:
        tables["slotting_comparison"] = slotting
    heuristics = heuristic_comparison_table(per_instance)
    if heuristics is not None:
        tables["heuristic_comparison"] = heuristics

    for name, table in tables.items():
        table.write_csv(output_dir / f"{name}.csv", float_precision=3)

    plot_distance_and_duration(
        tables["scenario_summary"], output_dir / "fig1_distance_per_order_and_duration.png"
    )
    plot_tour_length_distribution(tours, output_dir / "fig2_tour_length_distribution.png")
    if heuristics is not None:
        plot_heuristic_comparison(heuristics, output_dir / "fig3_heuristic_comparison.png")

    # Print the tables that answer the questions of Task 3 and Task 7. Only the
    # most important columns are shown here; the CSV files contain all of them.
    console_columns = {
        "scenario_summary": ["slotting", "heuristic", "n_tours", "distance_km",
                             "distance_per_order_m", "total_duration_h",
                             "mean_tour_length_m", "total_runtime_s"],
        "slotting_comparison": ["date", "heuristic", "distance_chaotic_m",
                                "distance_frequency_m", "distance_saving_pct",
                                "duration_saving_pct"],
        "heuristic_comparison": ["instance", "distance_basic_m", "distance_extended_m",
                                 "improvement_pct", "runtime_basic_s", "runtime_extended_s"],
    }
    with pl.Config(tbl_cols=-1, tbl_width_chars=160, float_precision=2, tbl_rows=30,
                   tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True):
        for name, columns in console_columns.items():
            if name in tables:
                print(f"\n=== {name} (all columns in {name}.csv) ===")
                print(tables[name].select(columns))
    return tables
