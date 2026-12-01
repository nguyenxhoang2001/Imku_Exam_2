"""Evaluation of the scenarios and heuristics with Polars and Matplotlib (Task 6).

Tables (Polars DataFrames, saved as CSV by main.py):
    tour_records          one row per tour of every run
    summary_by_instance   one row per (heuristic, slotting, day)
    scenario_overview     one row per (heuristic, slotting), all days together
    heuristic_comparison  basic vs extended per instance (distance and runtime)

Figures:
    plot_distance_and_duration     walking distance per order and total
                                   duration over all days, per scenario
    plot_tour_length_distribution  boxplot of tour lengths per scenario
    plot_heuristic_comparison      distance and runtime of both heuristics
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import polars as pl

from src.solution import Solution

# Fixed categorical colours (slot order, never cycled)
SERIES_COLORS = ["#257de0", "#f47230"]
TEXT_COLOR = "#444444"
GRID_COLOR = "#e5e5e5"


@dataclass
class RunResult:
    """One solved instance with the settings that produced it."""

    solution: Solution
    day: int
    slotting: str
    heuristic: str

    @property
    def runtime_s(self) -> float:
        return self.solution.runtime_s


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def tour_records(results: list[RunResult]) -> pl.DataFrame:
    """All tours of all runs, with run settings and payload utilisation."""
    frames = []
    for r in results:
        cfg = r.solution.instance.config
        frames.append(
            r.solution.tour_table().with_columns(
                pl.lit(r.heuristic).alias("heuristic"),
                pl.lit(r.slotting).alias("slotting"),
                pl.lit(r.day).alias("day"),
                (pl.col("weight_kg") / cfg.cart_max_weight_kg).alias("payload_util"),
                (pl.col("n_orders") / cfg.cart_bins).alias("box_util"),
            )
        )
    front = ["heuristic", "slotting", "day"]
    df = pl.concat(frames)
    return df.select(front + [c for c in df.columns if c not in front])


def _runtimes(results: list[RunResult]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"heuristic": r.heuristic, "slotting": r.slotting, "day": r.day,
             "n_orders": r.solution.instance.n_orders, "runtime_s": r.runtime_s}
            for r in results
        ]
    )


def summary_by_instance(results: list[RunResult]) -> pl.DataFrame:
    """Key figures per (heuristic, slotting, day)."""
    keys = ["heuristic", "slotting", "day"]
    per_tour = tour_records(results).group_by(keys).agg(
        pl.len().alias("n_tours"),
        pl.col("distance_m").sum().alias("total_distance_m"),
        pl.col("distance_m").mean().alias("mean_tour_m"),
        pl.col("distance_m").max().alias("max_tour_m"),
        (pl.col("duration_s").sum() / 3600).alias("total_duration_h"),
        (pl.col("duration_s").mean() / 60).alias("mean_duration_min"),
        (pl.col("duration_s").max() / 60).alias("max_duration_min"),
        pl.col("n_orders").mean().alias("orders_per_tour"),
        pl.col("n_stops").mean().alias("stops_per_tour"),
        pl.col("payload_util").mean().alias("mean_payload_util"),
    )
    return (
        _runtimes(results)
        .join(per_tour, on=keys)
        .with_columns((pl.col("total_distance_m") / pl.col("n_orders")).alias("distance_per_order_m"))
        .sort(keys)
    )


def scenario_overview(results: list[RunResult]) -> pl.DataFrame:
    """Key figures per (heuristic, slotting) summed / averaged over all days."""
    tours = tour_records(results)
    keys = ["heuristic", "slotting"]
    runs = _runtimes(results).group_by(keys).agg(
        pl.col("n_orders").sum(), pl.col("runtime_s").sum().alias("total_runtime_s")
    )
    agg = tours.group_by(keys).agg(
        pl.len().alias("n_tours"),
        pl.col("distance_m").sum().alias("total_distance_m"),
        pl.col("distance_m").mean().alias("mean_tour_m"),
        (pl.col("duration_s").sum() / 3600).alias("total_duration_h"),
        (pl.col("duration_s").mean() / 60).alias("mean_duration_min"),
        (pl.col("duration_s").max() / 60).alias("max_duration_min"),
        pl.col("payload_util").mean().alias("mean_payload_util"),
    )
    return (
        runs.join(agg, on=keys)
        .with_columns((pl.col("total_distance_m") / pl.col("n_orders")).alias("distance_per_order_m"))
        .sort(keys)
    )


def heuristic_comparison(results: list[RunResult]) -> pl.DataFrame:
    """Basic vs extended heuristic per instance (only instances solved by both)."""
    s = summary_by_instance(results).select(
        "heuristic", "slotting", "day", "total_distance_m", "runtime_s"
    )
    basic = s.filter(pl.col("heuristic") == "basic").drop("heuristic")
    ext = s.filter(pl.col("heuristic") == "extended").drop("heuristic")
    return (
        basic.join(ext, on=["slotting", "day"], suffix="_extended")
        .rename({"total_distance_m": "distance_basic_m", "runtime_s": "runtime_basic_s",
                 "total_distance_m_extended": "distance_extended_m",
                 "runtime_s_extended": "runtime_extended_s"})
        .with_columns(
            (100 * (pl.col("distance_extended_m") / pl.col("distance_basic_m") - 1))
            .alias("distance_change_pct")
        )
        .sort(["slotting", "day"])
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=TEXT_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR)


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _only(results: list[RunResult], heuristic: str | None) -> tuple[list[RunResult], str]:
    heuristic = heuristic or results[0].heuristic
    return [r for r in results if r.heuristic == heuristic], heuristic


def plot_distance_and_duration(results: list[RunResult], path: Path,
                               heuristic: str | None = None) -> Path:
    """Left: walking distance per order per day and scenario.
    Right: total duration over all days per scenario."""
    results, heuristic = _only(results, heuristic)
    summary = summary_by_instance(results)
    overview = scenario_overview(results)
    slottings = overview["slotting"].to_list()
    days = sorted(summary["day"].unique().to_list())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 1.2]})
    width = 0.8 / len(slottings)
    groups = days + ["all"]
    for s_idx, slotting in enumerate(slottings):
        per_day = dict(summary.filter(pl.col("slotting") == slotting)
                       .select("day", "distance_per_order_m").iter_rows())
        per_day["all"] = overview.filter(pl.col("slotting") == slotting)["distance_per_order_m"][0]
        xs = [g + (s_idx - (len(slottings) - 1) / 2) * width for g in range(len(groups))]
        bars = ax1.bar(xs, [per_day[g] for g in groups], width * 0.94, color=SERIES_COLORS[s_idx],
                       label=slotting)
        ax1.bar_label(bars, fmt="%.1f", fontsize=7, color=TEXT_COLOR, padding=2)
    ax1.set_xticks(range(len(groups)), [f"Day {d}" for d in days] + ["All days"])
    _style(ax1, "Walking distance per order [m]")
    ax1.set_title("Walking distance per order", fontsize=11)
    ax1.set_ylim(top=ax1.get_ylim()[1] * 1.25)  # headroom for the legend
    ax1.legend(frameon=False, title="Slotting", ncols=len(slottings), loc="upper center")

    hours = overview["total_duration_h"].to_list()
    bars = ax2.bar(slottings, hours, 0.6, color=SERIES_COLORS[: len(slottings)])
    ax2.bar_label(bars, fmt="%.1f h", fontsize=8, color=TEXT_COLOR, padding=2)
    _style(ax2, "Total duration over all days [h]")
    ax2.set_title("Total picking duration", fontsize=11)
    fig.suptitle(f"Scenarios ({heuristic} heuristic)", fontsize=12)
    return _save(fig, path)


def plot_tour_length_distribution(results: list[RunResult], path: Path,
                                  heuristic: str | None = None) -> Path:
    """Boxplot of the tour lengths per scenario (all days pooled)."""
    results, heuristic = _only(results, heuristic)
    tours = tour_records(results)
    slottings = sorted(tours["slotting"].unique().to_list())
    data = [tours.filter(pl.col("slotting") == s)["distance_m"].to_list() for s in slottings]

    fig, ax = plt.subplots(figsize=(7, 5))
    box = ax.boxplot(data, patch_artist=True, widths=0.5,
                     medianprops={"color": "black"}, flierprops={"markersize": 3})
    ax.set_xticks(range(1, len(slottings) + 1), slottings)
    for patch, color in zip(box["boxes"], SERIES_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    _style(ax, "Tour length [m]")
    ax.set_xlabel("Slotting", color=TEXT_COLOR)
    ax.set_title(f"Distribution of tour lengths ({heuristic} heuristic, all days)", fontsize=11)
    return _save(fig, path)


def plot_heuristic_comparison(results: list[RunResult], path: Path) -> Path:
    """Top: change of the total walking distance of the extended heuristic
    relative to the basic one, per instance. Bottom: computation times."""
    cmp = heuristic_comparison(results)
    labels = [f"{s}\nday {d}" for s, d in zip(cmp["slotting"], cmp["day"])]
    x = list(range(cmp.height))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    bars = ax1.bar(x, cmp["distance_change_pct"].to_list(), 0.6, color=SERIES_COLORS[1])
    ax1.bar_label(bars, fmt="%.2f %%", fontsize=7, color=TEXT_COLOR, padding=2)
    ax1.axhline(0, color=TEXT_COLOR, linewidth=0.8)
    _style(ax1, "Walking distance vs basic [%]")
    ax1.margins(y=0.2)
    ax1.set_title("Extended vs basic heuristic per instance (negative = shorter)", fontsize=11)

    w = 0.4
    for k, (col, name) in enumerate((("runtime_basic_s", "basic"), ("runtime_extended_s", "extended"))):
        bars = ax2.bar([v + (k - 0.5) * w for v in x], cmp[col].to_list(), w * 0.94,
                       color=SERIES_COLORS[k], label=name)
        ax2.bar_label(bars, fmt="%.2f", fontsize=7, color=TEXT_COLOR, padding=2)
    _style(ax2, "Computation time [s]")
    ax2.margins(y=0.15)
    ax2.legend(frameon=False, title="Heuristic", loc="upper right")
    ax2.set_xticks(x, labels, fontsize=8)
    return _save(fig, path)
