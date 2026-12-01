"""Plots of the warehouse graph and the walked routes (Task 5).

The route between two consecutive stops is drawn as the real shortest path
through the aisles and cross aisles (expand_path), not as a straight line.
Overlapping tours are shifted by a small offset so every tour stays visible.

Only small solutions are plotted (max_tours); a day with ~150 tours is not
readable and raises a ValueError instead.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no window

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from src.solution import Solution
from src.warehouse_graph import DEPOT, WarehouseGraph

# Fixed categorical order (never cycled): blue, orange, aqua, yellow,
# magenta, green, violet, red
TOUR_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAPH_COLOR = "#d4d4d4"
TEXT_COLOR = "#444444"


def expand_path(graph: nx.Graph, tour: list) -> list:
    """Full walked node sequence: shortest path between consecutive stops."""
    path = [tour[0]]
    for u, v in zip(tour[:-1], tour[1:]):
        path += nx.shortest_path(graph, u, v, weight="weight")[1:]
    return path


def tour_distance(warehouse: WarehouseGraph, tour: list) -> float:
    return sum(warehouse.dist(u, v) for u, v in zip(tour[:-1], tour[1:]))


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------
def draw_warehouse(ax, warehouse: WarehouseGraph) -> None:
    """Grey warehouse graph, aisle numbers and the depot."""
    graph = warehouse.graph
    pos = nx.get_node_attributes(graph, "pos")
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=GRAPH_COLOR, width=0.8)
    picks = [n for n in graph if n != DEPOT and n[0] == "pick"]
    nx.draw_networkx_nodes(graph, pos, nodelist=picks, ax=ax, node_size=2, node_color=GRAPH_COLOR)
    # aisle numbers below the front cross aisle
    n_aisles = warehouse.config.num_aisles
    for a in range(1, n_aisles + 1):
        x, y = pos[("front", a)]
        ax.text(x, y - 1.2, str(a), ha="center", va="top", fontsize=7, color=TEXT_COLOR)
    x, y = pos[DEPOT]
    ax.scatter([x], [y], marker="s", s=70, color="black", zorder=5)
    ax.text(x, y - 1.6, "Depot", ha="center", va="top", fontsize=8, color=TEXT_COLOR)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_tour(ax, warehouse: WarehouseGraph, tour: list, color: str, offset: float = 0.0,
              number_stops: bool = False) -> None:
    """Walked path of one tour (shifted by `offset` metres) plus its stops."""
    graph = warehouse.graph
    pos = {n: (x + offset, y + offset) for n, (x, y) in nx.get_node_attributes(graph, "pos").items()}
    # the walked path as one continuous line through the expanded node sequence
    path = expand_path(graph, tour)
    xs, ys = zip(*(pos[n] for n in path))
    ax.plot(xs, ys, color=color, linewidth=2.0, solid_joinstyle="round", zorder=3)
    stops = tour[1:-1]
    drawn = nx.draw_networkx_nodes(graph, pos, nodelist=stops, ax=ax, node_size=28,
                                   node_color=color, edgecolors="white", linewidths=1.0)
    if drawn is not None:
        drawn.set_zorder(4)
    if number_stops:
        for k, n in enumerate(stops, start=1):
            x, y = pos[n]
            ax.text(x + 0.9, y, str(k), fontsize=7, va="center", color=TEXT_COLOR)


def legend_handle(color: str, label: str) -> Line2D:
    return Line2D([0], [0], color=color, lw=2, marker="o", markersize=5,
                  markeredgecolor="white", label=label)


def _offsets(n: int, step: float = 0.35) -> list[float]:
    """Symmetric small offsets so overlapping tours stay distinguishable."""
    return [(k - (n - 1) / 2) * step for k in range(n)]


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def most_improved_batch(solution: Solution) -> int:
    """Index of the tour that 2-opt shortened the most (for the before/after plot)."""
    wh = solution.instance.warehouse
    gains = [tour_distance(wh, a) - tour_distance(wh, b)
             for a, b in zip(solution.initial_tours, solution.tours)]
    return max(range(len(gains)), key=lambda k: (gains[k], -k))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_two_opt_comparison(solution: Solution, batch: int, path: Path) -> Path:
    """One tour before (nearest neighbour) and after 2-opt, side by side."""
    if solution.initial_tours is None:
        raise ValueError("Solution has no initial tours to compare")
    wh = solution.instance.warehouse
    before, after = solution.initial_tours[batch], solution.tours[batch]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, tour, title, color in (
        (axes[0], before, "Nearest neighbour", TOUR_COLORS[1]),
        (axes[1], after, "After 2-opt", TOUR_COLORS[0]),
    ):
        draw_warehouse(ax, wh)
        draw_tour(ax, wh, tour, color, number_stops=True)
        ax.set_title(f"{title}: {tour_distance(wh, tour):.0f} m", fontsize=11)
    fig.suptitle(
        f"{solution.instance.name}, tour {batch + 1}: {len(before) - 2} stops "
        "(numbers = visiting order)", fontsize=12,
    )
    return _save(fig, path)


def _draw_solution(ax, solution: Solution, max_tours: int) -> None:
    if solution.n_batches > max_tours:
        raise ValueError(
            f"{solution.n_batches} tours are too many to plot (max {max_tours}); "
            "use a smaller instance"
        )
    wh = solution.instance.warehouse
    draw_warehouse(ax, wh)
    handles = []
    for k, (tour, offset) in enumerate(zip(solution.tours, _offsets(solution.n_batches))):
        color = TOUR_COLORS[k]
        draw_tour(ax, wh, tour, color, offset)
        label = (f"Tour {k + 1}: {len(solution.batches[k])} orders, "
                 f"{tour_distance(wh, tour):.0f} m")
        handles.append(legend_handle(color, label))
    total = sum(tour_distance(wh, t) for t in solution.tours)
    ax.set_title(f"{solution.instance.name} ({solution.heuristic}): "
                 f"{solution.n_batches} tours, {total:.0f} m", fontsize=11)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8,
              frameon=False)


def plot_solution_tours(solution: Solution, path: Path, max_tours: int = len(TOUR_COLORS)) -> Path:
    """All tours of a small solution in one plot, one colour per tour."""
    fig, ax = plt.subplots(figsize=(14, 7))
    try:
        _draw_solution(ax, solution, max_tours)
    except ValueError:
        plt.close(fig)
        raise
    return _save(fig, path)


def plot_slotting_comparison(status_quo: Solution, frequency: Solution, path: Path,
                             max_tours: int = len(TOUR_COLORS)) -> Path:
    """Tours of the same small instance with chaotic vs frequency slotting."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 13))
    try:
        _draw_solution(axes[0], status_quo, max_tours)
        _draw_solution(axes[1], frequency, max_tours)
    except ValueError:
        plt.close(fig)
        raise
    return _save(fig, path)
