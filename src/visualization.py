"""Plots the warehouse graph and tours (Task 5, also used in Task 6).

The warehouse graph is drawn with NetworkX at the coordinates stored in each
node's "pos" attribute. A tour is not drawn as straight lines between its
stops, because pickers can't walk through shelves. Instead, the shortest path
in the graph between each pair of consecutive stops is expanded with
nx.shortest_path, and the edges of that path are drawn. The plot therefore
shows the route a picker actually walks through the aisles.

All figures are saved as PNG and never shown on screen:
    plot_two_opt_comparison   one tour before and after 2-opt
    plot_solution_tours       all tours of a small instance (e.g. 30 orders)
    plot_slotting_comparison  the tours of a small instance under the status
                              quo and under frequency-based slotting, side by side
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, so it also works without a display

import matplotlib.pyplot as plt  # noqa: E402  (has to come after matplotlib.use)
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.heuristic import construct_batches, construct_tours, two_opt  # noqa: E402
from src.instance import Instance  # noqa: E402
from src.solution import Solution, tour_length  # noqa: E402
from src.warehouse_graph import DEPOT, WarehouseGraph  # noqa: E402

# Tour colors in a fixed order, from a palette checked for color blindness
TOUR_COLORS = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
]
GRAPH_COLOR = "#cfcfcf"  # the warehouse's walking paths, drawn in the background
TEXT_COLOR = "#191919"
# With more tours than colors, the tours could not be told apart, so such
# instances are not plotted
MAX_TOURS_TO_PLOT = len(TOUR_COLORS)


# Building blocks

def draw_warehouse(ax: plt.Axes, warehouse: WarehouseGraph) -> None:
    """Draws the warehouse: walking paths in light grey, the depot as a black square."""
    graph = warehouse.graph
    pos = nx.get_node_attributes(graph, "pos")
    nx.draw_networkx_edges(graph, pos, ax=ax, edge_color=GRAPH_COLOR, width=0.8)
    pick_nodes = [n for n in graph.nodes if n != DEPOT and n[0] == "pick"]
    nx.draw_networkx_nodes(
        graph, pos, nodelist=pick_nodes, ax=ax, node_size=1.5, node_color=GRAPH_COLOR
    )
    nx.draw_networkx_nodes(
        graph, pos, nodelist=[DEPOT], ax=ax, node_shape="s", node_size=90, node_color=TEXT_COLOR
    )
    # Aisle numbers go above the back cross aisle, and "Depot" below the depot
    config = warehouse.config
    y_top = max(y for _, y in pos.values())
    for a in range(1, config.num_aisles + 1):
        x, _ = pos[("back", a)]
        ax.text(x, y_top + 1.5, str(a), ha="center", va="bottom", fontsize=7, color="#666666")
    x_depot, y_depot = pos[DEPOT]
    ax.text(x_depot, y_depot - 1.5, "Depot", ha="center", va="top", fontsize=8, color=TEXT_COLOR)
    ax.set_aspect("equal")
    ax.axis("off")


def walking_path(tour: np.ndarray, warehouse: WarehouseGraph) -> list:
    """Expands a tour into every node the picker actually walks past.

    Between each pair of consecutive stops, the shortest path in the graph is
    filled in, e.g. depot → front cross aisle → the aisle's positions → stop.

    Args:
        tour: The tour [depot, t_1, ..., t_k, depot] as matrix indices.
        warehouse: The warehouse graph.

    Returns:
        The node labels in walking order, from the depot back to the depot.
    """
    labels = [warehouse.nodes[i] for i in tour]
    path = [labels[0]]
    for u, v in zip(labels[:-1], labels[1:]):
        segment = nx.shortest_path(warehouse.graph, u, v, weight="weight")
        path.extend(segment[1:])  # the segment's first node is already in the path
    return path


def draw_tour(
    ax: plt.Axes,
    tour: np.ndarray,
    warehouse: WarehouseGraph,
    color: str,
    offset: float = 0.0,
    number_stops: bool = False,
) -> None:
    """Draws the walking path of one tour and marks its stops.

    Args:
        ax: The Matplotlib axes to draw on.
        tour: The tour as matrix indices.
        warehouse: The warehouse graph.
        color: Color of this tour.
        offset: Shift in metres along x and y, so that tours using the same
            aisle don't hide each other completely.
        number_stops: If True, the visiting order 1, 2, ... is written next
            to the stops.
    """
    graph = warehouse.graph
    node_pos = nx.get_node_attributes(graph, "pos")
    pos = {n: (x + offset, y + offset) for n, (x, y) in node_pos.items()}
    path = walking_path(tour, warehouse)
    edges = list(zip(path[:-1], path[1:]))
    nx.draw_networkx_edges(graph, pos, edgelist=edges, ax=ax, edge_color=color, width=2.0)
    stops = [warehouse.nodes[i] for i in tour[1:-1]]
    nx.draw_networkx_nodes(
        graph,
        pos,
        nodelist=stops,
        ax=ax,
        node_size=28,
        node_color=color,
        edgecolors="white",
        linewidths=0.8,
    )
    if number_stops:
        for k, stop in enumerate(stops, start=1):
            x, y = pos[stop]
            ax.text(x + 0.9, y, str(k), fontsize=7, color=TEXT_COLOR, va="center")


def draw_solution(ax: plt.Axes, solution: Solution) -> list[Line2D]:
    """Draws the warehouse and every tour of a solution, each in its own color.

    Args:
        ax: The Matplotlib axes to draw on.
        solution: The solution whose tours are drawn.

    Returns:
        One legend handle per tour.
    """
    instance = solution.instance
    warehouse = instance.warehouse
    draw_warehouse(ax, warehouse)
    lengths = solution.tour_lengths()
    n_tours = solution.n_batches
    handles = []
    for b, (batch, tour) in enumerate(zip(solution.batches, solution.tours)):
        color = TOUR_COLORS[b]
        # Spread the tours evenly around the aisle centre, at most 0.6 m to each side
        offset = 0.0 if n_tours == 1 else -0.6 + 1.2 * b / (n_tours - 1)
        draw_tour(ax, tour, warehouse, color, offset=offset)
        label = f"Tour {b + 1}: {len(batch)} orders, {len(tour) - 2} stops, {lengths[b]:.0f} m"
        handles.append(Line2D([0], [0], color=color, linewidth=2.5, label=label))
    return handles


def _check_plot_size(solution: Solution) -> None:
    """Refuses solutions with more tours than one plot can show readably."""
    if solution.n_batches > MAX_TOURS_TO_PLOT:
        raise ValueError(
            f"{solution.instance.name}: {solution.n_batches} tours are too many to plot "
            f"(max. {MAX_TOURS_TO_PLOT}); use a smaller instance, e.g. N_ORDERS = 30"
        )


def _legend_below(ax: plt.Axes, handles: list, ncol: int = 2) -> None:
    """Puts the legend below the plot, with an entry for the depot first."""
    depot = Line2D([0], [0], marker="s", color="none", markerfacecolor=TEXT_COLOR,
                   markersize=8, label="Depot")
    ax.legend(handles=[depot, *handles], loc="upper center", bbox_to_anchor=(0.5, 0.0),
              ncol=ncol, frameon=False, fontsize=8)


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Saves a figure as PNG and closes it, so that it no longer takes up memory.

    Args:
        fig: The figure to save.
        path: Where to save the file; missing folders are created.

    Returns:
        The path of the saved file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# Figures

def select_tour_for_two_opt(instance: Instance) -> tuple[np.ndarray, np.ndarray]:
    """Picks the tour that 2-opt improves the most, so the effect is easy to see.

    Args:
        instance: The instance whose batches are considered.

    Returns:
        The nearest-neighbour tour of that batch and the same tour after 2-opt.
    """
    nn_tours = construct_tours(instance, construct_batches(instance))
    improved = [two_opt(tour, instance.D) for tour in nn_tours]
    gains = [
        tour_length(a, instance.D) - tour_length(b, instance.D) for a, b in zip(nn_tours, improved)
    ]
    best = int(np.argmax(gains))  # on ties the first batch wins
    return nn_tours[best], improved[best]


def plot_two_opt_comparison(
    instance: Instance, nn_tour: np.ndarray, improved_tour: np.ndarray, path: Path
) -> Path:
    """Plots one tour before (nearest neighbour) and after 2-opt, side by side."""
    warehouse = instance.warehouse
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, tour, title in (
        (axes[0], nn_tour, "Before: nearest neighbour"),
        (axes[1], improved_tour, "After: 2-opt"),
    ):
        draw_warehouse(ax, warehouse)
        draw_tour(ax, tour, warehouse, TOUR_COLORS[0], number_stops=True)
        ax.set_title(f"{title} - {tour_length(tour, instance.D):.0f} m", fontsize=11)
    fig.suptitle(
        f"{instance.name}: one tour before and after 2-opt (numbers = visiting order)",
        fontsize=12,
    )
    fig.tight_layout()
    return save_figure(fig, path)


def plot_solution_tours(solution: Solution, path: Path) -> Path:
    """Plots all tours of a small instance (e.g. 30 orders) in one figure."""
    _check_plot_size(solution)
    fig, ax = plt.subplots(figsize=(11, 8))
    handles = draw_solution(ax, solution)
    _legend_below(ax, handles)
    ax.set_title(
        f"{solution.instance.name} ({solution.heuristic}): {solution.n_batches} tours, "
        f"{solution.total_distance():.0f} m",
        fontsize=12,
    )
    return save_figure(fig, path)


def plot_slotting_comparison(solutions: list[Solution], path: Path) -> Path:
    """Plots the tours of the same small instance under different slottings, side by side (Task 6).

    This shows how frequency-based slotting changes the tours compared with
    the status quo.
    """
    for solution in solutions:
        _check_plot_size(solution)
    fig, axes = plt.subplots(1, len(solutions), figsize=(9 * len(solutions), 6.5))
    axes = np.atleast_1d(axes)
    for ax, solution in zip(axes, solutions):
        handles = draw_solution(ax, solution)
        _legend_below(ax, handles, ncol=1)
        ax.set_title(
            f"Slotting: {solution.instance.slotting} - {solution.n_batches} tours, "
            f"{solution.total_distance():.0f} m",
            fontsize=11,
        )
    fig.suptitle(f"Same orders, different slotting ({solutions[0].heuristic} heuristic)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))  # leaves room for the overall title
    return save_figure(fig, path)
