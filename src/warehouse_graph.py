"""Warehouse graph and distance matrix (Task 3).

The module turns the numbers in warehouse_config.csv into a walking network,
then works out the shortest walking distance between every pair of points once.
Later, the heuristic just looks up D[i, j] and never does any pathfinding itself.

Node labels:
    DEPOT                  the depot
    ("pick", a, p)         pick location in the middle of aisle a at position p
    ("front", a)           crossing of aisle a with the front cross aisle
    ("back", a)            crossing of aisle a with the back cross aisle

Coordinates (node attribute "pos", in metres):
    x = (a - 1) * aisle_spacing
    front cross aisle at y = 0
    position p at y = cross_aisle_to_position + (p - 1) * position_spacing
    back cross aisle at y = last position + cross_aisle_to_position
    depot at y = -depot_to_cross_aisle, below the configured aisle

Example (4 aisles, 6 positions, depot in front of aisle 2):

    back  o-------o-------o-------o
          |       |       |       |
          *       *       *       *     * = pick location (aisle, position)
          ...     ...     ...     ...
          *       *       *       *
          |       |       |       |
    front o-------o-------o-------o
                  |
                  D  depot

"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from src.data_loader import WarehouseConfig

DEPOT = "depot"


def pick_node(aisle: int, position: int) -> tuple:
    """Node label of the pick location (aisle, position)."""
    return ("pick", int(aisle), int(position))


def build_warehouse_graph(config: WarehouseConfig) -> nx.Graph:
    """Build the walking graph of the warehouse from the config only."""
    graph = nx.Graph()
    n_aisles = config.num_aisles
    n_pos = config.positions_per_aisle

    def y_of_position(p: int) -> float:
        return config.cross_aisle_to_position_m + (p - 1) * config.position_spacing_m

    y_back = y_of_position(n_pos) + config.cross_aisle_to_position_m

    # Pick nodes are added first in (aisle, position) order. WarehouseGraph
    # uses this insertion order for the matrix index, which the nearest-
    # neighbour tie-break of the heuristic relies on.
    for a in range(1, n_aisles + 1):
        x = (a - 1) * config.aisle_spacing_m
        for p in range(1, n_pos + 1):
            graph.add_node(pick_node(a, p), pos=(x, y_of_position(p)))
    for a in range(1, n_aisles + 1):
        x = (a - 1) * config.aisle_spacing_m
        graph.add_node(("front", a), pos=(x, 0.0))
    for a in range(1, n_aisles + 1):
        x = (a - 1) * config.aisle_spacing_m
        graph.add_node(("back", a), pos=(x, y_back))
    depot_x = (config.depot_in_front_of_aisle - 1) * config.aisle_spacing_m
    graph.add_node(DEPOT, pos=(depot_x, -config.depot_to_cross_aisle_m))

    # --- Edges (weight = walking length in metres) --------------------------
    for a in range(1, n_aisles + 1):
        # front cross point -> first position, last position -> back cross point
        graph.add_edge(
            ("front", a), pick_node(a, 1), weight=config.cross_aisle_to_position_m
        )
        graph.add_edge(
            pick_node(a, n_pos), ("back", a), weight=config.cross_aisle_to_position_m
        )
        # consecutive positions within the aisle
        for p in range(1, n_pos):
            graph.add_edge(
                pick_node(a, p), pick_node(a, p + 1), weight=config.position_spacing_m
            )
    # neighbouring cross points along the front and back cross aisle
    for a in range(1, n_aisles):
        graph.add_edge(("front", a), ("front", a + 1), weight=config.aisle_spacing_m)
        graph.add_edge(("back", a), ("back", a + 1), weight=config.aisle_spacing_m)
    # depot -> front cross aisle (directly in front of the configured aisle)
    graph.add_edge(
        DEPOT,
        ("front", config.depot_in_front_of_aisle),
        weight=config.depot_to_cross_aisle_m,
    )
    return graph


@dataclass
class WarehouseGraph:
    """The warehouse graph plus its all-pairs shortest-path distance matrix.

    graph   NetworkX graph (node attribute "pos" = (x, y))
    nodes   node labels; nodes[i] is the node of matrix row/column i
    index   node label -> matrix index
    D       D[i, j] = shortest walking distance between nodes[i] and nodes[j]
    """

    config: WarehouseConfig
    graph: nx.Graph
    nodes: list
    index: dict
    D: np.ndarray

    @classmethod  # doens't need an already existing object to call the method.
    def from_config(
        cls, config: WarehouseConfig
    ) -> "WarehouseGraph":  # call to create the class WarehouseGraph
        graph = build_warehouse_graph(config)  # build the graph
        nodes = list(graph.nodes)

        D = nx.floyd_warshall_numpy(
            graph, nodelist=nodes, weight="weight"
        )  # Floyd-Warshall calculates the shortest distance from graph, returned as a NumPy matrix
        index = {node: i for i, node in enumerate(nodes)}
        return cls(
            config=config, graph=graph, nodes=nodes, index=index, D=np.asarray(D)
        )

    @property
    def depot_idx(self) -> int:
        return self.index[DEPOT]
