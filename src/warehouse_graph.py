"""Warehouse graph and distance matrix (Task 3).

This module turns the numbers in warehouse_config.csv into a walking network
and works out the shortest walking distance between every pair of points, once.
After that, the heuristics only look up D[i, j] and never search for paths
themselves.

Each node has one of four kinds of label:
    DEPOT           the depot
    ("pick", a, p)  the pick location in the middle of aisle a at position p
    ("front", a)    where aisle a meets the front cross aisle
    ("back", a)     where aisle a meets the back cross aisle

Every node stores its coordinates in metres in the attribute "pos":
    x = (a - 1) * aisle_spacing
    the front cross aisle lies at y = 0
    position p lies at y = cross_aisle_to_position + (p - 1) * position_spacing
    the back cross aisle lies cross_aisle_to_position above the last position
    the depot lies depot_to_cross_aisle below the front cross aisle, in front
    of the configured aisle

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
    """Builds the node label of the pick location at (aisle, position)."""
    return ("pick", int(aisle), int(position))


def build_warehouse_graph(config: WarehouseConfig) -> nx.Graph:
    """Builds the walking graph of the warehouse, using nothing but the config."""
    graph = nx.Graph()
    n_aisles = config.num_aisles
    n_pos = config.positions_per_aisle

    def y_of_position(p: int) -> float:
        return config.cross_aisle_to_position_m + (p - 1) * config.position_spacing_m

    y_back = y_of_position(n_pos) + config.cross_aisle_to_position_m

    # The pick nodes are added first, in (aisle, position) order. WarehouseGraph
    # numbers the matrix rows in insertion order, and the nearest-neighbour
    # tie-break of the heuristic depends on exactly this order.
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

    # Edges, weighted with their walking length in metres
    for a in range(1, n_aisles + 1):
        # Each aisle connects to the front cross aisle at its first position
        # and to the back cross aisle at its last position
        graph.add_edge(
            ("front", a), pick_node(a, 1), weight=config.cross_aisle_to_position_m
        )
        graph.add_edge(
            pick_node(a, n_pos), ("back", a), weight=config.cross_aisle_to_position_m
        )
        # Neighbouring positions within the aisle
        for p in range(1, n_pos):
            graph.add_edge(
                pick_node(a, p), pick_node(a, p + 1), weight=config.position_spacing_m
            )
    # Neighbouring crossings along the front and the back cross aisle
    for a in range(1, n_aisles):
        graph.add_edge(("front", a), ("front", a + 1), weight=config.aisle_spacing_m)
        graph.add_edge(("back", a), ("back", a + 1), weight=config.aisle_spacing_m)
    # The depot connects to the front cross aisle right in front of its aisle
    graph.add_edge(
        DEPOT,
        ("front", config.depot_in_front_of_aisle),
        weight=config.depot_to_cross_aisle_m,
    )
    return graph


@dataclass
class WarehouseGraph:
    """The warehouse graph together with the shortest distances between all its nodes.

    Attributes:
        config: Warehouse parameters the graph was built from.
        graph: The NetworkX graph; each node stores its (x, y) in "pos".
        nodes: Node labels in matrix order, so nodes[i] belongs to row and column i.
        index: Maps each node label to its matrix index (the reverse of nodes).
        D: Shortest walking distances; D[i, j] is the distance between
            nodes[i] and nodes[j] in metres.
    """

    config: WarehouseConfig
    graph: nx.Graph
    nodes: list
    index: dict
    D: np.ndarray

    @classmethod
    def from_config(cls, config: WarehouseConfig) -> "WarehouseGraph":
        """Builds the graph from the config and computes all shortest distances once."""
        graph = build_warehouse_graph(config)
        nodes = list(graph.nodes)
        # Floyd-Warshall finds the shortest distance between every pair of nodes
        # and returns them as a NumPy matrix
        D = nx.floyd_warshall_numpy(graph, nodelist=nodes, weight="weight")
        index = {node: i for i, node in enumerate(nodes)}
        return cls(
            config=config, graph=graph, nodes=nodes, index=index, D=np.asarray(D)
        )

    @property
    def depot_idx(self) -> int:
        """Matrix index of the depot."""
        return self.index[DEPOT]
