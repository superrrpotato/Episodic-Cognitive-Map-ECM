"""Recompute the paired, unassisted path-length analysis for Figure S1C–D.

Run either panel with run("FigS1C", "FigS1C_paired.csv") or
run("FigS1D", "FigS1D_paired.csv"). The adjacent directed_experiment
module supplies the original graph generator, walk sampler and utility table.
No saved experimental results are read.
"""

import csv
from pathlib import Path
import random

import networkx as nx
import numpy as np

import directed_experiment as de


COLUMNS = (
    "mode", "graph_seed", "walk_seed", "tie_seed", "x", "trajectories_per_node",
    "length_states", "reachable", "reached", "fallback", "excluded",
    "ecm_reached", "dijkstra_reached", "reached_pct",
)


def _best_actions(graph, scores):
    """Keep maximizing successors in the original adjacency order."""
    edge_index = {edge: i for i, edge in enumerate(graph.edges)}
    best = {}
    for node in graph:
        neighbours = list(graph.successors(node))
        if not neighbours:
            continue
        rows = scores[[edge_index[node, v] for v in neighbours]]
        tied = rows == rows.max(axis=0)
        for goal in graph:
            best[node, goal] = [neighbours[i] for i in np.flatnonzero(tied[:, goal])]
    return best


def _evaluate(graph, scores, distances, choices):
    """Count all initially reachable non-self pairs and score unaided successes.

    The fallback and excluded counts describe what the historical evaluation
    would have done with failed trials. Neither contributes to either mean.
    """
    best = _best_actions(graph, scores)
    reachable = reached = fallback = 0
    ecm_steps = shortest_steps = 0
    for start in graph:
        for goal in graph:
            if start == goal or goal not in distances[start]:
                continue
            reachable += 1
            state = start
            for steps in range(1, 65):
                options = best.get((state, goal))
                if not options:
                    break
                # A draw is also made for a single option to preserve the stream.
                state = choices.choice(options)
                if state == goal:
                    reached += 1
                    ecm_steps += steps
                    shortest_steps += distances[start][goal]
                    break
            if state != goal and goal in distances[state]:
                fallback += 1
    if not reached:
        raise ValueError("No unassisted successes for the paired comparison.")
    return (
        reachable, reached, fallback, reachable - reached - fallback,
        ecm_steps / reached, shortest_steps / reached, 100 * reached / reachable,
    )


def run(panel, destination, tie_seed=0):
    """Write one CSV row per graph and setting and return the destination Path.

    Both sweeps use ten graphs. S1C limits walks to eight states, counting the
    start. S1D uses 1,000 walks per node and varies the maximum state count.
    A single seeded action-choice stream advances throughout each panel.
    """
    if panel not in ("FigS1C", "FigS1D"):
        raise ValueError("Expected FigS1C or FigS1D.")
    count_sweep = panel == "FigS1C"
    mode, grid = ("C8", de.TRAJECTORIES) if count_sweep else ("D", de.LENGTHS)
    choices = random.Random(tie_seed)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for graph_seed in range(de.BASE_SEED, de.BASE_SEED + 10):
            graph, _ = de.directed_graph(graph_seed)
            distances = dict(nx.all_pairs_shortest_path_length(graph))
            for x in grid:
                count, length = (x, 8) if count_sweep else (1000, x)
                walk_seed = graph_seed + 10007 * x
                scores, _ = de.utility(graph, count, length, walk_seed)
                values = _evaluate(graph, scores, distances, choices)
                writer.writerow(
                    [mode, graph_seed, walk_seed, tie_seed, x, count, length, *values]
                )
    return destination
