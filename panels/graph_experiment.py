"""Figure 2 experiment recovered from the October 2025 execution history.

The fixed bridge list was inferred by re-running the original graph and
comparing the resulting curves with the embedded plots. No measurements
are read from images. See NOTES.md for the two documented protocols.
"""
from pathlib import Path
import csv
import random

import networkx as nx
import numpy as np


BRIDGES = ((47, 8), (8, 41), (41, 46), (46, 53), (53, 71), (71, 85), (85, 89))


def performance_graph():
    """Rebuild the 100-node graph and preserve its original neighbour order."""
    graph = nx.erdos_renyi_graph(100, 0.03, seed=42, directed=False)
    assert graph.number_of_edges() == 138
    assert [len(c) for c in nx.connected_components(graph)] == [92, 1, 1, 1, 1, 2, 1, 1]
    graph.add_edges_from(BRIDGES)
    assert graph.number_of_edges() == 145 and nx.diameter(graph) == 15
    assert abs(nx.average_shortest_path_length(graph) - 4.775757575757576) < 1e-12
    return graph


def walks(graph, n_per_node, length, seed):
    """Use one independent Python Random stream for each point and repetition."""
    rng = random.Random(seed)
    neighbours = [list(graph.neighbors(i)) for i in range(len(graph))]
    episodes = np.empty((n_per_node * len(graph), length + 1), dtype=np.int32)
    for k, row in enumerate(episodes):
        state = k // n_per_node
        row[0] = state
        for t in range(length):
            state = rng.choice(neighbours[state])
            row[t + 1] = state
    return episodes


def embed(episodes, n_nodes, graded=False, protocol="methods"):
    """Each node retains the largest of its within-episode activations."""
    rows, m = episodes.shape
    weights = np.ones(m)
    if graded:
        centre = (m - 1) / 2
        sigma = m / 4 if protocol == "historical" else (m - 1) / 4
        weights = np.exp(-0.5 * ((np.arange(m) - centre) / sigma) ** 2)
    features = np.zeros((rows, n_nodes))
    np.maximum.at(features, (np.arange(rows)[:, None], episodes), weights)
    return features


def plan_all(graph, utility, cap, penalty):
    """Vectorize the original greedy planner over all ordered state pairs.

    Candidate ties follow the graph's adjacency order. Each trial has its
    own used-action mask. A missing move or timeout gets the same penalty.
    """
    n = len(graph)
    neighbours = [list(graph.neighbors(i)) for i in range(n)]
    width = max(map(len, neighbours))
    nxt = np.full((n, width), n, dtype=int)
    action = np.full_like(nxt, sum(map(len, neighbours)))
    offset = 0
    for i, row in enumerate(neighbours):
        nxt[i, : len(row)] = row
        action[i, : len(row)] = np.arange(offset, offset + len(row))
        offset += len(row)
    u = np.vstack([np.asarray(utility, dtype=np.float32), np.full(n, -np.inf)])
    # The original direct-goal check takes precedence over any learned score.
    np.fill_diagonal(u, np.inf)
    state, goal = np.where(~np.eye(n, dtype=bool))
    lengths = np.full(len(state), penalty, dtype=np.int32)
    active = np.arange(len(state))
    used = np.zeros((len(state), offset + 1), dtype=bool)
    for step in range(1, cap + 1):
        curr = state[active]
        candidates = nxt[curr]
        idx = action[curr]
        scores = u[candidates, goal[active, None]]
        scores[used[active[:, None], idx]] = -np.inf
        pick = np.argmax(scores, axis=1)
        k = np.arange(len(active))
        viable = scores[k, pick] > -np.inf
        used[active, idx[k, pick]] = True
        state[active] = candidates[k, pick]
        reached = state[active] == goal[active]
        lengths[active[reached]] = step
        active = active[viable & ~reached]
        if not len(active):
            break
    return lengths


def evaluate(graph, episodes, cap, penalty, protocol="methods"):
    scores = []
    for graded in (False, True):
        embedding = embed(episodes, len(graph), graded, protocol)
        utility = embedding.T @ embedding
        if graded:
            np.fill_diagonal(utility, 0)  # Original include_self=False
        lengths = plan_all(graph, utility, cap, penalty)
        scores.append(lengths.mean())
    return scores


def run(panel, destination, repeats=10, protocol="methods"):
    """Generate an independent seeded repeat of a Figure 2 performance sweep.

    Each row describes one set of balanced walks on the fixed graph. Every
    non-identical ordered start/goal pair is evaluated for both ECM variants.
    """
    if panel not in ("Fig2C", "Fig2D"):
        raise ValueError("Expected Fig2C or Fig2D.")
    if repeats < 1:
        raise ValueError("A positive number of repeats is required.")
    if protocol not in ("historical", "methods"):
        raise ValueError(protocol)
    seed = 42
    graph = performance_graph()
    diameter = nx.diameter(graph)
    optimal = nx.average_shortest_path_length(graph)
    by_count = panel == "Fig2C"
    values = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if by_count else range(2, 26)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "protocol",
                "graded_sigma",
                "repeat",
                "graph_seed",
                "walk_seed",
                "nodes",
                "episodes",
                "length",
                "ecm",
                "graded_ecm",
                "dijkstra",
                "diameter",
            ]
        )
        for repeat in range(repeats):
            for j, x in enumerate(values):
                n_per_node, length = (
                    (x, 20 if protocol == "historical" else 16) if by_count else (100, x)
                )
                walk_seed = seed + (1000 if by_count else 123) * repeat + j
                episodes = walks(graph, n_per_node, length, walk_seed)
                ecm, graded = evaluate(graph, episodes, 32, diameter, protocol)
                writer.writerow(
                    [
                        protocol,
                        (length + int(protocol == "historical")) / 4,
                        repeat + 1,
                        seed,
                        walk_seed,
                        len(graph),
                        len(episodes),
                        length,
                        ecm,
                        graded,
                        optimal,
                        diameter,
                    ]
                )
            stream.flush()
    return destination


def projection(panel):
    """Project the same graph as C and D using the manuscript's A and B protocol.

    These are new illustrations. The original A feature matrix was unseeded.
    The original B source did not preserve the exact connection choices.
    """
    from sklearn.decomposition import PCA

    graph = performance_graph()
    if panel == "Fig2A":
        bank = np.random.RandomState(42).standard_normal((1000, len(graph)))
    elif panel == "Fig2B":
        bank = embed(walks(graph, 10, 16, 42), len(graph))
    else:
        raise ValueError(panel)
    xyz = PCA(n_components=3, svd_solver="full").fit_transform(bank.T)
    return graph, xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
