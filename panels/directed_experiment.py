"""Directed graph studies from the authors' Directed Graph.ipynb.

The original planner chose randomly among tied maxima without recording its
global random state. We explicitly seed that stream for new computations.
"""
from pathlib import Path
import csv
import random

import networkx as nx
import numpy as np


BASE_SEED = 16453
TRAJECTORIES = tuple(range(10, 100, 10)) + tuple(range(100, 1001, 100))
LENGTHS = tuple(range(2, 21))


def directed_graph(seed=BASE_SEED):
    """Match gnp_random_graph(32, .06, directed=True, seed=Generator).

    Drawing in ordered-pair order also works on older releases of NetworkX
    that do not accept a NumPy Generator as a seed.
    """
    generator = np.random.default_rng(seed)
    graph = nx.DiGraph()
    graph.add_nodes_from(range(32))
    graph.add_edges_from(
        (i, j) for i in range(32) for j in range(32) if i != j and generator.random() < 0.06
    )
    return graph, generator


def layout():
    """Recreate the original t-SNE view. Use the archived coordinates for plots.

    Earlier scikit-learn versions used unscaled, randomized PCA initialisation.
    Initialising t-SNE explicitly avoids the later PC1 rescaling default.
    """
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    graph, rng = directed_graph()
    features = rng.standard_normal((10000, len(graph))).T
    state = np.random.RandomState(42)
    initial = (
        PCA(n_components=2, svd_solver="randomized", random_state=state)
        .fit_transform(features)
        .astype(np.float32)
    )
    pos = TSNE(
        n_components=2, perplexity=15, learning_rate=500, init=initial, random_state=state
    ).fit_transform(features)
    return (pos - pos.min(axis=0)) / (np.ptp(pos, axis=0) + 1e-12)


def utility(graph, per_start, length, walk_seed):
    """Accumulate the original W @ Q without storing the two dense matrices.

    The first action indexes the W row. Each state visited at least once
    contributes one binary Q entry. Dead ends that yield no action are skipped.
    """
    rng = random.Random(walk_seed)
    n = len(graph)
    successors = [list(graph.successors(i)) for i in range(n)]
    number = {edge: idx for idx, edge in enumerate(graph.edges)}
    # Build exactly the same binary membership rows and first-action indices.
    features = np.zeros((n * per_start, n), dtype=np.int8)
    first = np.empty(n * per_start, dtype=np.int32)
    count = 0
    for s, outgoing in enumerate(successors):
        if not outgoing:
            continue
        for _ in range(per_start):
            node = rng.choice(outgoing)
            first[count] = number[(s, node)]
            features[count, s] = features[count, node] = 1
            for _ in range(length - 2):
                neighbours = successors[node]
                if not neighbours:
                    break
                node = rng.choice(neighbours)
                features[count, node] = 1
            count += 1
    scores = np.zeros((len(number), n), dtype=np.int32)
    # Exact integer accumulation, one first action per episode.
    for k in range(len(number)):
        scores[k] = features[:count][first[:count] == k].sum(axis=0)
    return scores, count


def evaluate(graph, scores, dists, choices, cap=64):
    """Evaluate the same reachable pairs and Dijkstra fallback as the archive."""
    number = {edge: idx for idx, edge in enumerate(graph.edges)}
    best = {}
    for u in graph:
        outgoing = list(graph.successors(u))
        if not outgoing:
            continue
        rows = scores[[number[(u, v)] for v in outgoing]]
        for g in graph:
            col = rows[:, g]
            best[u, g] = [outgoing[k] for k in np.flatnonzero(col == col.max())]
    lengths, opt = [], []
    reachable = successful = fallback = 0
    for start in graph:
        for goal in graph:
            if start == goal or goal not in dists[start]:
                continue
            reachable += 1
            state = start
            steps = 0
            while steps < cap and (state, goal) in best:
                state = choices.choice(best[state, goal])
                steps += 1
                if state == goal:
                    break
            if state == goal:
                successful += 1
            elif goal in dists[state]:
                steps += dists[state][goal]
                fallback += 1
            else:
                continue
            lengths.append(steps)
            opt.append(dists[start][goal])
    return np.mean(lengths), np.mean(opt), reachable, successful, fallback


def run(panel, destination, n_graphs=10, tie_seed=0, count_length=8):
    """Rerun the ten graph sweeps with a reproducible tie stream.

    Length is the maximum number of *states*, including the starting state.
    In S1C the authors' plotting cell specifies eight. Set count_length=6
    to run the alternative described in the Supplementary caption.
    """
    if panel not in ("FigS1C", "FigS1D"):
        raise ValueError("Expected FigS1C or FigS1D.")
    if count_length < 2 or n_graphs < 1:
        raise ValueError("Use at least two states and one graph.")
    count_sweep = panel == "FigS1C"
    choices = random.Random(tie_seed)
    destination = Path(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "graph_seed",
                "walk_seed",
                "tie_stream_seed",
                "trajectories_per_node",
                "length_states",
                "trajectories_with_actions",
                "ecm",
                "dijkstra",
                "reachable",
                "success",
                "fallback",
                "excluded",
            ]
        )
        for index in range(n_graphs):
            seed = BASE_SEED + index
            graph, _ = directed_graph(seed)
            dists = dict(nx.all_pairs_shortest_path_length(graph))
            all_pairs = np.mean([d for row in dists.values() for d in row.values() if d])
            for value in TRAJECTORIES if count_sweep else LENGTHS:
                count, length = (value, count_length) if count_sweep else (1000, value)
                walk_seed = seed + value * 10007
                scores, retained = utility(graph, count, length, walk_seed)
                ecm, dij, n, success, fallback = evaluate(graph, scores, dists, choices)
                # The length sweep uses all reachable reference pairs. The
                # count sweep pools the surviving-pair references across x.
                writer.writerow(
                    [
                        seed,
                        walk_seed,
                        tie_seed,
                        count,
                        length,
                        retained,
                        ecm,
                        dij if count_sweep else all_pairs,
                        n,
                        success,
                        fallback,
                        n - success - fallback,
                    ]
                )
            stream.flush()
    return destination
