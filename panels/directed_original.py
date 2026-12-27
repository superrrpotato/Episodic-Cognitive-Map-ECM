"""Original Supplementary Figure S1C–D routines, with separate entry points.

Extracted from Directed Graph.ipynb (Aug 25/Sep 02), zero-based cells 8–9
and 13. The count panel uses the ten-graph sweep in cell 9. Cell 11 repeats
it. This preserves the dense W.dot(Q) calculation, Dijkstra fallback and
the global random.choice calls used to break action ties. The notebook did
not save that global random state. An optional seed makes new runs repeatable.
Use graph_panels.py to render the deposited numerical reruns.
"""
from pathlib import Path
import csv
import random

import networkx as nx
import numpy as np


NODES = 32
P_EDGE = 0.06
BASE_SEED = 16453


def _graph(rng):
    # The original call accepts NumPy Generator seeds in recent NetworkX.
    # Older versions require the equivalent ordered, non-self edge draws.
    try:
        return nx.gnp_random_graph(NODES, P_EDGE, directed=True, seed=rng)
    except ValueError:
        graph = nx.DiGraph()
        graph.add_nodes_from(range(NODES))
        graph.add_edges_from(
            (i, j) for i in range(NODES) for j in range(NODES) if i != j and rng.random() < P_EDGE
        )
        return graph


def sample_trajectories_from_each_node(G, edge_to_idx, per_start=50, length=8, seed=0):
    """
    For each node s in G, sample `per_start` random-walk trajectories that start at s.
    - If a dead end is reached (no successors), end the trajectory immediately.
    - Otherwise continue until `length` states are recorded.
    Returns: trajectories (list[list[int]]), actions (list[list[int]])
    """
    rng = random.Random(seed)
    nodes = list(G.nodes())
    trajectories, actions = [], []

    for s in nodes:
        for _ in range(per_start):
            cur = s
            traj = [cur]
            act_list = []
            for _ in range(length - 1):
                succs = list(G.successors(cur))
                if not succs:
                    # dead end: terminate immediately
                    break
                nxt = rng.choice(succs)
                act_list.append(edge_to_idx[(cur, nxt)])
                traj.append(nxt)
                cur = nxt
            trajectories.append(traj)
            actions.append(act_list)

    return trajectories, actions


def dijkstra_reachable(G, s, g):
    try:
        _ = nx.dijkstra_path_length(G, s, g, weight=None)
        return True
    except nx.NetworkXNoPath:
        return False


def heuristic_plan(G, U, edge_to_idx, start, goal, max_steps=64):
    """Plan from start to goal using precomputed utility U, with Dijkstra checks and fallback."""
    if start == goal:
        return [start], 1
    # Verify reachability first (Dijkstra)
    if not dijkstra_reachable(G, start, goal):
        return [], 0

    U_copy = np.array(U, copy=True)
    cur = start
    path = [cur]

    for _ in range(max_steps):
        succs = list(G.successors(cur))
        if not succs:
            break  # dead end

        # compute utilities for all available actions out of 'cur'
        utils = [U_copy[edge_to_idx[(cur, s)], goal] for s in succs]
        best = max(utils)
        candidates = [s for s, u in zip(succs, utils) if u == best]
        nxt = random.choice(candidates)

        path.append(nxt)
        if nxt == goal:
            return path, 1

        cur = nxt

    # Fallback: deterministic Dijkstra path from current to goal
    try:
        rest = nx.dijkstra_path(G, cur, goal, weight=None)[1:]
        path.extend(rest)
        return path, 0
    except nx.NetworkXNoPath:
        return [], 0


def _count_sweep(n_graphs):
    TRAJ_LEN = 8
    PER_START_LIST = (
        np.arange(10, 100, 10).tolist() + np.arange(100, 1001, 100).tolist()
    )  # number of trajectories per node

    # -------------------- Experiment --------------------
    heur_means_by_perstart = {ps: [] for ps in PER_START_LIST}
    dij_means_by_perstart = {ps: [] for ps in PER_START_LIST}

    for g_idx in range(n_graphs):
        rng = np.random.default_rng(BASE_SEED + g_idx)
        G = _graph(rng)
        edge_to_idx = {e: i for i, e in enumerate(G.edges())}
        N_ACTIONS = len(edge_to_idx)

        # Precompute reachable pairs and optimal lengths once per graph
        reachable_pairs = []
        for s in G.nodes():
            for g in G.nodes():
                if s == g:
                    continue
                try:
                    opt_len = nx.dijkstra_path_length(G, s, g, weight=None)
                    reachable_pairs.append((s, g, opt_len))
                except nx.NetworkXNoPath:
                    pass

        if not reachable_pairs:
            continue

        for ps in PER_START_LIST:
            trajs, acts = sample_trajectories_from_each_node(
                G, edge_to_idx, per_start=ps, length=TRAJ_LEN, seed=BASE_SEED + g_idx + ps * 10007
            )
            keep_idx = [i for i, a in enumerate(acts) if len(a) > 0]
            if not keep_idx:
                continue
            trajs = [trajs[i] for i in keep_idx]
            acts = [acts[i] for i in keep_idx]

            N_TRAJ = len(trajs)
            Q = np.zeros((N_TRAJ, NODES), dtype=np.float32)
            W = np.zeros((N_ACTIONS, N_TRAJ), dtype=np.float32)
            for i, traj in enumerate(trajs):
                Q[i, traj] = 1.0
                W[acts[i][0], i] = 1.0
            U = W.dot(Q)

            # Evaluate average path lengths
            heur_lengths, dij_lengths = [], []
            for (s, g, opt_len) in reachable_pairs:
                path, succ = heuristic_plan(G, U, edge_to_idx, s, g)
                if not path:
                    continue
                heur_lengths.append(len(path) - 1)
                dij_lengths.append(opt_len)

            if heur_lengths:
                heur_means_by_perstart[ps].append(np.mean(heur_lengths))
            dij_means_by_perstart[ps].append(np.mean(dij_lengths))

    # -------------------- Prepare arrays for plotting --------------------
    xs = np.array(PER_START_LIST, dtype=float)

    heur_mean, heur_std = [], []
    dij_mean_const, dij_std_const = [], []

    # compute per-ps stats for heuristic
    for ps in PER_START_LIST:
        hv = np.asarray(heur_means_by_perstart[ps], dtype=float)
        heur_mean.append(hv.mean() if hv.size else np.nan)
        heur_std.append(hv.std(ddof=1) if hv.size > 1 else 0.0)

    # compute Dijkstra stats once across graphs (ps-independent)
    # (take any ps where we appended, or collect per-graph means separately)
    dij_all = []
    for ps in PER_START_LIST:
        dv = np.asarray(dij_means_by_perstart[ps], dtype=float)
        if dv.size:
            dij_all.extend(dv)
    dij_all = np.asarray(dij_all, dtype=float)

    dij_mean_global = float(dij_all.mean()) if dij_all.size else np.nan
    dij_std_global = float(dij_all.std(ddof=1)) if dij_all.size > 1 else 0.0

    dij_mean_const = np.full_like(xs, dij_mean_global, dtype=float)
    dij_std_const = np.full_like(xs, dij_std_global, dtype=float)

    return list(zip(xs, heur_mean, heur_std, dij_mean_const, dij_std_const))


def _length_sweep(n_graphs):
    PER_START = 1000  # fixed training trajectories per node
    TRAJ_LEN_LIST = list(range(2, 21))  # number of states including the initial state
    heur_means_by_T = {L: [] for L in TRAJ_LEN_LIST}
    dij_means_by_T = {
        L: [] for L in TRAJ_LEN_LIST
    }  # will hold the same per-graph dij mean for every L

    for g_idx in range(n_graphs):
        # Build graph
        rng = np.random.default_rng(BASE_SEED + g_idx)
        G = _graph(rng)

        # Edge index mapping for this graph
        edge_to_idx = {e: i for i, e in enumerate(G.edges())}
        N_ACTIONS = len(edge_to_idx)

        # Precompute reachable pairs & optimal lengths once per graph
        reachable_pairs = []
        for s in G.nodes():
            for g in G.nodes():
                if s == g:
                    continue
                try:
                    opt_len = nx.dijkstra_path_length(G, s, g, weight=None)
                    reachable_pairs.append((s, g, opt_len))
                except nx.NetworkXNoPath:
                    pass
        if not reachable_pairs:
            continue

        # Dijkstra average (constant for this graph)
        dij_mean_this_graph = float(np.mean([opt for (_, _, opt) in reachable_pairs]))

        for L in TRAJ_LEN_LIST:
            # Sample training set with fixed per-node count and varying length L
            trajs, acts = sample_trajectories_from_each_node(
                G, edge_to_idx, per_start=PER_START, length=L, seed=BASE_SEED + g_idx + L * 10007
            )
            # Keep only effective (has at least one action)
            keep_idx = [i for i, a in enumerate(acts) if len(a) > 0]
            if not keep_idx:
                continue
            trajs = [trajs[i] for i in keep_idx]
            acts = [acts[i] for i in keep_idx]

            N_TRAJ = len(trajs)

            # Build Q, W, U (first-visit encoding as in your snippet)
            Q = np.zeros((N_TRAJ, NODES), dtype=np.float32)
            W = np.zeros((N_ACTIONS, N_TRAJ), dtype=np.float32)
            for i, traj in enumerate(trajs):
                Q[i, traj] = 1.0
                W[acts[i][0], i] = 1.0
            U = W.dot(Q)  # (N_ACTIONS, NODES)

            # Evaluate heuristic average steps on this graph
            heur_lengths = []
            for (s, g, opt_len) in reachable_pairs:
                path, succ = heuristic_plan(G, U, edge_to_idx, s, g)
                if not path:
                    continue
                heur_lengths.append(len(path) - 1)

            if heur_lengths:
                heur_means_by_T[L].append(float(np.mean(heur_lengths)))
                dij_means_by_T[L].append(
                    dij_mean_this_graph
                )  # same constant per graph, repeated per L

    # -------------------- Prepare arrays for plotting --------------------
    xs = np.array(TRAJ_LEN_LIST, dtype=float)

    heur_mean, heur_std = [], []
    dij_mean, dij_std = [], []

    for L in TRAJ_LEN_LIST:
        hv = np.asarray(heur_means_by_T[L], dtype=float)
        dv = np.asarray(dij_means_by_T[L], dtype=float)
        heur_mean.append(hv.mean() if hv.size else np.nan)
        heur_std.append(hv.std(ddof=1) if hv.size > 1 else 0.0)
        dij_mean.append(dv.mean() if dv.size else np.nan)
        dij_std.append(dv.std(ddof=1) if dv.size > 1 else 0.0)

    heur_mean = np.array(heur_mean)
    heur_std = np.array(heur_std)
    dij_mean = np.array(dij_mean)
    dij_std = np.array(dij_std)

    return list(zip(xs, heur_mean, heur_std, dij_mean, dij_std))


def run(panel, destination, tie_seed=None, n_graphs=10):
    """Run one original sweep and save aggregate statistics to a new CSV.

    With tie_seed=None the multi-graph loop consumes the current Python
    random stream, following the original notebook. With tie_seed=0 and
    n_graphs=10 this replicates the separately archived seeded reruns.
    """
    if panel not in ("FigS1C", "FigS1D"):
        raise ValueError("Expected FigS1C or FigS1D.")
    if n_graphs <= 0:
        raise ValueError("n_graphs must be positive.")
    count = panel == "FigS1C"
    if tie_seed is not None:
        previous = random.getstate()
        random.seed(tie_seed)
    try:
        values = _count_sweep(n_graphs) if count else _length_sweep(n_graphs)
    finally:
        if tie_seed is not None:
            random.setstate(previous)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "provenance",
                "n_graphs",
                "tie_seed",
                "trajectories_per_node" if count else "length_states",
                "ecm_mean",
                "ecm_sd",
                "dijkstra_mean",
                "dijkstra_sd",
            ]
        )
        for x, mu, sigma, dmu, dsigma in values:
            writer.writerow(
                ["original_code_rerun", n_graphs, tie_seed, int(x), mu, sigma, dmu, dsigma]
            )
    return path
