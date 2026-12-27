"""Generate individual graph panels and write their numerical source tables."""
from pathlib import Path
import csv
import random

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


def _write_table(path, names, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(names)
        writer.writerows(records)


def _write_edges(path, graph, pos, attrs=None):
    """Both endpoints are recorded, so the CSV specifies layout and topology."""
    labels = ["x", "y", "z"][: len(pos[0])]
    names = ["source", "target"] + [f"source_{x}" for x in labels] + [f"target_{x}" for x in labels]
    attrs = attrs or {}
    _write_table(
        path,
        names + list(attrs),
        ([u, v, *pos[u], *pos[v], *(fn(u, v) for fn in attrs.values())] for u, v in graph.edges),
    )


def _view_vector(ax):
    elev = float(np.deg2rad(np.asarray(ax.elev).item()))
    azim = float(np.deg2rad(np.asarray(ax.azim).item()))
    return np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)], dtype=float
    )


def _great_circle_points(p, q, r=1.0, n=128, lift=1.002):
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    p = p / (np.linalg.norm(p) + 1e-12)
    q = q / (np.linalg.norm(q) + 1e-12)
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    omg = np.arccos(dot)
    if omg < 1e-6:
        pts = np.tile(p, (n, 1))
    elif np.pi - omg < 1e-6:
        axis = np.cross(p, [1, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(p, [0, 1, 0])
        axis /= np.linalg.norm(axis) + 1e-12
        ts = np.linspace(0, np.pi, n)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        I = np.eye(3)
        out = []
        for t in ts:
            ct, st = np.cos(t), np.sin(t)
            R = ct * I + st * K + (1 - ct) * np.outer(axis, axis)
            out.append(R @ p)
        pts = np.vstack(out)
    else:
        ts = np.linspace(0.0, 1.0, n)
        so = np.sin(omg)
        pts = (np.sin((1 - ts) * omg)[:, None] * p + np.sin(ts * omg)[:, None] * q) / (so + 1e-12)
    return (r * lift) * pts


def _segment_front_back(pts, vdir, iters=12):
    pts = np.asarray(pts, float).reshape(-1, 3)
    vdir = np.asarray(vdir, float).reshape(3,)
    u = pts / (np.linalg.norm(pts, axis=1, keepdims=True) + 1e-12)
    s = u @ vdir
    segs, cur_pts = [], [pts[0]]
    cur_front = s[0] >= 0
    for i in range(1, len(pts)):
        same = (s[i] >= 0) == cur_front
        if same:
            cur_pts.append(pts[i])
        else:
            a, b = pts[i - 1], pts[i]
            t0, t1 = 0.0, 1.0
            for _ in range(iters):
                t = 0.5 * (t0 + t1)
                m = a * (1 - t) + b * t
                m /= np.linalg.norm(m) + 1e-12
                val = np.dot(m, vdir)
                if (val >= 0) == cur_front:
                    t0 = t
                else:
                    t1 = t
            x = a * (1 - t1) + b * t1
            cur_pts.append(x)
            segs.append((np.vstack(cur_pts), cur_front))
            cur_pts = [x, pts[i]]
            cur_front = not cur_front
    segs.append((np.vstack(cur_pts), cur_front))
    return segs


def _sphere(graph, pos, csv_path):
    """Original geodesic drawing routine adapted from the October 2 notebook."""
    _write_edges(csv_path, graph, pos, {"provenance": lambda u, v: "same_graph_replot"})
    pos = dict(enumerate(pos))
    n = len(pos)
    r, sphere_alpha, sphere_cmap, line_alpha, azim, elev = 1.0, 0.02, "viridis", 1.0, 45, 20
    edge_source = graph
    # --- figure & sphere ---
    fig = plt.figure(figsize=(10, 8), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    if (elev is not None) or (azim is not None):
        ax.view_init(
            elev=(ax.elev if elev is None else elev), azim=(ax.azim if azim is None else azim)
        )

    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 40)
    xs = 0.99 * r * np.outer(np.cos(u), np.sin(v))
    ys = 0.99 * r * np.outer(np.sin(u), np.sin(v))
    zs = 0.99 * r * np.outer(np.ones_like(u), np.cos(v))
    norm = plt.Normalize(zs.min(), zs.max())
    facecols = mpl.colormaps.get_cmap(sphere_cmap)(norm(zs))
    ax.plot_surface(
        xs,
        ys,
        zs,
        rstride=2,
        cstride=2,
        facecolors=facecols,
        edgecolor=(0, 0, 0, 0.05),
        linewidth=0.3,
        antialiased=False,
        alpha=sphere_alpha,
        shade=False,
        zorder=0,
    )

    # --- EDGES: geodesics split front/back, with camera-direction nudge ---
    default_edge_rgba = (0, 0, 0, line_alpha)
    vdir = _view_vector(ax)

    eps_back = 0.01 * r  # tiny nudge away from camera

    for u_, v_ in edge_source.edges():
        col = default_edge_rgba
        arc = _great_circle_points(pos[u_], pos[v_], r=r, n=128, lift=1.00)
        for seg, is_front in _segment_front_back(arc, vdir):
            if len(seg) < 2:
                continue
            if is_front:
                seg2 = seg
                ax.plot(
                    seg2[:, 0],
                    seg2[:, 1],
                    seg2[:, 2],
                    color=col,
                    lw=2.5,
                    zorder=4,
                    solid_capstyle="round",
                )
            else:
                seg2 = seg
                ax.plot(
                    seg2[:, 0],
                    seg2[:, 1],
                    seg2[:, 2],
                    color=(0.2, 0.2, 0.2, 0.4),
                    lw=2.5,
                    zorder=1,
                    solid_capstyle="round",
                )

    # --- NODES: split back/front; push back nodes slightly away from camera ---
    front_nodes, back_nodes = [], []
    for i, p in pos.items():
        front_nodes.append(i) if np.dot(p / np.linalg.norm(p), vdir) >= 0 else back_nodes.append(i)

    for i in back_nodes:

        p = np.asarray(pos[i])
        p2 = p - eps_back * vdir
        ax.scatter(
            *p2,
            s=200,
            marker="o",
            facecolors=(0.7, 0.7, 0.7, 0.25),
            edgecolors=(0.3, 0.3, 0.3, 0.5),
            linewidths=1.4,
            depthshade=False,
            zorder=2,
        )

    for i in front_nodes:

        p = np.asarray(pos[i])  # no nudge needed; front edges are already nudged closer
        ax.scatter(
            *p,
            s=200,
            marker="o",
            facecolors="white",
            edgecolors="black",
            linewidths=2.0,
            depthshade=False,
            zorder=5,
        )

    # --- cosmetics ---
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.set_box_aspect([1, 1, 1])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.pane.set_facecolor((1, 1, 1, 0.08))
    ax.grid(True)
    plt.tight_layout()

    return fig


def _read_table(path):
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _directed(panel, data, csv_path):
    """Regenerate the directed graph and two highlighted shortest paths."""
    if __package__:
        from .directed_experiment import directed_graph
    else:
        from directed_experiment import directed_graph
    graph, _ = directed_graph()
    coords = _read_table(data / "directed_layout.csv")
    pos = {int(row["node"]): (float(row["x"]), float(row["y"])) for row in coords}
    if set(pos) != set(graph) or graph.number_of_edges() != 63:
        raise ValueError("The directed graph does not match the stored layout.")
    arrows = dict(connectionstyle="arc3,rad=0.15", arrowstyle="-|>", arrows=True)
    if panel == "FigS1A":
        _write_edges(csv_path, graph, pos)
        fig, ax = plt.subplots(figsize=(8, 8))
        nx.draw_networkx_nodes(
            graph, pos, node_color="white", edgecolors="black", node_size=800, linewidths=1.5, ax=ax
        )
        nx.draw_networkx_edges(
            graph, pos, edge_color="black", arrowsize=30, width=2, ax=ax, **arrows
        )
        ax.axis("off")
    else:
        # The mutually reachable pair selected with random.Random(2) in
        # cell 1 is pinned to guard against changes to SCC iteration order.
        sequences = [nx.shortest_path(graph, a, b) for a, b in [(3, 15), (15, 3)]]
        paths = [list(zip(seq, seq[1:])) for seq in sequences]

        def order(edges):
            return lambda u, v: edges.index((u, v)) + 1 if (u, v) in edges else ""

        _write_edges(
            csv_path, graph, pos, {"forward_step": order(paths[0]), "reverse_step": order(paths[1])}
        )
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        for ax, sequence, path in zip(axes, sequences, paths):
            rest = [e for e in graph.edges if e not in path]
            nx.draw_networkx_edges(
                graph, pos, edgelist=rest, arrowsize=25, width=1.5, edge_color=".7", ax=ax, **arrows
            )
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=path,
                arrowsize=28,
                width=3.5,
                edge_color="red",
                ax=ax,
                **arrows,
            )
            for nodes, fill, border, size, width, marker in [
                ([n for n in graph if n not in sequence], "white", "black", 600, 1.5, "o"),
                (sequence[1:-1], "white", "red", 650, 2, "o"),
                ([sequence[0]], "black", "black", 700, 1.5, "o"),
                ([sequence[-1]], "black", "black", 1300, 2, "*"),
            ]:
                nx.draw_networkx_nodes(
                    graph,
                    pos,
                    nodelist=nodes,
                    node_color=fill,
                    edgecolors=border,
                    node_size=size,
                    linewidths=width,
                    node_shape=marker,
                    ax=ax,
                )
            ax.axis("off")
    fig.tight_layout()
    return fig


def _methods(panel, data, csv_path):
    """Use the unshifted mean over all ordered pairs and the Methods settings."""
    import pandas as pd

    by_count = panel.endswith("C")
    df = pd.read_csv(data / (panel + "_methods.csv"))
    assert df.protocol.eq("methods").all()
    assert df.length.eq(16).all() if by_count else df.episodes.eq(10_000).all()
    np.testing.assert_allclose(df.graded_sigma, df.length / 4)
    np.testing.assert_allclose(df.dijkstra, 47280 / 9900, rtol=0, atol=1e-12)
    var = "episodes" if by_count else "length"
    metrics = ["ecm", "graded_ecm", "dijkstra"]
    groups = df.groupby(var)[metrics]
    assert df.groupby(var).size().eq(10).all()
    mean, sd = groups.mean(), groups.std(ddof=0)
    df = df.join(mean.add_suffix("_mean"), on=var).join(sd.add_suffix("_sd"), on=var)
    df.insert(0, "provenance", "methods_rerun")
    df.to_csv(csv_path, index=False)
    fig, ax = plt.subplots(figsize=(3, 2.5), dpi=300)
    for k, label, color in [("ecm", "ECM", "tab:red"), ("graded_ecm", "Graded ECM", "tab:green")]:
        y, err = mean[k].to_numpy(), sd[k].to_numpy()
        ax.plot(mean.index, y, color=color, label=label, lw=2)
        ax.fill_between(mean.index, y - err, y + err, color=color, alpha=0.35)
    ax.axhline(df.dijkstra.iloc[0], ls="--", color="tab:blue", lw=1.8, label="Dijkstra")
    if by_count:
        ax.set_ylim(4.4, 7.5)
        ax.set_xscale("log")
        ax.set_xlabel("Episodes generated")
        ax.set_yticks([5, 6, 7])
        ax.set_yticks([4.5, 5.5, 6.5, 7.5], minor=True)
    else:
        ax.set_ylim(4, 8.5)
        ax.set_xticks([5, 10, 15, 20, 25])
        ax.set_xlabel("Length of episodes")
    ax.set_ylabel("Avg. path length")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def _paired(panel, data, csv_path):
    """Evaluate the same successful pairs for both methods and report success separately."""
    import pandas as pd

    rows = pd.read_csv(data / (panel + "_paired.csv"))
    assert rows.tie_seed.eq(0).all()
    assert rows.groupby("x").graph_seed.nunique().eq(10).all()
    assert len(rows) == 190
    assert (rows.reachable == rows.reached + rows.fallback + rows.excluded).all()
    assert (rows.ecm_reached >= rows.dijkstra_reached).all()
    np.testing.assert_allclose(rows.reached_pct, 100 * rows.reached / rows.reachable)
    rows.to_csv(csv_path, index=False)
    groups = rows.groupby("x")[["ecm_reached", "dijkstra_reached", "reached_pct"]]
    mean, sd = groups.mean(), groups.std(ddof=1)
    mean["excess_pct"] = 100 * (mean.ecm_reached / mean.dijkstra_reached - 1)
    mean.join(sd.add_suffix("_sd")).to_csv(csv_path.with_name(panel + "_summary.csv"))
    with mpl.rc_context({"font.size": 20}):
        fig, ax = plt.subplots(figsize=(6, 4), dpi=140)
        for k, label, color, fmt in [
            ("ecm_reached", "ECM", "red", "-o"),
            ("dijkstra_reached", "Dijkstra", "blue", "-"),
        ]:
            y, err = mean[k].to_numpy(), sd[k].to_numpy()
            ax.plot(mean.index, y, fmt, color=color, label=label, lw=3)
            ax.fill_between(mean.index, y - err, y + err, color=color, alpha=0.3)
        if panel.endswith("C"):
            ax.set_xlabel("# Training trajectories per node")
            ax.set_xticks(np.arange(0, 1001, 200))
            ax.set_ylim(0, 16.09)
        else:
            ax.set_xlabel("Trajectory length")
            ax.set_xticks([2, 5, 10, 15, 20])
            ax.set_ylim(-0.6, 16.7)
        ax.set_yticks(np.arange(0, 16, 5))
        ax.set_ylabel("Average path length")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    return fig


def _save(fig, out, name, dpi):
    try:
        for ext in (".pdf", ".png"):
            fig.savefig(
                out / (name + ext), facecolor="white", dpi=dpi, bbox_inches="tight", pad_inches=0.1
            )
    finally:
        plt.close(fig)


PANELS = (
    "Fig2A",
    "Fig2B",
    "Fig2C",
    "Fig2D",
    "FigS1A",
    "FigS1B",
    "FigS1C",
    "FigS1D",
)


def render(panel, data, out):
    """Compute one numerical panel and export the plot and source table."""
    if panel not in PANELS:
        raise ValueError(f"Unsupported panel {panel!r}")
    data, out = Path(data), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    csv_path = out / f"{panel}.csv"
    with mpl.rc_context(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.8,
            "savefig.bbox": None,
        }
    ):
        if panel in ("FigS1A", "FigS1B"):
            fig = _directed(panel, data, csv_path)
        elif panel in ("Fig2A", "Fig2B"):
            if __package__:
                from .graph_experiment import projection
            else:
                from graph_experiment import projection
            graph, pos = projection(panel)
            fig = _sphere(graph, pos, csv_path)
        else:
            fig = (_paired if panel.startswith("FigS1") else _methods)(panel, data, csv_path)
        dpi = 160 if panel in ("Fig2A", "Fig2B") else 140 if panel in ("FigS1C", "FigS1D") else 300
        _save(fig, out, panel, dpi)
