"""Render one Fig. S5 topology or Fig. S6 graph-size panel from archived results."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np


NAMES = dict(
    zip(
        "ABCDEFGH",
        (
            "Erdős–Rényi",
            "Small-world",
            "Scale-free",
            "Communities",
            "2D lattice",
            "Random tree",
            "Grid maze",
            "Barbell + corridor",
        ),
    )
)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "savefig.bbox": None,
}


def _draw_graph(ax, examples, letter):
    """Reuse the study's illustration coordinates to avoid changes across layout versions."""
    with np.load(examples, allow_pickle=False) as archive:
        xy = archive[letter + "_xy"]
        edges = archive[letter + "_edges"]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(xy)))
    graph.add_edges_from(edges.tolist())
    pos = dict(enumerate(xy))
    thin = [(u, v) for u, v in graph.edges if graph.degree(u) >= 19 and graph.degree(v) >= 19]
    rest = [edge for edge in graph.edges if edge not in thin]
    if thin:
        nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=thin, width=0.15, edge_color="#888888")
    nx.draw_networkx_edges(graph, pos, ax=ax, edgelist=rest, width=0.5, edge_color="#555555")
    nx.draw_networkx_nodes(
        graph, pos, ax=ax, node_size=5, node_color="white", edgecolors="black", linewidths=0.4
    )
    ax.set_aspect("equal")
    ax.axis("off")


def _ratio(a, r):
    edges = np.r_[0.975, np.arange(1.025, 3.0251, 0.05)]
    h = 100 * np.histogram(np.clip(r, None, 3.0), edges)[0] / len(r)
    centers = (edges[:-1] + edges[1:]) / 2
    a.bar(centers, h, width=0.04, color="black", linewidth=0)
    if np.any(r > 1):
        # Exclude the optimal bin, retaining the percentage of all solved pairs.
        left, right = edges[1], edges[-1]
        accent = "tab:blue"
        a.add_patch(
            plt.Rectangle(
                (left, 0),
                right - left,
                5,
                fill=False,
                edgecolor=accent,
                lw=0.8,
                zorder=4,
                clip_on=False,
            )
        )
        zoom = a.inset_axes([0.245, 0.32, 0.72, 0.46])
        zoom.bar(centers[1:], h[1:], width=0.04, color="black", linewidth=0)
        zoom.set(xlim=(left, right), ylim=(0, 5))
        zoom.set_yticks([0, 2.5, 5], ["0", "2.5", "5"])
        zoom.set_xticks([1.5, 2, 2.5, 3], ["1.5", "2", "2.5", "≥3"])
        zoom.tick_params(labelsize=7.5, length=2, pad=1.5, color=accent)
        for i in np.flatnonzero(h[1:] > 5) + 1:
            zoom.annotate(
                f"{h[i]:.2f}%",
                xy=(centers[i], 4.65),
                xytext=(1.61, 4.65),
                va="center",
                fontsize=7.5,
                arrowprops=dict(arrowstyle="-", lw=0.6, shrinkB=2),
            )
        for spine in zoom.spines.values():
            spine.set_color(accent)
        a.annotate(
            "",
            xy=(0.24, 0.295),
            xycoords="axes fraction",
            xytext=(0.105, 0.05),
            textcoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>", color=accent, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8
            ),
        )
    a.set_ylim(0, 100)
    a.set_xlim(0.95, 3.05)
    a.set_yticks(range(0, 101, 20))
    a.set_xticks([1, 1.5, 2, 2.5, 3])
    a.set_xticklabels(["1", "1.5", "2", "2.5", "≥3"])
    a.text(
        0.97,
        0.97,
        f"{100 * (r == 1).mean():.0f}% optimal",
        transform=a.transAxes,
        ha="right",
        va="top",
        fontsize=9,
    )
    a.set_ylabel("% of pairs")


def _topology(fig, panel, data):
    letter = panel[-1]
    with np.load(data / (panel + ".npz"), allow_pickle=False) as run:
        factors, shortest, planned = run["factors"], run["shortest"], run["planned"]
    if shortest.shape != (5, 9900) or planned.shape != (len(factors), 5, 9900):
        raise ValueError(f"{panel} requires 5 graphs with all 9,900 ordered non-self pairs")
    # Average cost across graphs and pairs. A failed trial receives 101 steps.
    # Choose the smallest length multiplier when costs are tied.
    costs = np.where(planned < 0, 101, planned).mean(axis=(1, 2))
    best = min(range(len(costs)), key=lambda k: (costs[k], factors[k]))
    ecm = planned[best]
    if np.any(ecm < shortest):
        raise ValueError("The chosen source contains failures or paths below the shortest length")
    diameter = shortest.max(axis=1)
    rows = []
    for seed, (baseline, estimate) in enumerate(zip(shortest, ecm)):
        lengths, counts = np.unique(
            np.column_stack([baseline, estimate]), axis=0, return_counts=True
        )
        for (d, e), count in zip(lengths, counts):
            rows.append(
                dict(
                    topology=NAMES[letter],
                    seed=seed,
                    diameter=diameter[seed],
                    Lmax=factors[best] * diameter[seed],
                    shortest_steps=d,
                    ecm_steps=e,
                    ratio=int(e) / int(d),
                    ordered_pairs=count,
                )
            )

    def axes(x, y, width, height):
        return fig.add_axes([x / 9, y / 4.5, width / 9, height / 4.5])

    # The source contains two columns offset by 9.2 cm on an 18 cm canvas.
    dx = 0.2 if letter in "BDFH" else 0
    _draw_graph(
        axes(dx + 0.39, 1.26, 2.45, 2.45),
        data / "examples.npz"
        if (data / "examples.npz").exists()
        else Path(__file__).with_name("data") / "examples.npz",
        letter,
    )

    def label(y, text, **kwargs):
        fig.text((dx + 1.615) / 9, y / 4.5, text, ha="center", va="center", **kwargs)

    label(4.05, NAMES[letter], weight="bold")
    label(1.05, "Mean path length", fontsize=9)
    label(0.68, f"Dijkstra  {shortest.mean():.2f}", color="0.32", fontsize=9)
    delta = 100 * (ecm.mean() / shortest.mean() - 1)
    extra = f" (+{delta:.1f}%)" if delta else " (0%)"
    label(0.31, f"ECM  {ecm.mean():.2f}" + extra, color="tab:blue", fontsize=9)
    a = axes(dx + 4.35, 1.12, 4.18, 2.86)
    _ratio(a, (ecm / shortest).ravel())
    a.tick_params(labelsize=9, pad=2)
    a.set_ylabel("% of pairs", labelpad=2)
    a.set_xlabel("ECM / shortest path", labelpad=2)
    return rows


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _scaling(fig, panel, data):
    is_length = panel == "FigS6A"
    key = "pct_worse" if is_length else "success_pct"
    raw = _read_csv(data / "scaling_runs.csv")
    archived = data / "per_seed_stats.csv"
    # The original plot consumed means and sample SDs rounded to three decimal places.
    reference = (
        {(row["method"], int(row["N"])): row for row in _read_csv(archived)}
        if archived.exists()
        else {}
    )
    sizes = [10, 20, 50, 100, 200, 500, 1000]
    ax = fig.add_axes([0.28 if is_length else 0.25255, 0.21, 0.62745, 0.67])
    rows = []
    for method, color in [("cml", "tab:blue"), ("ecm", "tab:red")]:
        mean, sd = [], []
        for n in sizes:
            group = [r for r in raw if r["method"] == method and int(r["N"]) == n]
            if sorted(int(r["seed"]) for r in group) != list(range(10)):
                raise ValueError(f"Expected ten different graph seeds for {method}, N = {n}")
            values = [
                100 * (float(r["stretch_success"]) - 1)
                if is_length
                else 100 * float(r["success_rate"])
                for r in group
            ]
            stats = np.array([np.mean(values), np.std(values, ddof=1)])
            if reference:
                summary = reference[method, n]
                display = np.array([float(summary[key + suffix]) for suffix in ("_mean", "_sd")])
                np.testing.assert_allclose(stats, display, atol=0.000501, rtol=0)
            else:
                display = np.round(stats, 3)
            mean.append(display[0])
            sd.append(display[1])
            for record, value in zip(group, values):
                rows.append(
                    dict(
                        method=method.upper(),
                        N=n,
                        seed=record["seed"],
                        metric=key,
                        value_pct=value,
                        plotted_mean_pct=display[0],
                        plotted_sd_pct=display[1],
                    )
                )
        mean, sd = np.array(mean), np.array(sd)
        ax.plot(
            sizes, mean, "-o", ms=3.5, lw=1.5, color=color, label=method.upper(), clip_on=is_length
        )
        upper = mean + sd if is_length else np.minimum(mean + sd, 100)
        ax.fill_between(sizes, mean - sd, upper, color=color, alpha=0.25, linewidth=0)

    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel("Graph size (nodes)")
    if is_length:
        ax.axhline(0, color="black", lw=1, ls="--", label="Dijkstra")
        ax.set_ylabel("Avg. path length\n(% worse than Dijkstra)")
        ax.legend(loc="upper left", frameon=False)
    else:
        ax.set_ylim(80, 100)
        ax.set_yticks(range(80, 101, 5))
        ax.set_ylabel("Success rate (%)")
    ax.text(
        -0.42 if is_length else -0.30,
        1.08,
        panel[-1],
        weight="bold",
        transform=ax.transAxes,
        va="bottom",
        ha="left",
    )
    return rows


def render(panel, data, out):
    """Write a PDF, PNG and CSV table for one panel given a data folder and output folder."""
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if panel in {"FigS5" + letter for letter in NAMES}:
        plot, height = _topology, 4.5
    elif panel in {"FigS6A", "FigS6B"}:
        plot, height = _scaling, 6.84
    else:
        raise ValueError(f"Unknown panel {panel!r}")
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(9 / 2.54, height / 2.54))
        try:
            rows = plot(fig, panel, data)
            fig.savefig(out / f"{panel}.pdf", facecolor="white", metadata={"Title": panel})
            fig.savefig(out / f"{panel}.png", dpi=300, facecolor="white")
        finally:
            plt.close(fig)
    with (out / f"{panel}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


PANELS = ["FigS5" + letter for letter in NAMES] + ["FigS6A", "FigS6B"]

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=PANELS + ["all"])
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    for name in PANELS if args.panel == "all" else [args.panel]:
        render(name, args.data, args.out)
