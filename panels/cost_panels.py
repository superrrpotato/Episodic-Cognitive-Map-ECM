"""Reproduce the manuscript's performance and algorithmic cost comparisons.

The simulation outcomes are fixed. Costs are calculated here so that updating
an accounting convention never modifies a trajectory, a score, or an error bar.
"""
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, PercentFormatter


# States, actions, evaluation rollouts per pair, horizontal axis, vertical axis
PANELS = {
    "Fig5C":  (100, 2, 1, "MACs", "steps"),
    "Fig6A":  (1000, 3, 1, "MACs", "steps"),
    "Fig6B":  (1000, 3, 1, "FLOPs", "steps"),
    "FigS2A": (1000, 3, 1, "MACs", "success"),
    "FigS2B": (1000, 3, 1, "FLOPs", "success"),
    "FigS3A": (1000, 3, 10, "MACs", "steps"),
    "FigS3B": (1000, 3, 10, "MACs", "rollout_sd"),
}
COLORS = {"ECM": "#27983c", "VI": "#cc69b0", "SR": "#999f19", "Q": "#2476b5"}
LEVELS = [10, 100, 1000, 10000, 100000, 1000000, 10000000]
LENGTH = 20
BRANCHING = 2


def costs(method, checkpoint, n_states, n_actions):
    """Return effective MACs and FLOPs for the manuscript's cost model.

    VI checkpoints count complete all-goal sweeps over a known sparse model.
    The other checkpoints count experience episodes. Storing an ECM episode
    does not require floating-point arithmetic. Its writes are charged only
    under the effective MAC convention.
    """
    if method == "VI":
        macs = checkpoint * n_states**2 * n_actions * BRANCHING
        return macs, 2 * macs
    if method == "ECM":
        return checkpoint * (LENGTH + 2), 0
    updates = checkpoint * LENGTH * n_states
    if method == "SR":
        return 2 * updates, 4 * updates
    if method == "Q":
        return 2 * updates, 5 * updates
    raise ValueError(f"Unknown algorithm {method}")


def _records(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _curves(panel, data):
    """Group independent graph runs at each checkpoint and record plot data."""
    n, a, rollouts, metric, outcome = PANELS[panel]
    within = outcome == "rollout_sd"
    filename = "rollout_means.csv" if within else f"paths_{n}_{rollouts}.csv"
    groups = defaultdict(list)
    for row in _records(data / filename):
        groups[(row["method"], int(row["checkpoint"]))].append(row)
    curves = defaultdict(list)
    source = []
    for (method, checkpoint), rows in sorted(groups.items()):
        if len(rows) != 10 or len({r["mdp_seed"] for r in rows}) != 10:
            raise ValueError(f"Expected ten different MDP seeds for {method} {checkpoint}")
        macs, flops = costs(method, checkpoint, n, a)
        details = dict(method=method, checkpoint=checkpoint,
                       checkpoint_unit="sweeps" if method == "VI" else "episodes",
                       states=n, actions=a, episode_length=LENGTH, rollouts_per_pair=rollouts,
                       MAC_equivalents=macs, FLOPs=flops)
        if within:
            # First calculate one SD per graph, then average the ten SDs.
            keys = [f"steps_rollout_{i:02d}" for i in range(1, 11)]
            values = np.array([[float(r[key]) for key in keys] for r in rows])
            if not np.all((0 <= values) & (values <= 100)):
                raise ValueError(f"Invalid rollout mean for {method} {checkpoint}")
            sds = values.std(axis=1, ddof=1)
            width = sds.mean()
            curves[method].append((checkpoint, macs, width))
            for row, sd in zip(rows, sds):
                source.append({**details, **row, "within_mdp_sd": sd,
                               "mean_within_mdp_sd": width, "lower": -width, "upper": width})
        else:
            values = np.array([float(r[outcome]) for r in rows])
            limit = 100 if outcome == "steps" else 1
            if not np.all((0 <= values) & (values <= limit)):
                raise ValueError(f"Invalid {outcome} for {method} {checkpoint}")
            mean, sd = values.mean(), values.std(ddof=1)
            curves[method].append((checkpoint, macs if metric == "MACs" else flops, mean, sd))
            for row in rows:
                source.append({**details, **row, outcome + "_mean": mean, outcome + "_sd": sd})
    return curves, source


def _area(episodes):
    """Marker area in square points on the same scale for all methods."""
    return 10 + 6 * np.clip(np.log10(np.asarray(episodes) / 10), 0, 6)


def _legends(ax, panel, success):
    handles = [
        Line2D([], [], color=color, marker="None" if method == "VI" else "o",
               linewidth=1.7, markersize=4, markerfacecolor="none", markeredgewidth=.7,
               label=method) for method, color in COLORS.items()
    ]
    loc = "upper left" if panel == "Fig5C" else ("lower right" if success else "lower left")
    ax.add_artist(ax.legend(handles=handles, loc=loc, fontsize=8.5, framealpha=.85,
                            borderpad=.35, labelspacing=.3, handlelength=1.8))
    levels = LEVELS[:5] + [500000] if panel == "Fig5C" else LEVELS
    labels = ["10", "100", "1k", "10k", "100k"]
    labels += ["500k"] if panel == "Fig5C" else ["1M", "10M"]
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=np.sqrt(_area(level)),
               markerfacecolor="none", markeredgecolor=".55", markeredgewidth=.7, label=label)
        for level, label in zip(levels, labels)
    ]
    ax.legend(handles=handles, loc="upper right", title="Episodes",
              bbox_to_anchor=(1, .90 if success else 1), title_fontsize=6.5,
              fontsize=6.5, framealpha=.85, borderpad=.3, handletextpad=.35,
              labelspacing=.15, ncol=2 if success else 1, columnspacing=.4, handlelength=1)


def _decades(x, pos):
    exponent = round(np.log10(x))
    return rf"$10^{{{exponent}}}$" if exponent % 2 else ""


def _comparison(panel, curves):
    _, _, _, metric, outcome = PANELS[panel]
    success = outcome == "success"
    limit = 1 if success else 100
    # Plot frames are measured in points for consistent physical dimensions.
    width = 246 if metric == "MACs" else 262
    height = 166
    fig = plt.figure(figsize=(width / 72, height / 72))

    def axes(left, frame_width, **kwargs):
        return fig.add_axes([left / width, 40.48 / height, frame_width / width,
                             116.586 / height], **kwargs)

    zero = None
    if metric == "FLOPs":
        zero = axes(71, 22.515)
        ax = axes(118.307, 132.439, sharey=zero)
        zero.set_xlim(-.5, .9)
        zero.set_xticks([0])
        zero.text(1.45, -.025, "…", transform=zero.transAxes,
                  ha="center", va="center", fontsize=15)
        zero.spines["right"].set_visible(False)
        zero.grid(True, axis="y", color=".72", alpha=.4, linewidth=.65)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
    else:
        ax = axes(76 if panel == "Fig5C" else 71, 157.038)

    levels = LEVELS[:5] + [500000] if panel == "Fig5C" else LEVELS
    for i, method in enumerate(reversed(COLORS)):
        color = COLORS[method]
        z = 2 + i * .5
        checkpoint, x, y, sd = np.array(curves[method]).T
        target = zero if method == "ECM" and zero is not None else ax
        if target is zero:
            # Zero has its own linear strip. All ECM checkpoints are at x = 0.
            target.plot(x, y, color=color, linewidth=1, alpha=.7, zorder=z)
            target.errorbar(x, y, yerr=sd, fmt="none", color=color, alpha=.25,
                            linewidth=.6, zorder=z - .05)
        else:
            target.fill_between(x, np.maximum(0, y - sd), np.minimum(limit, y + sd),
                                color=color, alpha=.2, linewidth=0)
            target.plot(x, y, color=color, linewidth=1.7, zorder=z)
        if method != "VI":
            mark = np.isin(checkpoint, levels)
            target.scatter(x[mark], y[mark], s=_area(checkpoint[mark]), marker="o",
                           facecolors="none", edgecolors=color, linewidths=.7, zorder=z + .1)

    ax.set_xscale("log")
    xmax = max(point[1] for series in curves.values() for point in series)
    ax.set_xlim(1e5 if metric == "FLOPs" else 150, 2 * xmax)
    ax.xaxis.set_major_locator(FixedLocator(10. ** np.arange(2, 14)))
    ax.xaxis.set_major_formatter(FuncFormatter(_decades))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color=".72", alpha=.40, linewidth=.65)
    ax.grid(True, which="minor", axis="x", color=".82", alpha=.22, linewidth=.45)
    for target in fig.axes:
        target.set_axisbelow(True)
        target.set_ylim(0, 1.025 if success else 100)
        target.set_yticks(np.linspace(0, limit, 6))
        target.tick_params(axis="both", which="major", labelsize=11, length=4, width=.8, pad=2)
        target.tick_params(axis="x", which="minor", length=2.2, width=.65)
        if success:
            target.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if panel == "Fig5C":
        ylabel = "Expected path length\nto goal, averaged over\nall start/goal pairs"
    elif success:
        ylabel = "Planning\nsuccess rate"
    else:
        ylabel = "Avg. expected length\nof planned paths"
    fig.axes[0].set_ylabel(ylabel, fontsize=11 if panel == "Fig5C" else 12, labelpad=3)
    ax.set_xlabel(metric, fontsize=12, labelpad=3)
    if metric == "MACs":
        _legends(ax, panel, success)
    return fig


def _rollout_plot(curves):
    """Show positive and negative copies of each SD around zero."""
    # The original slide replaces the y label with a larger two-line label.
    # Allow extra top margin while preserving the original plot dimensions.
    width, height = 353.3, 198
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([71.21 / width, 42.394 / height, 189.374 / width, 131.086 / height])
    handles = []
    for method in reversed(COLORS):
        color = COLORS[method]
        _, x, sd = np.array(curves[method]).T
        label = "Q-learning" if method == "Q" else method
        handles.append(Patch(facecolor=color, edgecolor=color, linewidth=0, alpha=.35, label=label))
        ax.fill_between(x, -sd, sd, color=color, alpha=.25, linewidth=0)
        # Both band edges are separate paths over the translucent fills.
        ax.plot(x, -sd, color=color, linewidth=.6, alpha=.8, zorder=2)
        ax.plot(x, sd, color=color, linewidth=.6, alpha=.8, zorder=2)
    ax.axhline(0, color=".2", linewidth=.9, zorder=5)
    ax.set_xscale("log")
    # Keep the manuscript limits when using the revised ECM cost convention.
    ax.set_xlim(118.52885897, 7.0868811546e10)
    limit = 1.2 * max(point[2] for series in curves.values() for point in series)
    ax.set_ylim(-limit, limit)
    ax.set_yticks(np.linspace(-.04, .04, 5))
    ax.xaxis.set_major_locator(FixedLocator(10. ** np.arange(4, 11, 2)))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)
    ax.grid(which="major", color="#b0b0b0", alpha=.25, linewidth=.6)
    ax.grid(which="minor", axis="x", color="#b0b0b0", alpha=.12, linewidth=.4)
    ax.set_xlabel("MACs", fontsize=12)
    ax.set_ylabel("Standard deviation of\nmean planned path length", fontsize=13, labelpad=3)
    ax.legend(handles=handles[::-1], loc="upper left", bbox_to_anchor=(1.03, 1),
              fontsize=9, frameon=False, borderaxespad=0)
    return fig


def render(panel, data, out):
    """Write a vector figure and the underlying numerical source table."""
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    curves, rows = _curves(panel, data)
    sizes = {"ECM": 19, "VI": 24, "SR": 19, "Q": 13}
    if panel == "Fig5C":
        sizes.update(ECM=15, SR=15, Q=15)
    elif panel in ("FigS3A", "FigS3B"):
        sizes["SR"] = 16
    if {key: len(series) for key, series in curves.items()} != sizes:
        raise ValueError(f"Missing or unexpected checkpoints for {panel}")
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "axes.linewidth": .8, "savefig.bbox": None}):
        fig = _rollout_plot(curves) if panel == "FigS3B" else _comparison(panel, curves)
        try:
            fig.savefig(out / f"{panel}.pdf", facecolor="white")
            fig.savefig(out / f"{panel}.png", dpi=300, facecolor="white")
        finally:
            plt.close(fig)
    with (out / f"{panel}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=[*PANELS, "all"])
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    for name in (PANELS if args.panel == "all" else [args.panel]):
        render(name, args.data, args.out)
