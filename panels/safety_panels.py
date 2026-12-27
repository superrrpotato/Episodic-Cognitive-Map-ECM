"""Figure 6C–D from the original observations for each of ten independent MDPs."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator, NullLocator
import numpy as np
import pandas as pd

BETAS = np.array([0, 100, 300, 1000, 3000, 10000, 30000, 100000, 200000,
                  300000, 500000, 750000, 1000000])
REMOVED = np.arange(1001) / 10
BLUE, ORANGE = "#1f77b4", "#ff7f0e"


def summarize(panel, data):
    """Report unweighted means and sample SDs across independently sampled MDPs."""
    if panel == "Fig6C":
        name, axis, grid = "modulation.csv", "beta", BETAS
        seeds = np.arange(60000, 60010)
        values = {"path_length": ("capped_length", 1.0),
                  "accident_percent": ("mean_path_accident", 100.0)}
    elif panel == "Fig6D":
        name, axis, grid = "removal.csv", "removed_percent", REMOVED
        seeds = np.arange(59700, 59710)
        values = {"path_length": ("mean_path_length", 1.0)}
    else:
        raise ValueError(f"Unknown panel {panel!r}")
    rows = pd.read_csv(Path(data) / name)
    summary = {axis: grid}
    for label, (column, factor) in values.items():
        wide = rows.pivot(index=axis, columns="seed", values=column).sort_index()
        np.testing.assert_array_equal(wide.columns.to_numpy(), seeds)
        np.testing.assert_allclose(wide.index.to_numpy(), grid, atol=1e-10, rtol=0)
        obs = wide.to_numpy() * factor
        if not np.isfinite(obs).all():
            raise ValueError(f"Missing observation in {column}")
        mean, sd = obs.mean(axis=1), obs.std(axis=1, ddof=1)
        summary.update({label + "_mean": mean, label + "_sd": sd,
                        label + "_lower": mean - sd, label + "_upper": mean + sd})
    return pd.DataFrame(summary)


def _safety(table):
    fig = plt.figure(figsize=(3.47, 2.15))
    # A separate position at beta = 0 precedes the logarithmic segment.
    ax = fig.add_axes([.223, .255, .475, .69])
    risk = ax.twinx()
    x = np.empty(len(BETAS))
    x[0] = -.677
    x[1:] = np.log10(table["beta"][1:]) - 2
    ax.set_xlim(-.89, 4.2)
    ax.set_xticks([x[0], 0, 1, 2, 3, 4])
    ax.set_xticklabels(["0"] + [rf"$10^{{{e}}}$" for e in range(2, 7)])
    ax.set_yticks([28, 30, 32])
    ax.set_ylim(26.333, 33.087)
    risk.set_yticks(np.arange(5) * .01)
    risk.set_ylim(0, .04015)
    risk.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d3d9df", lw=.4)
    for target, key, color, side, marker in [
        (ax, "path_length", BLUE, "left", "o"),
        (risk, "accident_percent", ORANGE, "right", "s"),
    ]:
        target.fill_between(x, table[key + "_lower"], table[key + "_upper"],
                            color=color, alpha=.14, linewidth=0)
        target.plot(x, table[key + "_mean"], color=color, lw=1.05, marker=marker,
                    markersize=2.5, markerfacecolor="white", markeredgewidth=.75)
        target.tick_params(axis="y", colors=color, labelsize=10, length=2.5, width=.6, pad=2)
        for spine in target.spines.values():
            spine.set_visible(False)
        target.spines[side].set_visible(True)
        target.spines[side].set_color(color)
        target.spines[side].set_linewidth(.75)
    # Draw the interrupted baseline between the zero and logarithmic scales.
    transform = ax.get_xaxis_transform()
    for left, right in [(-.89, -.465), (-.2, 4.2)]:
        ax.plot([left, right], [0, 0], color="black", lw=.65, transform=transform, clip_on=False)
    for bx in (-.465, -.2):
        ax.plot([bx - .032, bx + .032], [-.014, .014], color="black", lw=.65,
                transform=transform, clip_on=False)
    ax.tick_params(axis="x", labelsize=10, length=2.5, width=.6, pad=2)
    ax.set_xlabel("Safety modulation β", fontsize=10, labelpad=3)
    ax.set_ylabel("Avg. expected length\nof planned paths", fontsize=10, color=BLUE, labelpad=3)
    risk.set_ylabel("Mean path accident\nchance (%)", fontsize=10, color=ORANGE, labelpad=3)
    return fig


def _removal(table):
    fig = plt.figure(figsize=(2.65, 2.2))
    ax = fig.add_axes([.30, .325, .415, .525])
    x = table["removed_percent"]
    ax.fill_between(x, table["path_length_lower"], table["path_length_upper"],
                    color=BLUE, alpha=.23, linewidth=0)
    ax.plot(x, table["path_length_mean"], color=BLUE, lw=1.05)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.set_ylim(18, 21)
    ax.set_yticks([18, 19, 20, 21])
    ax.yaxis.set_minor_locator(MultipleLocator(.5))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#b0b0b0", linewidth=.4, alpha=.7)
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_linewidth(.75)
    ax.spines["bottom"].set_linewidth(.65)
    ax.tick_params(axis="both", which="major", labelsize=10, length=2.5, width=.6, pad=2)
    ax.tick_params(axis="y", which="minor", length=1.5, width=.35)
    ax.set_xlabel("EMs voting for the chosen\nfirst action removed (%)", fontsize=10, labelpad=3)
    ax.set_ylabel("Resulting expected\nlength of planned path", fontsize=10, labelpad=3)
    return fig


def render(panel, data, out):
    """Produce the graph and its numerical source table from the individual runs."""
    plot = {"Fig6C": _safety, "Fig6D": _removal}[panel]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    table = summarize(panel, data)
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "path.simplify": False, "savefig.bbox": None}):
        fig = plot({name: col.to_numpy() for name, col in table.items()})
        try:
            fig.savefig(out / f"{panel}.pdf", facecolor="white", bbox_inches="tight", pad_inches=.03)
            fig.savefig(out / f"{panel}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.03)
        finally:
            plt.close(fig)
    table.to_csv(out / f"{panel}.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("Fig6C", "Fig6D"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    render(args.panel, Path(__file__).resolve().parent / "data", args.out)
