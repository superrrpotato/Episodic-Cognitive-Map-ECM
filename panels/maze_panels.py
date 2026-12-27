"""Reproduce the continuous-maze panels of Supplementary Figure 7."""
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

PANELS = ("FigS7A", "FigS7B", "FigS7C")
WALKS = (1515, 8590, 8515, 5050, 1555)
PALETTE = ("#1F77B4", "#E69A06", "#229954", "#C92536", "#8a55ac")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.titlesize": 10,
    "legend.fontsize": 10,
    "savefig.bbox": None,
}


def _example(fig, panel, data):
    with np.load(data / "panels_AB.npz", allow_pickle=False) as archive:
        walls, selected = archive["walls"], archive["paths"]
        dots, responses = archive["centres"], archive["peaks"]
    if selected.shape != (5, 400, 2) or dots.shape != (1000, 2) or responses.shape != (1000,):
        raise ValueError("Check shapes of the archived walks and place cell data")
    red = selected[3]
    w, top = fig.get_size_inches() * 72

    def box(x, y, dx, dy):
        return [x / w, y / top, dx / w, dy / top]

    x, y, s = 30, 8, 176.0
    letter = panel[-1]
    title = "Five exploration trajectories" if letter == "A" else "Place-cell responses"
    ax = fig.add_axes(
        box(x, y, s, s), aspect="equal", xlim=(0, 5), ylim=(0, 5), xticks=[], yticks=[]
    )
    for line in walls:
        ax.plot(
            line[0::2], line[1::2], color="black", lw=2.15, solid_capstyle="projecting", zorder=8,
        )
    for sp in ax.spines.values():
        sp.set_linewidth(1.05)
        sp.set_zorder(10)
    fig.text(
        (x + s / 2) / w, (top - 10.5) / top, title, ha="center", va="center", fontsize=12,
    )
    fig.text(
        (x - 29) / w, (top - 10.5) / top, letter, va="center", ha="left", size=13, weight="bold",
    )

    if letter == "A":
        for j in [0, 1, 2, 4, 3]:
            ax.plot(*selected[j].T, color=PALETTE[j], lw=0.82, alpha=0.83)
        return [
            dict(walk_index=WALKS[j], step=step, x=x, y=y, color=PALETTE[j])
            for j, walk in enumerate(selected)
            for step, (x, y) in enumerate(walk)
        ]
    b = ax
    active = responses > 0
    order = np.argsort(responses)
    k = order[responses[order] > 0]
    b.scatter(*dots[~active].T, color="#999FA9", s=2.1, linewidths=0, zorder=1)
    b.scatter(
        *dots[k].T, c=responses[k], s=39, linewidths=0, cmap="Blues", vmin=0, vmax=1, zorder=2
    )
    b.plot(*red.T, color=PALETTE[3], lw=1.22, zorder=5)
    b.scatter(*red[0], s=42, edgecolors="white", linewidths=0.65, facecolors="black", zorder=7)
    cax = fig.add_axes(box(218, 22, 7, 146))
    cb = fig.colorbar(
        ScalarMappable(Normalize(vmin=0, vmax=1), cmap="Blues"), cax=cax, ticks=[0, 0.5, 1]
    )
    cb.set_ticklabels(["0", "0.5", "1"])
    cb.ax.tick_params(labelsize=10, length=2.5, width=0.7, pad=3)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Peak activation", rotation=270, fontsize=11, labelpad=10)

    return [
        dict(cell_index=i, x=x, y=y, peak_activation=responses[i], walk_index=WALKS[3])
        for i, (x, y) in enumerate(dots)
    ]


def _navigation(fig, data):
    # Display the paper maze followed by the first 19 generated mazes.
    NPAIR = 100
    H_CM = fig.get_figheight() * 2.54
    axs = fig.subplots(4, 5)
    R = []
    with np.load(data / "panel_C.npz", allow_pickle=False) as archive:
        for index in range(20):
            prefix = f"maze{index:02d}_"
            record = {
                key[len(prefix) :]: archive[key] for key in archive.files if key.startswith(prefix)
            }
            if not record or record["maze"] != index:
                raise ValueError(f"Missing maze {index+1}")
            record["shown"] = int(record["shown"])
            R.append(record)
    result = []
    for k, (ax, r) in enumerate(zip(np.atleast_1d(axs).flat, R)):
        F = np.array(r["field_logU"])
        lo = np.percentile(F, 2)
        ax.imshow(
            np.clip(F, lo, None),
            origin="lower",
            extent=[0, 5, 0, 5],
            cmap="Blues",
            interpolation="bilinear",
        )
        xy = np.array(r["arrows_xy"]).reshape(25, 25, 2)[::2, ::2].reshape(-1, 2)
        dr = np.array(r["arrows_dir"]).reshape(25, 25, 2)[::2, ::2].reshape(-1, 2)
        v = np.array(r["arrows_valid"], bool).reshape(25, 25)[::2, ::2].reshape(-1)
        ax.quiver(
            xy[v, 0],
            xy[v, 1],
            dr[v, 0],
            dr[v, 1],
            color="#4d4d4d",
            alpha=0.6,
            scale=16,
            width=0.006,
            headwidth=4,
            headlength=4,
        )
        ax.plot([0, 5, 5, 0, 0], [0, 0, 5, 5, 0], "k-", lw=1.2)
        for w in r["walls"]:
            ax.plot([w[0], w[2]], [w[1], w[3]], "k-", lw=1.8)
        sp = np.array(r["shown_opt_path"])
        h = np.array(r["shown_hist"])
        h = h[np.r_[True, np.any(np.diff(h, axis=0) != 0, axis=1)]]
        ax.plot(sp[:, 0], sp[:, 1], color="k", ls=(0, (2, 1.5)), lw=1.1)
        ax.plot(h[:, 0], h[:, 1], color="#e6550d", lw=1.6)
        i = r["shown"]
        ax.plot(*r["S"][i], "o", color="w", mec="k", ms=4.5, mew=0.8, zorder=5)
        ax.plot(*r["G"][i], "*", color="gold", mec="k", ms=9, mew=0.6, zorder=5)
        s = np.array(r["success"][:NPAIR], bool)
        pl = np.array(r["plen"][:NPAIR])
        opt = np.array(r["opt"][:NPAIR])
        for j in range(NPAIR):
            result.append(
                dict(
                    maze=k + 1,
                    pair_index=j,
                    displayed=int(j == i),
                    start_x=r["S"][j, 0],
                    start_y=r["S"][j, 1],
                    goal_x=r["G"][j, 0],
                    goal_y=r["G"][j, 1],
                    solved=int(s[j]),
                    ecm_distance_travelled=pl[j],
                    dijkstra_length=opt[j],
                )
            )
        name = f"Maze {k+1}"
        ax.set_title(
            f"{name}\n{pl[s].mean():.2f} ({opt[s].mean():.2f})"
            + ("" if s.all() else f", {100*s.mean():.0f}%"),
            pad=3,
            linespacing=1.1,
        )
        ax.set_xlim(0, 5)
        ax.set_ylim(0, 5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
    fig.legend(
        [
            Line2D([], [], color="#e6550d", lw=1.6),
            Line2D([], [], color="k", ls=(0, (2, 1.5)), lw=1.1),
        ],
        ["ECM", "Dijkstra for continuous environments"],
        ncol=2,
        loc="upper center",
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
        handlelength=2.2,
        columnspacing=1.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / H_CM), pad=0.2, w_pad=0.3, h_pad=0.4)

    width, height = fig.get_size_inches() * 72
    fig.text(1 / width, 1 - 13 / height, "C", size=13, weight="bold", va="center", ha="left")
    return result


def render(panel, data, out):
    """Write the selected figure as PDF and PNG and its numerical source table as CSV."""
    if panel not in PANELS:
        raise ValueError(f"Unknown panel {panel!r}")
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    style = dict(STYLE)
    if panel == "FigS7C":
        size = (18 / 2.54, 18.08 / 2.54)
    else:
        style.update(
            {
                "path.simplify": False,
                "axes.linewidth": 1,
                "lines.solid_joinstyle": "round",
                "lines.solid_capstyle": "round",
            }
        )
        size = ((231 if panel == "FigS7A" else 18 / 2.54 * 72 - 243) / 72, 208 / 72)
    with plt.rc_context(style):
        fig = plt.figure(figsize=size)
        try:
            rows = _navigation(fig, data) if panel == "FigS7C" else _example(fig, panel, data)
            fig.savefig(out / f"{panel}.pdf", metadata={"Title": panel}, facecolor="white", dpi=300)
            fig.savefig(out / f"{panel}.png", dpi=300, facecolor="white")
        finally:
            plt.close(fig)
    with (out / f"{panel}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=[*PANELS, "all"])
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    for name in PANELS if args.panel == "all" else [args.panel]:
        render(name, args.data, args.out)
