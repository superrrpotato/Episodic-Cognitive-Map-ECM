"""Draw Figure 3 from the manuscript graph layout and original trial data."""

import csv
from pathlib import Path
import shutil

import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np


def _graph(rows):
    fig = plt.figure(figsize=(163.275591 / 72,) * 2)
    ax = fig.add_axes((0, 0, 1, 1))
    pos = {}
    edges = []
    for row in rows:
        u, v = int(row['source']), int(row['target'])
        pos[u] = (float(row['source_x']), float(row['source_y']))
        pos[v] = (float(row['target_x']), float(row['target_y']))
        edges.append([pos[u], pos[v]])
    ax.scatter(*np.array(list(pos.values())).T, s=1.05, color='black', linewidths=0)
    ax.add_collection(LineCollection(edges, colors='0.18', linewidths=0.19, alpha=0.29))
    ax.set(xlim=(-1.04, 1.04), ylim=(-1.04, 1.04), aspect='equal')
    ax.axis('off')
    return fig


def _cost(panel, rows):
    fixed = panel == 'Fig3B'
    x = 'episodes' if fixed else 'pool_size'
    width, height = (157.662992, 116.333858) if fixed else (165.316535, 116.742047)
    fig, ax = plt.subplots(figsize=(width / 72, height / 72))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ref = next(r for r in rows if r['method'] == 'Dijkstra')
    center, sd = float(ref['mean_cost']), float(ref['sd'])
    ax.axhspan(center - sd, center + sd, fc='0.5', linewidth=0, alpha=0.14)
    ax.axhline(center, ls='--', lw=1.28, color='black')
    if fixed:
        ax.axvline(100000, color='black', ls=':', lw=1.4)
        ax.set(xlim=(-50000, 1050000), ylim=(8, 20), xlabel='Episodes generated')
        ax.set_xticks([100000, 500000, 1000000])
        ax.set_xticklabels([r'$10^5$', r'$5\times10^5$', r'$10^6$'])
        ax.set_yticks(np.arange(8, 21, 2))
    else:
        ax.set(xscale='log', xlim=(790, 129000), ylim=(7.5, 22.5),
               xlabel='Memory pool size')
        ax.set_yticks(np.arange(7.5, 23, 2.5))
    for label, color in [('ECM', 'tab:blue'), ('ECM with RSI', 'tab:green')]:
        observations = [r for r in rows if r['method'] == label]
        positions = [int(r[x]) for r in observations]
        costs = np.array([float(r['mean_cost']) for r in observations])
        spread = np.array([float(r['sd']) for r in observations])
        ax.fill_between(positions, costs - spread, costs + spread,
                        color=color, alpha=0.21, lw=0)
        ax.plot(positions, costs, color=color, label=label, lw=1.55,
                marker=None if fixed else 'o', ms=3.65, solid_capstyle='butt')
    ax.set_ylabel('Avg. navigation\ncost')
    ax.legend(loc='upper right', borderaxespad=0.45 if fixed else 0.38,
              labelspacing=0.43, handlelength=1.75, handletextpad=0.45)
    return fig


def _annotations(fig, panel, rows):
    """Retain the titles and callouts of the corresponding manuscript panel."""
    from matplotlib.patches import FancyArrow
    specs = {
        'Fig3A': ([.037, .542, .366, .400], .024, .98, .224,
                  'A 1000-node random graph'),
        'Fig3B': ([.587, .612, .309, .285], .477, .98, .735,
                  'Impact of RSI after the\nmemory pool fills'),
        'Fig3C': ([.349, .095, .324, .286], .245, .455, .51,
                  'Performance comparison\nacross memory pool sizes'),
    }
    pos, x, y, center, title = specs[panel]
    fig.set_size_inches(18/2.54, 14.4/2.54)
    fig.axes[0].set_position(pos)
    fig.text(x, y, panel[-1]+'.', fontsize=11, weight='bold', va='top')
    fig.text(center, y, title, ha='center', va='top', linespacing=1.1)
    if panel == 'Fig3B':
        baseline = next(float(r['mean_cost']) for r in rows if r['method']=='Dijkstra')
        x = .587 + .309*150/1100
        y = .612 + .285*(baseline-8)/12
        style = dict(length_includes_head=True, color='black', transform=fig.transFigure, lw=0)
        fig.add_artist(FancyArrow(.919, y, -.018, 0, width=.008, head_width=.018,
                                  head_length=.007, **style))
        fig.text(.924, y, 'Optimal', va='center')
        fig.add_artist(FancyArrow(x, .536, 0, .022, width=.0065, head_width=.016,
                                  head_length=.010, **style))
        fig.text(x, .525, 'Memory pool full', ha='center', va='top')


def render(panel, data, out):
    """Export a panel with its plotted coordinates. See NOTES.md for provenance."""
    if panel not in ('Fig3A', 'Fig3B', 'Fig3C'):
        raise ValueError(f'Unsupported panel {panel!r}')
    data, out = Path(data), Path(out)
    out.mkdir(exist_ok=True, parents=True)
    table = data / f'{panel}.csv'
    if table.resolve() != (out / table.name).resolve():
        shutil.copyfile(table, out / table.name)
    with table.open(newline='') as f:
        rows = list(csv.DictReader(f))
    with mpl.rc_context({'pdf.fonttype': 42, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 10, 'axes.linewidth': 0.8, 'axes.labelpad': 3,
                         'mathtext.fontset': 'custom', 'mathtext.rm': 'sans',
                         'mathtext.it': 'sans:italic', 'mathtext.bf': 'sans:bold'}):
        fig = _graph(rows) if panel == 'Fig3A' else _cost(panel, rows)
        _annotations(fig, panel, rows)
        try:
            opts = {'facecolor': 'white', 'bbox_inches': 'tight',
                    'pad_inches': 0 if panel == 'Fig3A' else 0.04}
            fig.savefig(out / f'{panel}.pdf', metadata={'Title': panel}, **opts)
            fig.savefig(out / f'{panel}.png', dpi=300, **opts)
        finally:
            plt.close(fig)
