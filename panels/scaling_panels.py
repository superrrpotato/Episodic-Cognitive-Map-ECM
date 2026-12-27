"""Recalculate the conditional crossing times and the pointwise bootstrap bands."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

SIZES = (100, 200, 500, 1000, 2000, 5000, 10000)


def first_crossings(data, n):
    d = pd.read_csv(data / f'curve_{n}.csv')
    d = d[d.episodes <= 5*n*n].sort_values(['seed', 'episodes'])
    assert not d.duplicated(['episodes', 'seed']).any()
    # Recover integer sums over the 1,000 pairs before testing the inequality.
    reach = np.rint(1000*d.cost)*10 <= 11*np.rint(1000*d.optimum)
    seeds = sorted(d.seed.unique())
    assert len(seeds) == 10
    return d[reach].groupby('seed').first().episodes.reindex(seeds)


def summarize(data, curves=None):
    rng = np.random.default_rng(597)
    ref = pd.read_csv(data / 'per_graph.csv')
    rows = []
    # The original analysis advanced the same RNG across three rules per size.
    # Preserve the sequence to reproduce the exact square-root quantiles.
    for n in SIZES:
        for rule in ('Fixed (27)', 'Square root', 'Diameter'):
            ref_rows = ref[(ref.N == n) & (ref.rule == rule)].sort_values('seed')
            times = ref_rows.episodes.values
            if rule == 'Square root':
                assert (ref_rows.L == int(np.ceil(np.sqrt(n)))).all()
                actual = first_crossings(data if curves is None else curves, n)
                assert np.array_equal(actual.index, ref_rows.seed.values)
                if curves is None:
                    np.testing.assert_allclose(actual.values, times, equal_nan=True)
                times = actual.values
            a = np.sort(times[np.isfinite(times)])
            if not len(a):
                raise ValueError(f'No eligible graphs for N={n}, rule={rule}')
            samples = rng.choice(a, (10000, len(a))).mean(axis=1)
            lo, hi = np.percentile(samples, [2.5, 97.5])
            if rule == 'Square root':
                rows.append([n, int(np.ceil(np.sqrt(n))), len(a), a.mean(), lo, hi])
    table = pd.DataFrame(rows, columns=['N', 'L', 'hits', 'mean', 'lo', 'hi'])
    if curves is None:
        ref = pd.read_csv(data/'summary.csv')
        fields = ['N', 'hits', 'mean', 'lo', 'hi']
        np.testing.assert_allclose(table[fields].values, ref.loc[ref.rule == 'Square root', fields].values)
    return table


def render(panel, data, out):
    table = summarize(data)
    table.to_csv(out / (panel + '.csv'), index=False)
    n, m, lo, hi = table[['N', 'mean', 'lo', 'hi']].values.T
    fig, ax = plt.subplots(figsize=(7.1/2.54, 6.45/2.54))
    fig.subplots_adjust(left=.237, bottom=.18, right=.93, top=.943)
    ax.set_box_aspect(1)
    ax.set(xscale='log', yscale='log', xlim=(82, 12200), ylim=(1e3, 4e6),
           xlabel='Number of nodes', ylabel='Exploration episodes')
    ax.set_xticks([100, 1000, 10000])
    ax.xaxis.set_minor_locator(FixedLocator([200, 500, 2000, 5000]))
    ax.yaxis.set_major_locator(FixedLocator(10.**np.arange(3, 7)))
    ax.yaxis.set_minor_locator(NullLocator())
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(LogFormatterMathtext())
    for edge in ('top', 'right'):
        ax.spines[edge].set_visible(False)
    ax.grid(axis='y', color='.91', linewidth=.5)
    ax.set_axisbelow(True)
    ax.fill_between(n, lo, hi, color='tab:blue', alpha=.23, lw=0)
    ax.plot(n, m, marker='o', ms=4, c='tab:blue', lw=1.5)
    for ext in ('.pdf', '.png'):
        fig.savefig(out / (panel + ext), dpi=300, bbox_inches='tight', pad_inches=.05)
    plt.close(fig)
