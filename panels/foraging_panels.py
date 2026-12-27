"""Reflecting walks and greedy navigation on the 50 x 50 foraging grid."""
import numpy as np
import matplotlib.pyplot as plt

MOVES = np.array([(r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c])
GOALS = [(39, 16), (32, 39), (9, 32), (15, 9)]  # (row, column), radius 17
START = (24, 24)


def walks(rng, n):
    # Draw consecutive rows from one stream, as in the scalar training loop.
    draws = rng.integers(0, [50, 50] + [8] * 500, size=(n, 502))
    pos = draws[:, :2].copy()
    traces = np.empty((n, 501, 2), dtype=np.int16)
    traces[:, 0] = pos
    for step, indices in enumerate(draws[:, 2:].T, 1):
        pos = np.abs(pos + MOVES[indices])
        pos = np.minimum(pos, 98 - pos)
        traces[:, step] = pos
    return traces


def train(episodes=100000, seed=0, batch=2000):
    """Count each location at most once per episode for each active goal set."""
    rng = np.random.default_rng(seed)
    scores = np.zeros((2, 50, 50), dtype=np.int64)
    for begin in range(0, episodes, batch):
        path = walks(rng, min(batch, episodes - begin))
        seen = np.zeros((len(path), 50, 50), dtype=bool)
        seen[np.arange(len(path))[:, None], path[:, :, 0], path[:, :, 1]] = True
        for counts, goals in zip(scores, (GOALS, GOALS[:-1])):
            active = np.any([seen[:, r, c] for r, c in goals], axis=0)
            counts += seen[active].sum(axis=0)
    return scores


def find_path(start, goals, scores):
    path = [start]
    for _ in range(500):
        r, c = path[-1]
        if (r, c) in goals:
            return np.array(path)
        options = [(r+dr, c+dc) for dr, dc in MOVES
                   if 0 <= r+dr < 50 and 0 <= c+dc < 50 and (r+dr, c+dc) not in path]
        if not options:
            break
        path.append(max(options, key=lambda x: scores[x]))
    raise ValueError('No target reached on the reference grid')


def render(panel, data, out):
    fig, ax = plt.subplots(figsize=(3, 3))
    if panel == 'FigS4A':
        rows = []
        for i, path in enumerate(walks(np.random.default_rng(42), 5), 1):
            ax.plot(path[:, 1], path[:, 0], lw=1)
            rows.extend((i, j, r, c) for j, (r, c) in enumerate(path))
        fields = 'episode,step,row,column'
        ax.set(xlim=(-.5, 49.5), ylim=(49.5, -.5))
    else:
        first, second = np.load(data / 'cooccurrence.npz')['scores']
        if panel == 'FigS4D':
            im = ax.imshow(np.flipud(np.log(first)), origin='upper', interpolation='nearest')
            bar = fig.colorbar(im, ax=ax, shrink=.72, ticks=[im.norm.vmin, im.norm.vmax])
            bar.ax.set_yticklabels(['min', 'max'])
            bar.set_label('EM-based correlation (log scale)', size=8)
            fields = 'row,column,episode_count'
            rows = [(r, c, first[r, c]) for r, c in np.ndindex(first.shape)]
        else:
            leg1 = find_path(START, GOALS, first)
            assert tuple(leg1[-1]) == GOALS[-1]
            legs = [leg1]
            if panel == 'FigS4C':
                legs.append(find_path(GOALS[-1], GOALS[:-1], second))
            fields = 'leg,step,row,column'
            rows = []
            for i, path in enumerate(legs, 1):
                color = 'black' if i == len(legs) else '.7'
                points = np.column_stack((path[:, 1], 49-path[:, 0]))
                ax.plot(*points.T, color=color, lw=1.8)
                ax.annotate('', xy=points[-1], xytext=points[-4],
                            arrowprops=dict(color=color, arrowstyle='-|>', lw=1.6))
                rows.extend((i, j, r, c) for j, (r, c) in enumerate(path))
            ax.scatter([24], [25], s=60, color='.6' if len(legs) == 2 else 'k')
            r, c = zip(*GOALS)
            ax.scatter(c, 49-np.array(r), s=65, marker='x', color='k')
        # Place a flag at every target, including those on the score map.
        for g in GOALS:
            x, y = g[1], 49-g[0]
            color = '.58' if panel == 'FigS4C' and g == GOALS[-1] else 'k'
            ax.plot([x, x+1.6], [y, y-7], lw=1, color=color)
            for a in range(4):
                for b in range(3):
                    sx = x+1.6+1.15*a-.3*b
                    sy = y-7+1.1*b+.32*a
                    ax.fill([sx, sx+1.15, sx+.85, sx-.3],
                            [sy, sy+.32, sy+1.42, sy+1.1],
                            color=color if (a+b)%2 == 0 else 'white', ec=color, lw=.22)
        ax.set(xlim=(-.5, 49.5), ylim=(49.5, -.5))
    ax.set(xticks=[0, 20, 40], yticks=[0, 20, 40])
    ax.set_aspect('equal')
    np.savetxt(out / (panel + '.csv'), rows, delimiter=',', header=fields, fmt='%d', comments='')
    for ext in ('.pdf', '.png'):
        fig.savefig(out / (panel + ext), bbox_inches='tight', dpi=200)
    plt.close(fig)
