"""Reproduce the 12-node experiment in Figure 4.

Revised from the authors' Untitled4.ipynb, context.ipynb and Figure4.ipynb.
The experiment uses one-based labels internally. The renderer uses zero-based
array indices. All data are generated without reading any figure artwork.
"""
from pathlib import Path
import csv
import random

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


EDGES = [
    (1, 6),
    (1, 8),
    (2, 4),
    (2, 11),
    (2, 12),
    (2, 9),
    (3, 6),
    (3, 12),
    (4, 5),
    (6, 11),
    (7, 8),
    (7, 10),
    (8, 9),
]
STATES = np.arange(1, 13)
TASKS = {"G": (1, 2), "H": (1, 2), "J": (6, 2), "K": (6, 2)}
# Reference values are used only for tests. The policy never reads this table.
EXPECTED = {"G": [1, 8, 9, 2], "H": [1, 6, 11, 2], "J": [6, 11, 2], "K": [6, 3, 12, 2]}


def generate_episodes():
    """Run the original seed-1 exploration and reproduce the authored examples."""
    rng = random.Random(1)
    neighbours = {n: [] for n in range(1, 13)}
    for a, b in EDGES:
        neighbours[a].append(b)
        neighbours[b].append(a)
    episodes = []
    while len(episodes) < 20:
        walk = [rng.choice(list(neighbours))]
        while len(walk) < 4:
            options = [v for v in neighbours[walk[-1]] if v not in walk]
            if not options:
                break
            walk.append(rng.choice(options))
        if len(walk) == 4:
            episodes.append(walk)
    # The author swapped two walks and explicitly specified five episodes.
    episodes[8], episodes[11] = episodes[11], episodes[8]
    episodes[1] = [6, 11, 2, 9]
    episodes[0] = [11, 6, 3, 12]
    episodes[6] = [6, 11, 2, 12]
    episodes[12] = [4, 2, 11, 6]
    episodes[16] = [2, 9, 8, 7]
    return np.asarray(episodes, dtype=int)


def memory(data, letter):
    """Use the figure's context order and check every state against the bank."""
    if letter not in "BCEFGHJK":
        raise ValueError(f"No numerical panel 4{letter}")
    original = generate_episodes()
    # The original rainbow sweep has the purple block (B) before the red
    # block (A). The later notebook lists A before B. This is a row permutation.
    bank = np.concatenate((original[10:], original[:10]))
    with (Path(data) / "episode_bank.csv").open() as stream:
        saved = list(csv.reader(stream))[1:]
    np.testing.assert_array_equal(bank, np.array([row[:4] for row in saved], int))
    contexts = np.array([row[-1] for row in saved])
    assert contexts.tolist() == ["A"] * 10 + ["B"] * 10
    gate = np.ones(20, dtype=bool)
    if letter in "EFGH":
        gate = contexts == ("A" if letter in "EG" else "B")
    if letter == "K":
        gate = (bank != 11).all(axis=1)
    features = (bank[gate, :, None] == STATES).any(axis=1).astype(int)
    return bank, gate, features


def plan(features, start, goal):
    """Compute each WTA decision. Each action uses its destination embedding."""
    actions = [(u, v) for a, b in EDGES for u, v in ((a, b), (b, a))]
    # W[action] is the column of the state embedding at the resulting node.
    W = features[:, [v - 1 for _, v in actions]].T
    utilities = W @ features[:, goal - 1]
    route = [start]
    choices = []
    for step in range(1, len(STATES) + 1):
        state = route[-1]
        if state == goal:
            return route, choices
        allowed = [i for i, (src, _) in enumerate(actions) if src == state]
        chosen = allowed[int(np.argmax(utilities[allowed]))]
        for i in allowed:
            choices.append(
                (step, state, goal, i + 1, actions[i][1], int(utilities[i]), int(i == chosen))
            )
        route.append(actions[chosen][1])
    raise RuntimeError("The goal was not reached within the 12-node example.")


def project(features):
    """Historical sklearn PCA convention, with the largest score positive."""
    x = features.T.astype(float)
    U, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    scores = U[:, :3] * s[:3]
    strongest = np.argmax(abs(scores), axis=0)
    scores *= np.sign(scores[strongest, np.arange(3)])
    return scores / np.linalg.norm(scores, axis=1, keepdims=True)


def view_features(bank, features, letter):
    if letter == "B":
        # The eighth sequential draw reproduces the saved random-feature view.
        return np.random.RandomState(0).randn(8, 20, 12)[7]
    if letter == "C":
        return (generate_episodes()[:, :, None] == STATES).any(axis=1).astype(int)
    return features


def _write(path, columns, rows):
    with path.open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(columns)
        table.writerows(rows)


def render(panel, data, out):
    """Export the plot, source data, node coordinates and decisions."""
    letter = panel[-1]
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    bank, gate, features = memory(data, letter)
    route = []
    if letter in TASKS:
        route, votes = plan(features, *TASKS[letter])
        assert route == EXPECTED[letter], (panel, route)
        _write(
            out / (panel + "_decisions.csv"),
            ["step", "current", "goal", "action", "destination", "votes", "chosen"],
            votes,
        )
    projection_input = view_features(bank, features, letter)
    xyz = project(projection_input)
    _write(
        out / (panel + ".csv"),
        ["episode", "context", "included", "state_1", "state_2", "state_3", "state_4"],
        [(i + 1, "AB"[i // 10], int(gate[i]), *ep) for i, ep in enumerate(bank)],
    )
    _write(out / (panel + "_features.csv"), [f"node_{n}" for n in STATES], projection_input)
    edges = [(u - 1, v - 1) for u, v in EDGES]
    with mpl.rc_context(
        {
            "pdf.fonttype": 42,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.linewidth": 0.8,
            "savefig.bbox": None,
        }
    ):
        if letter in "BC":
            fig, ax = draw_episodes(xyz, edges, generate_episodes() - 1)
        else:
            fig, ax = draw_context(letter, xyz.copy(), edges)
        # Reproduce the original scientific plot without the presentation overlays.
        try:
            signs = _ctx_camera.get(letter, (45, (1, 1, 1)))[1]
            _write(
                out / (panel + "_nodes.csv"),
                ["node", "x", "y", "z", "shown", "path_step", "azimuth_deg", "elevation_deg"],
                [
                    (
                        i,
                        *point,
                        int(letter != "K" or i != 11),
                        route.index(i) if i in route else "",
                        ax.azim,
                        ax.elev,
                    )
                    for i, point in enumerate(xyz * signs, 1)
                ],
            )
            fig.savefig(out / (panel + ".png"), dpi=160, bbox_inches="tight", pad_inches=0.1)
            fig.savefig(out / (panel + ".pdf"), bbox_inches="tight", pad_inches=0.1)
        finally:
            plt.close(fig)


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


def _view_vector(ax):
    elev = float(np.deg2rad(np.asarray(ax.elev).item()))
    azim = float(np.deg2rad(np.asarray(ax.azim).item()))
    return np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)], dtype=float
    )


def _slerp(p, q, t):
    p = _unit(p)
    q = _unit(q)
    dot = np.clip(np.dot(p, q), -1.0, 1.0)
    omg = np.arccos(dot)
    if omg < 1e-9:
        return _unit((1 - t) * p + t * q)
    so = np.sin(omg)
    return (np.sin((1 - t) * omg) / so) * p + (np.sin(t * omg) / so) * q


def _great_circle_points(p, q, r=1.0, n=160, lift=1.002):
    ts = np.linspace(0, 1, n)
    pts = np.stack([_slerp(p, q, t) for t in ts], axis=0)
    return (r * lift) * pts


def _spherical_bezier_points(p, c, q, r=1.0, n=160, lift=1.003):
    ts = np.linspace(0, 1, n)
    out = []
    for t in ts:
        a = _slerp(p, c, t)
        b = _slerp(c, q, t)
        x = _slerp(a, b, t)
        out.append(_unit(x))
    return (r * lift) * np.vstack(out)


def _segment_front_back(pts, vdir, iters=12):
    pts = np.asarray(pts, float).reshape(-1, 3)
    vdir = np.asarray(vdir, float).reshape(3,)
    u = pts / (np.linalg.norm(pts, axis=1, keepdims=True) + 1e-12)
    s = u @ vdir
    s[np.abs(s) < 1e-12] = 1e-12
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
                if (np.dot(m, vdir) >= 0) == cur_front:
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


def _cover_with_gray(base_color, gray_level=0.6, alpha=0.45):
    """Return color as if a gray (gray_level) layer with opacity alpha is placed over base_color."""
    r, g, b, a = mcolors.to_rgba(base_color)
    gl = float(gray_level)
    r2 = alpha * gl + (1 - alpha) * r
    g2 = alpha * gl + (1 - alpha) * g
    b2 = alpha * gl + (1 - alpha) * b
    a2 = 1 - (1 - a) * (1 - alpha)  # standard "over" alpha
    return (r2, g2, b2, a2)


def draw_episodes(xyz, edges, episodes):
    """The original spherical Bézier plot from Untitled4.ipynb, cell 22."""
    r, sphere_cmap = 1.0, "viridis"
    episode_cmap = "rainbow"
    ep_lw_front, ep_lw_back, base_offset_amp, n_curve = 2.2, 1.6, 0.18, 192
    edge_front_color, edge_back_gray = (0, 0, 0, 1.0), (0.45, 0.45, 0.45, 0.55)
    overlay_gray_alpha, overlay_gray_level = 0.45, 0.60
    azim, elev = 45, 20
    pos = dict(enumerate(xyz))
    # figure & sphere
    fig = plt.figure(figsize=(10, 8), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    if (elev is not None) or (azim is not None):
        ax.view_init(
            elev=(ax.elev if elev is None else elev), azim=(ax.azim if azim is None else azim)
        )

    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 40)
    xs = 0.96 * r * np.outer(np.cos(u), np.sin(v))
    ys = 0.96 * r * np.outer(np.sin(u), np.sin(v))
    zs = 0.96 * r * np.outer(np.ones_like(u), np.cos(v))
    norm = plt.Normalize(zs.min(), zs.max())
    facecols = plt.get_cmap(sphere_cmap)(norm(zs))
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
        alpha=0.01,
        shade=False,
        zorder=0,
    )

    # base edges (geodesics)
    vdir = _view_vector(ax)
    eps_front = 0.01 * r
    eps_back = 0.01 * r
    for (u_, v_) in edges:
        gc = _great_circle_points(pos[u_], pos[v_], r=r, n=160, lift=1.002)
        for seg, is_front in _segment_front_back(gc, vdir):
            if len(seg) < 2:
                continue
            if is_front:
                seg2 = seg + eps_front * vdir
                ax.plot(
                    seg2[:, 0],
                    seg2[:, 1],
                    seg2[:, 2],
                    color=edge_front_color,
                    lw=2.5,
                    zorder=3,
                    solid_capstyle="round",
                )
            else:
                seg2 = seg - eps_back * vdir
                ax.plot(
                    seg2[:, 0],
                    seg2[:, 1],
                    seg2[:, 2],
                    color=edge_back_gray,
                    lw=2.5,
                    zorder=1,
                    solid_capstyle="round",
                )

    # nodes (front/back split; back nudged away)
    front_nodes, back_nodes = [], []
    for i, p in pos.items():
        (front_nodes if np.dot(_unit(p), vdir) >= 0 else back_nodes).append(i)

    for i in back_nodes:
        p = np.asarray(pos[i])
        p2 = p - eps_back * vdir
        ax.scatter(
            *p2,
            s=800,
            marker="o",
            facecolors=(0.7, 0.7, 0.7, 0.25),
            edgecolors=(0.3, 0.3, 0.3, 0.5),
            linewidths=1.4,
            depthshade=False,
            zorder=2,
        )
    for i in front_nodes:
        p = np.asarray(pos[i])
        ax.scatter(
            *p,
            s=800,
            marker="o",
            facecolors="white",
            edgecolors="black",
            linewidths=2.0,
            depthshade=False,
            zorder=5,
        )

    # episodes (colored spherical curves with overlap offsets)
    cmap = plt.get_cmap(episode_cmap)
    colors = cmap(np.linspace(0, 1, max(1, len(episodes))))
    edge_use_counter = {tuple(sorted(e)): 0 for e in edges}

    for idx, ep in enumerate(episodes, start=1):
        color = colors[(idx - 1) % len(colors)]
        back_color = _cover_with_gray(
            color, gray_level=overlay_gray_level, alpha=overlay_gray_alpha
        )

        for u_, v_ in zip(ep[:-1], ep[1:]):
            e = tuple(sorted((u_, v_)))
            k = edge_use_counter.get(e, 0)
            sign = -1 if (k % 2) else +1
            amp = base_offset_amp * (1 + k // 2)

            p = _unit(pos[u_])
            q = _unit(pos[v_])
            nrm = _unit(np.cross(p, q))
            mid = _unit(p + q) if np.linalg.norm(p + q) > 1e-9 else _unit(p + 1e-3 * nrm)
            c = _unit(mid + sign * amp * nrm) * r

            curve = _spherical_bezier_points(p, c, q, r=r, n=n_curve, lift=1.004)

            for seg, is_front in _segment_front_back(curve, vdir):
                if len(seg) < 2:
                    continue
                if is_front:
                    seg2 = seg + eps_front * vdir
                    ax.plot(
                        seg2[:, 0],
                        seg2[:, 1],
                        seg2[:, 2],
                        color=color,
                        lw=ep_lw_front,
                        zorder=6,
                        solid_capstyle="round",
                    )
                else:
                    seg2 = seg - eps_back * vdir
                    ax.plot(
                        seg2[:, 0],
                        seg2[:, 1],
                        seg2[:, 2],
                        color=back_color,
                        lw=ep_lw_back,
                        zorder=2,
                        solid_capstyle="round",
                    )

            edge_use_counter[e] = k + 1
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

    return fig, ax


# Historical camera and PCA sign choices from the context views.
_ctx_camera = {
    "E": (225, (-1, -1, 1)),
    "F": (225, (-1, -1, 1)),
    "G": (45, (1, 1, 1)),
    "H": (45, (1, 1, 1)),
    "J": (45, (1, 1, 1)),
    "K": (225, (1, 1, -1)),
}


def _ctx_arc(a, b):
    """128 samples on the shorter great-circle arc of the two unit vectors."""
    a, b = [v / (np.linalg.norm(v) + 1e-12) for v in (a, b)]
    omega = np.arccos(np.clip(a @ b, -1.0, 1.0))
    if not 1e-6 <= omega <= np.pi - 1e-6:
        raise ValueError("This figure has no degenerate or antipodal edges.")
    t = np.linspace(0, 1, 128)[:, None]
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / (np.sin(omega) + 1e-12)


def _ctx_segments(points, view):
    """Split at the silhouette, following the original bisection convention."""
    front = points @ view >= 0
    start = points[0]
    offset = 1
    for i in np.flatnonzero(front[1:] != front[:-1]) + 1:
        low, high = 0.0, 1.0
        for _ in range(12):
            mid = (low + high) / 2
            point = (1 - mid) * points[i - 1] + mid * points[i]
            if (point @ view >= 0) == front[i - 1]:
                low = mid
            else:
                high = mid
        crossing = (1 - high) * points[i - 1] + high * points[i]
        yield np.vstack((start, points[offset:i], crossing)), front[i - 1]
        start, offset = crossing, i
    yield np.vstack((start, points[offset:])), front[-1]


def draw_context(letter, xyz, edges):
    """Draw a base view from normalized PCA scores and zero-based edges.

    Orient each principal component so its largest absolute node score is
    positive before passing xyz. The camera and historical sign choices are
    applied here. The original slide supplied labels and arrows separately.
    """
    azimuth = _ctx_camera[letter][0]
    az, el = np.deg2rad([azimuth, 20.0])
    view = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    xyz = np.asarray(xyz, dtype=float) * _ctx_camera[letter][1]
    fig = plt.figure(figsize=(10, 8), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=20, azim=azimuth)

    u, v = np.linspace(0, 2 * np.pi, 80), np.linspace(0, np.pi, 40)
    x = 0.99 * np.outer(np.cos(u), np.sin(v))
    y = 0.99 * np.outer(np.sin(u), np.sin(v))
    z = 0.99 * np.outer(np.ones_like(u), np.cos(v))
    colors = plt.get_cmap("viridis")(plt.Normalize(z.min(), z.max())(z))
    ax.plot_surface(
        x,
        y,
        z,
        rstride=2,
        cstride=2,
        facecolors=colors,
        edgecolor=(0, 0, 0, 0.05),
        linewidth=0.3,
        antialiased=False,
        alpha=0.02,
        shade=False,
        zorder=0,
    )
    for a, b in edges:
        if letter == "K" and 10 in (a, b):
            continue
        for line, front in _ctx_segments(_ctx_arc(xyz[a], xyz[b]), view):
            color = "black" if front else (0.2, 0.2, 0.2, 0.4)
            ax.plot(*line.T, color=color, lw=2.5, zorder=4 if front else 1, solid_capstyle="round")

    front = xyz @ view >= 0
    for foreground in (False, True):
        for i in np.flatnonzero(front == foreground):
            if letter == "K" and i == 10:
                continue
            p = xyz[i] if foreground else xyz[i] - 0.01 * view
            ax.scatter(
                *p,
                s=800,
                marker="o",
                depthshade=False,
                facecolors="white" if foreground else (0.7, 0.7, 0.7, 0.25),
                edgecolors="black" if foreground else (0.3, 0.3, 0.3, 0.5),
                linewidths=2.0 if foreground else 1.4,
                zorder=5 if foreground else 2,
            )

    ax.set(xlabel="X", ylabel="Y", zlabel="Z")
    ax.set_box_aspect((1, 1, 1))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.pane.set_facecolor((1, 1, 1, 0.08))
    ax.grid(True)
    if letter in "EF":
        ax.set_axis_off()
    fig.tight_layout()
    return fig, ax
