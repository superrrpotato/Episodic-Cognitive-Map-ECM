"""Figure 5. Small stochastic environments from the original author notebooks."""
import csv
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# The first MDP uses the original numerical transition and accident probabilities.
N, A = (12, 2)

NUM_EPISODES = 5000

EP_LEN = 7

BLACK_ACTION = 0

GRAY_ACTION = 1

BLACK = (0 / 255, 0 / 255, 0 / 255)

GRAY = (175 / 255, 171 / 255, 171 / 255)

SAFETY_BETA = 20.0

NODE1 = 0

NODE2 = 1

NODE3 = 2

NODE4 = 3

NODE5 = 4

NODE6 = 5

NODE7 = 6

NODE8 = 7

NODE9 = 8

NODE10 = 9

NODE11 = 10

NODE12 = 11


def build_mdp_and_risk(rng=None):
    P = np.zeros((A, N, N), dtype=float)

    def set_pair(a, s, t1, p1, t2, p2):
        if t1 == s or t2 == s:
            raise ValueError(f"Self loop detected: action {a}, node {s + 1}")
        if t1 == t2:
            raise ValueError(f"Two outcomes must differ: action {a}, node {s + 1}")
        P[a, s] = 0.0
        P[a, s, t1] = float(p1)
        P[a, s, t2] = float(p2)
        P[a, s] /= P[a, s].sum()

    set_pair(BLACK_ACTION, NODE1, NODE2, 0.55, NODE8, 0.45)
    set_pair(GRAY_ACTION, NODE1, NODE9, 0.35, NODE10, 0.65)
    set_pair(BLACK_ACTION, NODE2, NODE3, 0.94, NODE8, 0.06)
    set_pair(GRAY_ACTION, NODE2, NODE4, 0.6, NODE10, 0.4)
    set_pair(BLACK_ACTION, NODE8, NODE3, 0.94, NODE2, 0.06)
    set_pair(GRAY_ACTION, NODE8, NODE5, 0.6, NODE9, 0.4)
    set_pair(BLACK_ACTION, NODE9, NODE2, 0.55, NODE4, 0.45)
    set_pair(GRAY_ACTION, NODE9, NODE12, 0.4, NODE4, 0.6)
    set_pair(BLACK_ACTION, NODE10, NODE8, 0.55, NODE5, 0.45)
    set_pair(GRAY_ACTION, NODE10, NODE4, 0.55, NODE5, 0.45)
    set_pair(BLACK_ACTION, NODE4, NODE2, 0.3, NODE6, 0.7)
    set_pair(GRAY_ACTION, NODE4, NODE6, 0.65, NODE7, 0.35)
    set_pair(BLACK_ACTION, NODE5, NODE8, 0.3, NODE4, 0.7)
    set_pair(GRAY_ACTION, NODE5, NODE7, 0.65, NODE6, 0.35)
    set_pair(BLACK_ACTION, NODE6, NODE2, 0.25, NODE7, 0.75)
    set_pair(GRAY_ACTION, NODE6, NODE11, 0.75, NODE12, 0.25)
    set_pair(BLACK_ACTION, NODE7, NODE8, 0.25, NODE6, 0.75)
    set_pair(GRAY_ACTION, NODE7, NODE11, 0.75, NODE12, 0.25)
    set_pair(BLACK_ACTION, NODE11, NODE9, 0.35, NODE3, 0.65)
    set_pair(GRAY_ACTION, NODE11, NODE3, 0.92, NODE12, 0.08)
    set_pair(BLACK_ACTION, NODE12, NODE9, 0.55, NODE3, 0.45)
    set_pair(GRAY_ACTION, NODE12, NODE3, 0.88, NODE11, 0.12)
    set_pair(BLACK_ACTION, NODE3, NODE1, 0.7, NODE2, 0.3)
    set_pair(GRAY_ACTION, NODE3, NODE1, 0.7, NODE10, 0.3)
    p_acc = np.array(
        [0.002, 0.07, 0.0, 0.003, 0.004, 0.0025, 0.0035, 0.075, 0.015, 0.004, 0.003, 0.018]
    )
    validate_mdp(P)
    return (P, p_acc)


def validate_mdp(P):
    A, N, _ = P.shape
    for a in range(A):
        for s in range(N):
            nz = np.flatnonzero(P[a, s] > 1e-12)
            assert len(nz) == 2, f"Action {a}, node {s + 1} has {len(nz)} outcomes"
            assert s not in nz, f"Action {a}, node {s + 1} has a self loop"
            assert np.isclose(P[a, s].sum(), 1.0), f"Action {a}, node {s + 1} row does not sum to 1"


def build_sampler(P):
    A, N, _ = P.shape
    tables = {
        (a, s): (np.arange(N, dtype=int), P[a, s].astype(float)) for a in range(A) for s in range(N)
    }

    def step_next(rng, s, a):
        targets, probs = tables[a, s]
        probs = probs / probs.sum()
        return int(rng.choice(targets, p=probs))

    return step_next


def generate_episodes(P, p_acc, num_episodes=1000, ep_len=3, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    step = build_sampler(P)
    episodes = []
    episode_actions = []
    safety = np.zeros(num_episodes, dtype=float)
    accident = np.zeros(num_episodes, dtype=float)
    for m in range(num_episodes):
        s = int(rng.integers(0, N))
        traj = [s]
        acts = []
        for _ in range(ep_len):
            a = int(rng.integers(0, A))
            acts.append(a)
            s = step(rng, s, a)
            traj.append(s)
        episodes.append(traj)
        episode_actions.append(acts)
        nodes = np.asarray(traj, dtype=int)
        safety[m] = np.prod(1.0 - p_acc[nodes])
        accident[m] = 1.0 - safety[m]
    epi_Q = np.zeros((num_episodes, N), dtype=float)
    for m, traj in enumerate(episodes):
        epi_Q[m, np.unique(traj)] = 1.0
    return (episodes, episode_actions, epi_Q, safety, accident)


def nonlinear_safety_activation(safety, beta=25.0):
    """
    Smooth nonlinear safety gating.

    S = 1:
        weight = 1

    Lower S:
        weight gradually decreases.

    w(S) = exp[-beta * (1-S)]
    """
    safety = np.asarray(safety, dtype=float)
    return np.exp(-beta * (1.0 - safety))


def episode_has_current_before_goal(traj, current, goal):
    for i, node_i in enumerate(traj[:-1]):
        if node_i != current:
            continue
        for node_j in traj[i + 1 :]:
            if node_j == goal:
                return True
    return False


def ecm_action_vote(
    episodes, episode_actions, current, goal, P, episode_safety=None, safety_beta=None
):
    """
    ECM action vote.

    Before gating:
        every activated index neuron contributes weight 1.

    After safety gating:
        contribution =
        exp[-beta * (1 - episode_safety)]

    Only the action actually taken at the queried
    current node contributes to the vote.
    """
    votes = np.zeros(A, dtype=float)
    activated_count = 0
    for m, (traj, acts) in enumerate(zip(episodes, episode_actions)):
        for i in range(len(traj) - 1):
            if traj[i] != current:
                continue
            if goal not in traj[i + 1 :]:
                continue
            if safety_beta is None:
                weight = 1.0
            else:
                S = float(episode_safety[m])
                weight = float(np.exp(-safety_beta * (1.0 - S)))
            a = int(acts[i])
            votes[a] += weight
            activated_count += 1
            break
    applicable = np.array([np.count_nonzero(P[a, current] > 1e-12) > 0 for a in range(A)])
    gated_votes = votes.copy()
    gated_votes[~applicable] = -np.inf
    if np.all(gated_votes == -np.inf):
        selected_action = 0
    elif np.max(gated_votes) <= 0:
        selected_action = int(np.flatnonzero(applicable)[0])
    else:
        selected_action = int(np.argmax(gated_votes))
    return (selected_action, votes, gated_votes, activated_count)


def build_ecm_policy(P, episodes, episode_actions, goal, episode_safety=None, safety_beta=None):
    policy = np.zeros(N, dtype=int)
    all_votes = np.zeros((N, A), dtype=float)
    activated_counts = np.zeros(N, dtype=int)
    for s in range(N):
        action, votes, gated_votes, activated_count = ecm_action_vote(
            episodes=episodes,
            episode_actions=episode_actions,
            current=s,
            goal=goal,
            P=P,
            episode_safety=episode_safety,
            safety_beta=safety_beta,
        )
        policy[s] = action
        all_votes[s] = votes
        activated_counts[s] = activated_count
    return (policy, all_votes, activated_counts)


def sample_path_from_policy(P, policy, start, goal, rng, max_steps=20):
    s = start
    path = [s]
    chosen_actions = []
    for _ in range(max_steps):
        if s == goal:
            break
        a = int(policy[s])
        chosen_actions.append(a)
        s = int(rng.choice(np.arange(N), p=P[a, s]))
        path.append(s)
        if s == goal:
            break
    success = path[-1] == goal
    return (path, chosen_actions, success)


def trial_counts(beta):
    """The same exploration and evaluation streams are used for both policies."""
    rng = np.random.default_rng(58)
    P, risk = build_mdp_and_risk(rng)
    episodes, actions, _, safety, _ = generate_episodes(P, risk, 5000, 7, rng)
    policy, _, _ = build_ecm_policy(P, episodes, actions, 2, safety, beta)
    rng = np.random.default_rng(123)
    counts = Counter()
    for _ in range(5000):
        path, _, success = sample_path_from_policy(P, policy, 0, 2, rng, 20)
        if success:
            counts[tuple(x + 1 for x in path)] += 1
    return counts


def _mdp_figure(P, risk):
    """Draw the simulated environment at the original manually placed positions."""
    from matplotlib.colors import LinearSegmentedColormap

    xy = np.array(
        [
            (211, 359),
            (330, 192),
            (578, 264),
            (387, 452),
            (384, 532),
            (530, 512),
            (473, 424),
            (390, 254),
            (325, 355),
            (301, 488),
            (564, 403),
            (497, 334),
        ]
    )
    xy[:, 1] *= -1
    fig, ax = plt.subplots(figsize=(6.1, 4.7))
    ax.set(xlim=(155, 640), ylim=(-590, -135), aspect="equal")
    ax.axis("off")
    for a, i, j in zip(*np.where(P > 0)):
        start, end = xy[i], xy[j]
        rad = (0.16, -0.16)[a]
        if i == j:
            start, end = start + [-10, 9], end + [10, 9]
            rad = -2.6
        arrow = FancyArrowPatch(
            start,
            end,
            shrinkA=14,
            shrinkB=14,
            mutation_scale=11,
            color=("black", ".62")[a],
            lw=1 + 2 * P[a, i, j] ** 0.75,
            arrowstyle="-|>",
            connectionstyle=f"arc3,rad={rad}",
        )
        ax.add_patch(arrow)
    cmap = LinearSegmentedColormap.from_list("risk", ["white", (0.75, 0.1, 0.1)])
    dots = ax.scatter(
        *xy.T,
        c=100 * risk,
        vmin=0,
        vmax=100 * risk.max(),
        s=850,
        edgecolors="black",
        linewidths=1.6,
        cmap=cmap,
        zorder=4,
    )
    for i, (x, y) in enumerate(xy):
        ax.text(
            x,
            y,
            str(i + 1),
            ha="center",
            va="center",
            zorder=5,
            fontsize=11,
            color="white" if risk[i] > 0.05 else "black",
        )
    cb = fig.colorbar(dots, ax=ax, shrink=0.79, ticks=[0, 1.5, 3, 4.5, 6, 7.5])
    cb.set_label("Accident probability per visit (%)")
    return fig


def render(panel, data, out):
    letter = panel[-1]
    if letter not in "DEF":
        raise ValueError(panel)
    P, risk = build_mdp_and_risk(np.random.default_rng(58))
    if letter == "D":
        header = ["action", "state", "successor", "probability", "accident_probability_at_state"]
        rows = [(a + 1, i + 1, j + 1, P[a, i, j], risk[i]) for a, i, j in np.ndindex(P.shape)]
        fig = _mdp_figure(P, risk)
    else:
        counts = trial_counts(None if letter == "E" else 20.0)
        with (data / "successful_path_counts.csv").open() as f:
            saved = {
                tuple(map(int, row["path_one_based"].split())): int(row["count"])
                for row in csv.DictReader(f)
                if row["condition"].startswith(letter)
            }
        assert counts == saved, "Check the RNG version and path definitions"
        header = ["path", "count", "trials", "frequency_pct"]
        rows = [
            (" ".join(map(str, path)), count, 5000, count / 50)
            for path, count in counts.most_common()
        ]
        # Report the measured frequencies directly, without presentation artwork.
        fig, ax = plt.subplots(figsize=(5.2, 2.05))
        ax.axis("off")
        table = ax.table(
            cellText=[
                [" → ".join(map(str, path)), f"{count:,}", f"{count/50:.1f}%"]
                for path, count in counts.most_common(4)
            ],
            colLabels=["Path", "Count", "% of 5,000 trials"],
            colWidths=[0.49, 0.18, 0.33],
            cellLoc="center",
            loc="center",
            bbox=[0, 0.03, 1, 0.95],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (r, c), cell in table.get_celld().items():
            cell.visible_edges = "B"
            cell.set_edgecolor("#c6d0dc")
            if r == 0:
                cell.set_text_props(weight="bold")
    with (out / (panel + ".csv")).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    for ext in (".pdf", ".png"):
        fig.savefig(out / (panel + ext), bbox_inches="tight", dpi=180)
    plt.close(fig)
