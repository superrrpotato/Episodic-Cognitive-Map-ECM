# Experimental methods

Each notebook generates its own environments, observations and plotted quantities. The scope is the experimental panels. Hand-drawn schematics and the page layout of the manuscript are outside the simulations. Node locations in a projection or graph drawing have no effect on navigation.

## Definitions and interpretation

A walk of length $L$ has $L$ transitions and $L+1$ visited states, including repeats. S1 labels length in states and S7 uses sampled positions. An ordered test pair has distinct start and goal states. A step is one attempted transition. Except where stated, averages across environments weight each environment equally, and bands show one sample standard deviation (SD) across environment means. Path lengths that include a failure penalty and lengths conditional on success answer different questions. The scoring rule for each experiment is given below.

In the undirected graph experiments, the Episodic Cognitive Map (ECM) assigns each state a feature for every episode. Binary features indicate whether the episode visited the state. For an episode-by-state matrix $E$, the entry $(v,g)$ of $E^\top E$ counts episodes containing both destination $v$ and goal $g$. The planner scores candidate destinations using these entries. Directed and stochastic environments use action votes. The precise association between actions and visited states differs across experiments.

Repeat and setting indices are zero-based. The 12-state demonstrations use one-based node labels. Random draws, graph adjacency order, projection axes and floating-point tie decisions can depend on the numerical libraries and hardware.

## Figure 2 · Graph representations and navigation

All four panels use an undirected Erdős–Rényi graph with 100 nodes, edge probability 0.03 and seed 42. The draw has 138 edges in eight components. The original bridge choices were unrecorded. The reconstruction uses seven edges inferred by comparing candidate graphs with the earlier performance curves. In zero-based labels these are (47, 8), (8, 41), (41, 46), (46, 53), (53, 71), (71, 85) and (85, 89). The resulting graph has 145 edges and diameter 15. The shortest-path mean over all 9,900 ordered pairs is 47,280/9,900 steps.

**A–B.** The original layout draws were unavailable. The seeded illustrations use 1,000 independent Gaussian features per node in A and 1,000 uniform random walks of 16 transitions, ten per start, in B. Both use seed 42. The first three principal component scores for each node are normalized to unit radius.

**C–D.** Each setting uses ten sets of walks on this graph. Starts are balanced and each step samples a neighbor uniformly. The indices $r$ and $j$ denote repeat and setting in the order shown.

| Panel | Walks per start | Transitions per walk | Walk seed |
| --- | --- | --- | --- |
| C | 1, 2, 5, 10, 20, 50, 100, 200, 500, 1,000 | 16 | `42 + 1000*r + j` |
| D | 100 | 2 through 25 | `42 + 123*r + j` |

Binary and graded ECM share the same walks. Graded ECM takes the maximum Gaussian weight across visits to each node in an episode, with peak 1 at $L/2$ and SD $L/4$. The planner takes an adjacent goal directly and otherwise chooses the highest-scoring unused directed edge, resolving ties by adjacency order. Successful trials contribute the number of steps to the goal. Trials in which the agent runs out of available moves or fails to reach the goal within 32 steps count as 32 steps. Each repeat averages all ordered pairs. Bands span one population SD across repeats. The Dijkstra line uses the shortest-path mean without an offset.

## Figure 3 · Recursive self-improvement

Each graph seed $s$ from 110 to 119 generates a 1,000-node Erdős–Rényi graph with edge probability 0.002. One random edge joins each additional component to the growing first component. A shows the first graph with a uniform disk layout seeded at 597. Each graph has 1,000 fixed test pairs sampled with replacement using seed $s-37$. The test tie seeds come from a stream seeded at $900000+s-37$. Training excludes both orientations of these pairs when sampling goals. Task and replacement streams use `50011 + (s - 50)*1009` and `s + 12345`.

The initial memory pool contains uniform random walks starting in shuffled blocks of all nodes. A walk ends at its sampled goal or after 27 transitions. Each memory records the distinct visited nodes. At pool capacity, the baseline freezes. Recursive self-improvement (RSI) generates practice trajectories until the total reaches one million episodes. Practice stops on reaching the goal, visiting 18 distinct nodes or taking 27 steps. A proposal replaces a uniformly sampled memory only if it increases the number of distinct unordered node pairs covered by the pool.

Let $d$ be the number of memories containing the goal, with a minimum of one. Practice retains each supporting vote with probability $1/d$. Scores divide the retained counts by $d$, subtract 0.05 for revisits and add uniform tie noise below $10^{-6}$. The goal has priority. Tests use all votes, with a 27-step limit and failure cost 28.

B uses 100,000 slots with evaluations every 500 episodes during initial exploration and every 10,000 during practice. C compares the filled and final pools at 1,000, 2,000, 5,000, 10,000, 20,000, 50,000 and 100,000 slots. Controls at 10,000 and 100,000 slots either accept every proposal or suppress practice votes. The shortest-path reference uses the same test pairs.

## Figure 4 · Context and blocked states

The 12-node example uses 20 walks of four distinct states. The sampler uses seed 1. The demonstration swaps two walks and specifies five walks explicitly. Repeated walks remain separate memories. The random-feature view in B uses the eighth 20 × 12 Gaussian draw from NumPy `RandomState(0)`, inferred from the original drawing. C uses all binary features. The three-dimensional projections follow Figure 2.

E and G retain the ten context A episodes. F and H retain the ten context B episodes. G and H navigate from 1 to 2. J and K navigate from 6 to 2 with all 20 memories or the 11 that omit node 11, respectively. In K the projection retains the zero feature column of the blocked state and the drawing omits that state and its edges. Ties follow the listed action order.

## Figures 6A–B, S2–S3 and S9–S12 · Performance and computational cost

The figures label temporal-difference successor representation as SR and its Monte Carlo variant as SR\*. The underlying tables retain the method identifiers TD-SR and MC-SR.

The [benchmark](Figure6AB_S2_S3_S9-S12.ipynb) tests nine methods in ten 1,000-state Markov decision processes. Each of three actions has two distinct non-self outcomes, with probabilities drawn from a Dirichlet distribution with parameters (0.8, 0.8). Action 0 includes a directed cycle through every state. For environment $i=10,\ldots,19$, the model seed is $300000+i$. The C++ `mt19937_64` streams use $700000+i$ for walks and $830000+i$ for action tie priorities. The experience-based methods share random trajectories of 20 transitions, with uniform starts and actions. VI, VI\* and MaxP receive the exact transition model.

| Method | Policy at a checkpoint | Budgets per environment |
| --- | --- | --- |
| ECM | Each departure from the current state votes for its action once if the goal appears later in the same trajectory. Multiple later visits to the goal count once per departure. | 30 trajectory counts |
| ECM\* | Initialize distances from mean first-future-visit delays. Propagate distances through observed outcomes in half-step units, including a unit step cost. Select the first action to win six consecutive rounds. If no action has done so by round 23, select the winner of that round. | 30 trajectory counts |
| TD-SR | Start with zero successor estimates and update the current row after each transition, with learning rate 0.1 and discount 0.95. | 33 trajectory counts |
| MC-SR | Average discounted future visits over every departure from each observed state. Include the current visit and use discount 0.95. Both SR methods select actions using the fitted one-step probabilities. | 33 trajectory counts |
| Q | Update costs for all nonterminal goals in chronological order. Initial costs are 30 off the goal and zero at it. | 33 trajectory counts |
| Q\* | Process each walk in reverse, storing savings relative to 30. Cache targets and reuse identical calculations across goals during the first 1,500 walks. Both Q variants start at learning rate 0.4 and halve it after stages of 1,500, 3,000, 6,000, … walks. | 33 trajectory counts |
| VI | Evaluate expected remaining costs, starting at horizon one. | Horizons 3–10, 15, 20 and 30 |
| VI\* | Compute steps saved relative to the horizon. Omit zero terms and products by one. Skip actions whose best possible outcome is strictly dominated, retaining near ties. | Same horizons as VI |
| MaxP | Maximize the product of transition probabilities discounted by 0.8 per edge. Use all discovered route scores, including tentative ones. Average over the possible outcomes of the first action. | 30 counts of settled pairs, from 0 to 999,000 |

**Action selection (Supplementary Information, Section J).** With full parallelization, each method must select an action within 50 sequential computational steps. ECM\* takes three steps to initialize distances and two per propagation round, one for the action scores and one for winner-take-all selection. It can therefore use at most 23 rounds per action ($3 + 2 \times 23 = 49$ steps). At each exploration budget, `benchmark/ecm_decision_depth.csv` summarizes the first decision over all 999,000 distinct ordered start–goal pairs in each of ten environments. The 100-transition horizon applies to the whole rollout.

**Cost accounting.** The axes count learning and preprocessing before the goal is given. Planning, policy extraction, comparisons, integer bookkeeping and evaluation are excluded. Each ECM trajectory stores 20 state–action words and one final state. The same row represents all 20 overlapping episodes. Each logical write counts as one MAC equivalent and zero FLOPs. The other methods use two FLOPs per MAC equivalent. Zero settled pairs in MaxP still costs 6,000 multiplications. These accounting conventions do not estimate runtime or energy.

The cost cell combines formulas with per-environment event counts. For instance, Q costs four FLOPs per nonterminal goal and transition. Q\* counts nonzero updates, target refreshes, savings from shared updates and changes in learning rate. Its policy replay uses independent goal blocks. The optional audit regenerates the data-dependent counters, including those for the cached implementation. It compares Q\* actions at each budget with the replay and reconstructs both axes for all 244 points.

**Additional checks on operation counts.** At 10,000 trajectories, the notebook compares immediate and deferred Q\* target refreshes, charging for the final update of any remaining stale targets. For VI, it measures the fraction of exact zeros at horizons one through seven. It then accounts for savings in the order of the horizon shift, skipping zeros, omitting products by one and pruning dominated actions. The source archive includes these checks in `benchmark/q_refresh.csv`, `benchmark/vi_by_graph.csv` and `benchmark/vi_horizons.csv`.

**Matched evaluation.** Each policy is tested from every distinct ordered start–goal pair. At step $t$ (zero-based), the random draw depends on the environment, start, goal, repeat and $t$, and is shared across methods and budgets. Reaching the goal by transition 100 counts as success. A timeout costs 100 steps. Each of the 24,400 rows of `benchmark/rollouts.csv` in the source archive gives the summed path lengths and arrivals across 999,000 pairs.

- **6A–B** use the first repeat, averaged over ten environments. The axes are MAC equivalents and FLOPs. Marker size denotes 100, 1,000, 10,000, 100,000 or 1,000,000 input trajectories.
- **S2A–D** use the same repeat for success rates. A–B use MAC equivalents and C–D use FLOPs. A and C show ECM, Q, SR and VI. B and D show ECM\*, Q\*, SR\*, VI\* and MaxP.
- **S3A–D** use the same method groups, with MAC equivalents throughout. A–B average all ten repeats within each environment and then average environments. C–D show the sample SD of the ten repeat means within each environment, averaged over environments. Where present, shading in these figures gives one sample SD across environment means.
- **S9–S12** use the same first-repeat measurements as 6A–B. These rows compare ECM and ECM\*, SR and SR\*, Q and Q\*, and VI and VI\*, respectively.

## Figure 5C · Mean path length on 100-state MDPs

We generate ten MDPs with two actions and two distinct non-self successors per state and action. The first action includes a random cycle through all states. Transition probabilities follow a symmetric Dirichlet distribution with parameter 0.8. For instance $i=0,\ldots,9$, the NumPy environment seed is $100000+i$ and the PyTorch seed is $503000+i$.

Each of one million exploration walks starts at a uniformly sampled state and takes 20 uniformly sampled actions. Each departure from state $s$ contributes one vote for its action if the goal $g$ occurs at least once later in that walk. A departure after the last visit to $g$ contributes no vote. We process batches of up to 2,048 walks, stopping at each checkpoint.

The overlapping action-initiated episodes share one stored trajectory, as in Figure 6A–B. Each walk costs 21 MAC equivalents, one logical write for each of the 20 state–action pairs and one for the final state. The horizontal axis counts these writes cumulatively. We exclude policy extraction and evaluation.

At each of 16 checkpoints from 10 to one million walks, we simulate one rollout for each of the 9,900 distinct ordered start–goal pairs. Timeouts count as 100 steps. The dashed line is the mean optimal capped path length computed by 100 steps of finite-horizon value iteration on the same MDPs, with unit cost per transition and zero remaining cost at the goal. The curve and band show the mean and sample SD across the ten MDPs. Circles mark 100, 1,000, 10,000, 100,000 and 1,000,000 walks.

## Figures 5D–F, 6C and 6D · Risk and memory interventions

For per-visit risk $p(s)$, an episode's accident probability is $R=1-\prod_t(1-p(s_t))$, including the initial state, repeated visits and the last state. Safety gating weights votes by $\exp(-\beta R)$.

**5D–F.** The fixed 12-state model has two actions per state and two outcomes per action. The color scale in D shows per-visit accident probabilities from 0% to 7.5%. Seed 58 generates 5,000 walks of seven transitions. Each qualifying walk contributes the action at the first occurrence of the current state preceding the goal. E uses equal votes and F uses $\beta=20$. Each policy receives 5,000 trials from state 1 to 3 with seed 123 and a 20-step limit. The four most frequent successful routes are percentages of all trials.

**6C–D.** Each panel uses ten 1,000-state MDPs with three actions and the two-outcome construction above. Each 20-transition walk votes for its initial action at its start state once per distinct goal visited. Ties use fixed action priorities. One rollout per ordered pair uses seed `s + 8000000` for graph seed $s$, with matched transition draws across conditions. The horizon and failure cost are both 100.

- **6C** uses seeds 60000–60009 and one million walks per MDP. Calibration with unweighted votes and seed `s + 9000000` assigns 0.3% risk to the most visited state. A permutation from `[s, 20260912, 7]` selects 49 other states with 0.001% risk each. The 13 values of $\beta$ are 0, 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000, 200,000, 300,000, 500,000, 750,000 and 1,000,000. Subtracting the minimum episode risk for each pair before exponentiation preserves action rankings. Path risk is accumulated through arrival or timeout. Accidents do not terminate navigation.
- **6D** uses seeds 59700–59709 and ten batches of one million walks per MDP. For each ordered start–goal pair, we remove 0% to 100% of the episodes supporting the original first action in increments of 0.1 percentage points, rounding the number removed down. The same episodes remain absent throughout that trial. Each episode votes only for its initiating action, so removal can change the decision at the start and on every return to it. The vote margin and tie priority determine when the best competitor takes over. Two rollouts with shared transition draws per pair suffice, one for each possible choice at the start. We restore all episodes before testing the next pair.

## Figure S1 · Directed graphs

Each ordered pair of 32 nodes has a directed edge with probability 0.06. A and B use seed 16453. The drawing applies t-SNE to 10,000 independent Gaussian features per node, with randomized principal component initialization, seed 42, perplexity 15 and learning rate 500. B highlights shortest paths from 3 to 15 and from 15 to 3.

C and D use graph seeds 16453–16462. C varies walks per start from 10 to 90 by tens and from 100 to 1,000 by hundreds, with at most eight states per walk. D varies the maximum from two to 20 states at 1,000 walks per start. For horizontal coordinate $x$ and graph seed $s$, the walk seed is $s+10007x$. Uniform walks stop at dead ends. Each walk with at least one transition votes for its initial action once per distinct state visited. The original tie sequence was unrecorded. A single random stream seeded at zero per panel samples among maximizing actions.

Success is the fraction of initially reachable ordered pairs that ECM solves unaided within 64 transitions. The ECM curve averages path lengths on the pairs solved within that limit. The horizontal Dijkstra reference uses all reachable ordered pairs of distinct nodes in each graph. These sets of reachable pairs are fixed across training conditions. For each graph we compute the mean shortest path length once and then give each graph equal weight. Across the ten graphs the reference is 3.8423 ± 0.2227 steps (mean ± sample SD).

The tables retain both `dijkstra_all` (the plotted reference) and `dijkstra_reached` (the shortest paths for the same pairs solved by ECM). The `excess_pct` column uses the latter to compare like with like. For example, with 1,000 trajectories per node and a maximum of six states, ECM solves 95.8% of reachable pairs. On these pairs, ECM averages 3.920 steps and Dijkstra averages 3.685 steps, a difference of 6.39%.

## Figure S4 · Foraging

Five example walks use seed 42. A separate set of 100,000 walks uses seed 0. Each walk starts uniformly on a reflecting 50 × 50 grid and samples 500 moves in eight directions. Each site scores one point per walk visiting both that site and any active target. From (24, 24), the planner chooses the highest-scoring unvisited neighbor. Targets in zero-based row and column coordinates are (39, 16), (32, 39), (9, 32) and (15, 9). The first target reached is removed before the second leg. D shows the natural logarithm of the four-target scores.

## Figure S5 · Graph topology

Each graph has 100 nodes. Graph seeds 0–4 give five runs per topology. The drawings use the measured seed-zero graphs. The original S5C illustration used a different version of the preferential attachment generator and differs slightly from the measured graph.

| Panel | Graph construction |
| --- | --- |
| A | Erdős–Rényi with edge probability 0.03 |
| B | Connected Watts–Strogatz with four neighbors and rewiring probability 0.1 |
| C | Barabási–Albert with two attachments per new node |
| D | Five groups of 20 with edge probabilities 0.3 within groups and 0.003 between groups |
| E | 10 × 10 square lattice |
| F | Uniform random labeled tree |
| G | Minimum spanning tree of a 10 × 10 lattice with independent uniform edge weights |
| H | Two 20-node cliques joined by a corridor of 60 internal nodes |

A and D join consecutive components by one random edge. E and H permute labels across seeds. At each setting, 1,000 walks per start have lengths drawn uniformly from one to the graph diameter multiplied by 1, 2, 3, 4, 6 or 8. Lengths use seed $2000+s$ and moves use $1000+s$. Walks choose uniformly among unvisited neighbors when possible. Otherwise, each earlier use of a directed edge halves its sampling weight.

The planner prioritizes an adjacent goal and halves each action's score per earlier use, breaking ties by fewer uses and then neighbor order. All 9,900 ordered pairs are tested per graph. Failure to reach the goal within 100 steps costs 101. For each topology the smallest multiplier attaining the lowest mean cost over these same graphs and pairs is selected. Histograms show the pairwise ECM-to-shortest length ratio at that setting. The reported excess compares the two overall means.

## Figure S6 · Graph size

ECM and the Cognitive Map Learner (CML) share graphs of 10, 20, 50, 100, 200, 500 and 1,000 nodes, with seeds $s=0$ through 9. Each node on a directed ring adds a random target with probability 0.5 before symmetrization. Training streams use `[s, N, 0, 0]` for CML and `[s, N, 1, 10]` for ECM. Both use uniform random walks.

CML uses 1,000-dimensional vectors and one 31-transition walk per update. State vectors $Q$ have standard normal initialization. Transition vectors $V$ and action weights $W$ have Gaussian initialization with SD 0.1, using seed $s$. Learning rates for $Q,V,W$ are 0.1, 0.01 and 0.01. For displacement $\Delta=Q_g-Q_x$ from state $x$ to goal $g$, CML selects the highest positive score in $W\Delta$ among unused actions. If none qualifies, it maximizes $V^\top\Delta$ over available actions. ECM uses walks of one graph diameter, excludes used directed actions and takes an adjacent goal directly.

Checkpoints target $20\times1.25^j$ visits per node. After 500 visits per node on average, training stops when the mean successful length changes by less than 1% and the success fraction by less than 0.002 compared with three checkpoints earlier, or at the first checkpoint reaching 50,000 visits per node. Seed $10000+s$ supplies 2,000 monitoring and 20,000 final pairs sampled with replacement, using all pairs when the population is smaller. Each trial allows $N$ steps. A shows percentage excess of mean length over the shortest-path mean on each method's successful pairs. B reports success on all tested pairs.

## Figure S7 · Continuous navigation

The arena has side length five. Maze index $m=0$ uses ten fixed walls. For $m=1$ through 19, depth-first search generates a spanning tree on a 5 × 5 grid with seed $m$. Remaining interior walls are removed independently with probability 0.15, 0.30 or 0.45 for $m$ modulo three equal to 0, 1 or 2.

A 100 × 100 grid gives 10,000 walks per maze, each of 400 positions. Walks use seed $m$, step size 0.1 and Gaussian heading increments with SD 0.3 radians. Blocked moves trigger direction resampling. The 1,000 place-cell centers use seed $m+1$. The response at distance $d$ is $\exp(-d/0.15)$, set to zero below 0.1 or when a wall occludes the center. A shows walks 1515, 8590, 8515, 5050 and 1555 in the first maze. B shows peak responses along walk 5050. A–B use CPU draws. C uses a separate simulation whose random draws can vary with device.

For C, each window of 50, 100, 200 or 400 positions gives one vector of maximum responses. Windows overlap by half their length. The sum of vector outer products defines the memory matrix. The planner follows the normalized gradient of log utility with readout scale 1, heading momentum 0.5 and step size 0.1. It rotates to find feasible steps and takes a clear path to the goal when available. The original random stream for the zero-heading fallback was unrecorded. A separate stream with seed $m$ resolves this case. Clearance is 0.15, arrival tolerance 0.1 and the limit 400 steps.

Seed $5000+m$ selects 200 pairs of free positions at least 1.5 units apart. We evaluate the first 100 pairs per maze. Panel C shows the first obstructed pair in each of Mazes 16 and 10. Both length means use ECM successes. Dijkstra's algorithm uses a visibility graph over the endpoints and corners of expanded walls. The source data flag the two displayed trials.

**Additional CPU comparison.** The last section of [Figure S7](FigureS7.ipynb) uses the same walls and first 100 evaluation pairs per maze, with newly generated CPU walks and a shared memory for all five steering rules. The two deterministic controls use one trial per pair. The three noisy conditions use three trials per pair, with seeds `971 + 100000*m + 100*r + i` for maze, repeat and pair. These 22,000 trials are separate from S7C. Length ratios use trials solved by both the tested method and its matched broad-readout control.

## Figure S8 · Episodes to reach the navigation criterion

For each $N$ in 100, 200, 500, 1,000, 2,000, 5,000 and 10,000, ten Erdős–Rényi graphs have edge probability $2/N$ and seeds $s=1000N+90+i$ for $i=0$ through 9. Each component joins the growing first component with one random edge. Each graph has 1,000 fixed ordered test pairs sampled with replacement. Walks use seed $s+9000000$, shuffled blocks of starts and goals excluding test pairs in either orientation. Each walk stops at its goal or after $\lceil\sqrt{N}\rceil$ transitions. Every walk contributes its binary outer product, with no memory replacement.

Evaluation uses the normalized votes and revisit penalty of Figure 3 with fixed tie noise seeded at $20261221+N$. A failure at 100 steps costs 101. Checkpoints grow approximately geometrically by a factor of 1.1 with additional fixed checkpoints. The statistic is the first observed checkpoint up to $5N^2$ episodes with mean cost at most 1.10 times the mean shortest distance. The plotted mean and 95% percentile bootstrap interval condition on graphs that reach this criterion. Missing crossings remain missing. Seed 597 supplies 10,000 bootstrap resamples per size, preserving the draw order of the three length rules. The plot uses only the square-root rule.

## Additional experiment · Transfer under changing risks and blocked nodes

Ten 100-state MDPs have two actions, two outcomes per action and the directed-cycle construction described for Figure 6A–B. For environment $i=0$ through 9, seeds $300000+i$ and $700000+i$ generate the model and five million shared walks of 20 transitions. Child streams of `[5971221, i]` generate risk maps and tie priorities. Four training and five test maps each assign one state risk 0.003 and four states risk 0.00001 per visit. Each test draw $j$ blocks the first 0, 5 or 10 states in a permutation seeded at $970000+5i+j$. The test hazards lie outside these ten states. Entering a blocked state consumes a step and leaves the agent in place.

ECM excludes memories containing blocked states and uses the first-action votes and safety weights of Figure 6C. Successor features with generalized policy improvement (SF-GPI) use a neutral unit cost and four training costs $1+10000p(s')$. For each goal, 32,768 Q-learning sweeps produce five source policies. Each frozen policy receives 8,192 TD(0) sweeps on next-state indicators. The Q-learning rates are 0.15, 0.045 and 0.01 for the first quarter, second quarter and second half. TD(0) uses 0.15 for the first quarter and 0.04 thereafter. Both stages average every sixteenth estimate in the second half. At transfer, SF-GPI minimizes predicted cost across actions and policies under $1+\lambda p(s')$. Its study-specific one-step correction replaces blocked outcomes in the observed transitions with the current state before consulting the frozen features. The $\lambda$ grid supplements the Figure 6C grid with 10 and 30.

Probability propagation over reachable ordered pairs of open states yields expected path length capped at 100 transitions, accident probability and success probability. The curves show length and accident probability. The tables also report success. Five draws are averaged within each MDP. A–B, C–D and E–F show zero, five and ten blocked nodes, respectively, with ECM first in each pair.
