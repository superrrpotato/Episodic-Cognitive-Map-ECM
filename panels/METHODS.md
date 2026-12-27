# Reproducing the ECM experiments

[Notebook directory](README.md#notebook-directory) · [Panel index](panel_index.csv) · [Python requirements](../requirements.txt)

The 55 notebooks export one experimental panel each. Some compute an experiment directly, while others plot the supplied trial data. The [panel index](panel_index.csv) identifies the input and implementation for every panel. The sections below document the data, statistical units and optional simulations. A successful export checks the plotting workflow. Independent simulation checks require running the corresponding experiment.

## Running a panel

Install the dependencies listed in the repository README. From the `panels` directory, the following commands show a CPU example and locate the numerical inputs.

```bash
python run_panels.py --plain Fig2C
python panel_tools.py
```

The example writes `Fig2C.pdf`, `Fig2C.png` and `Fig2C.csv` in `outputs/Fig2C/`. The table has 100 rows, one per setting and repeat. At 100,000 episodes the mean costs for ECM and graded ECM are 4.85322 and 4.82063 steps. The shortest-path mean is 4.77576. Repeating an export replaces the files in its output directory.

`panel_tools.py` checks the archive against `resources.sha256` on first extraction and prints the path to the versioned directory. The notebooks use the same path internally. In a notebook, `data.parent` points to the relevant experiment directory. To run optional commands in a separate copy on a POSIX system, start in `panels` and use the following shell commands once.

```bash
ECM_RUNS="$(mktemp -d)"
cp -R "$(python panel_tools.py)/." "$ECM_RUNS/"
cd "$ECM_RUNS/graphs"
```

Each section below starts in the corresponding copied directory, for example `cd "$ECM_RUNS/recursive"` for Figure 3. Replace the temporary directory with a permanent one to keep long runs. Use fresh destinations for repeated simulations. Some scripts refuse to overwrite results, while others resume or replace files. Leave the input files in the original extraction unchanged.

| Directory | Panels | Additional requirements for optional simulations |
| --- | --- | --- |
| [graphs](#graphs) | 2A–D, S1A–D | Standard CPU environment |
| [recursive](#recursive) | 3A–C | C++17 for a full rerun |
| [context](#context) | 4B–C, E–H, J–K | Standard CPU environment |
| [cost](#cost) | 5C, 6A–B, S2A–B, S3A–B | PyTorch and tqdm. Full runs need Numba. S3 also requires NVIDIA CUDA and Triton |
| [examples](#examples) | 5D–F | Standard CPU environment |
| [safety](#safety) | 6C–D | Separate CPU environment with Numba |
| [foraging](#foraging) | S4A–D | Standard CPU environment |
| [topology](#topology) | S5A–H, S6A–B | Optional Numba acceleration for S5. PyTorch for S6 |
| [maze](#maze) | S7A–C | PyTorch, with a GPU recommended for S7C |
| [scaling](#scaling) | S8 | Linux, C++17 and PyTorch with CUDA |
| [blocking](#blocking) | S9A–F | Bash, C++17 and a little-endian CPU |

The default exports work offline on a CPU once the panel environment is installed. Use separate environments for optional simulations with incompatible package versions. Reported run times are measurements from individual checks and depend on hardware, thread count and numerical libraries. A fixed seed does not guarantee bitwise agreement across different implementations.

## graphs

### Figure 2A–D

All four panels use one connected undirected graph. `graph_experiment.performance_graph()` samples an Erdős–Rényi graph with 100 nodes, edge probability 0.03 and NetworkX seed 42. The draw has 138 edges in eight components. The program joins successive components with the following edges in zero-based indexing, in order.

```text
(47, 8), (8, 41), (41, 46), (46, 53), (53, 71), (71, 85), (85, 89)
```

The original program did not record its random choices of endpoints. These seven edges were inferred by replaying the alternative reconnections and comparing both performance curves against earlier plots. The inferred graph has 145 edges and diameter 15. Across all 9,900 ordered pairs of distinct nodes, the shortest paths sum to 47,280 steps. Both performance plots place the reference at 47,280/9,900 = 4.7757576 steps. The earlier [32-node notebook](https://github.com/superrrpotato/Episodic-Cognitive-Map-ECM/blob/4766915a10b9f06303ba49e5bbb3223d14ec2c93/Figure2.ipynb) describes a separate experiment.

**A and B.** The original layout draws were not saved. These seeded projections use the same graph as C and D. In A, each node has 1,000 independent Gaussian features from NumPy `RandomState(42)`. B uses membership in 1,000 walks of 16 transitions each, ten per start node, with walk seed 42. Principal component analysis (PCA) maps the node features to three dimensions. Each point is then normalized to unit radius. The CSV files contain every edge and both endpoint coordinates. PCA axis signs can vary across numerical libraries.

**C and D.** The default input tables are `data/Fig2C_methods.csv` and `data/Fig2D_methods.csv`. The start nodes occur equally often. At each step the sampler chooses a neighbor uniformly from the NetworkX adjacency list in insertion order. The table gives the walk seed for zero-based repeat index `r` and zero-based setting index `j`.

| Panel | Walks per node | Transitions per walk | Walk seed |
| --- | --- | --- | --- |
| 2C | 1, 2, 5, 10, 20, 50, 100, 200, 500, 1,000 | 16 | `42 + 1000*r + j` |
| 2D | 100 | 2 to 25 in unit steps | `42 + 123*r + j` |

ECM counts episodes containing each pair of nodes. For graded ECM, a walk with L transitions contains L + 1 states. Each visit receives a Gaussian weight centered at L/2 with standard deviation L/4. The largest weight for a node within each walk determines its feature value. Both methods score actions by the inner product of destination and goal features. The planner goes directly to an adjacent goal. Otherwise it chooses the highest-scoring unused outgoing action, resolving ties by adjacency order. If no action remains or the goal is not reached within 32 transitions, the trial contributes the graph diameter of 15 to the mean. Each point averages ten independent sets of walks on the fixed graph. Each set is evaluated over all 9,900 ordered pairs. The shading spans one population standard deviation of the ten means.

For provenance, `Fig2C_rerun.csv` and `Fig2D_rerun.csv` contain a separate reconstruction of the earlier protocol, which used 20 transitions in C and Gaussian width (L + 1)/4 in both panels. The notebooks exclude these records and plot the Dijkstra reference without an offset.

### Supplementary Figure S1

**A and B.** Each ordered pair of distinct nodes in a 32-node graph has a directed edge with probability 0.06. Graph seed 16453 gives 63 edges. The figures use saved t-SNE coordinates. B highlights the routes 3 → 8 → 15 and 15 → 6 → 29 → 24 → 3.

**C and D.** Here the trajectory length counts states, including the starting state. C uses at most eight states and varies the trajectory count per node from 10 to 90 in steps of ten and from 100 to 1,000 in steps of 100. D uses 1,000 trajectories per node and varies the maximum state count from 2 to 20 in unit steps. The graph seeds are 16453–16462. Walk seeds equal the graph seed plus 10007 times the horizontal coordinate. Walks end early at dead ends. A trajectory with at least one transition gives its first action one vote for each distinct visited state. Ties use a single Python random stream initialized to seed 0 at the start of each panel, as the original tie sequence was not recorded.

**Paired comparison.** `data/FigS1C_paired.csv` and `data/FigS1D_paired.csv` each contain 190 rows. For each graph the success rate is the fraction of initially reachable, distinct ordered pairs that ECM solves unaided within 64 transitions. The two path lengths are calculated for the same successful pairs. Graph means receive equal weights and shading spans one sample standard deviation over ten graphs. The exported `_summary.csv` files report the lengths together with the fraction solved. Excess length is 100 times the ratio of the two graph-averaged lengths minus 100.

| Setting | Success | ECM steps | Dijkstra steps | Excess |
| --- | ---: | ---: | ---: | ---: |
| S1C, 400 trajectories per node | 98.83% | 4.037 | 3.790 | 6.50% |
| S1D, six states per trajectory | 95.80% | 3.920 | 3.685 | 6.39% |

The `fallback` and `excluded` columns partition the unsuccessful trials. The former counts cases where a shortest-path continuation would still be possible. Neither group enters either conditional length. The archived runs with assisted completions and the 128-seed sensitivity analysis are documented in the extracted `audit/README.md`.

### Repeat the simulations

The standard panel environment is sufficient. Set `RUN_EXPERIMENT = True` in the optional cell of 2C, 2D, S1C or S1D to recompute the rows and check them against the supplied table. A and B run their graph or projection calculations during the standard export. To generate the four numerical tables directly, run this Python code from the extracted `graphs` directory.

```python
from pathlib import Path
import graph_experiment
import paired_experiment

out = Path("fresh")
out.mkdir(exist_ok=True)
for panel in ("Fig2C", "Fig2D"):
    graph_experiment.run(panel, out / f"{panel}_methods.csv", protocol="methods")
for panel in ("FigS1C", "FigS1D"):
    paired_experiment.run(panel, out / f"{panel}_paired.csv", tie_seed=0)
```

## recursive

### Figure 3. Recursive self-improvement

#### Original manuscript results

The notebooks read the original input graph and trial summaries in `data/`. The `source/` directory preserves the simulation programs, graphs, task lists, random-walk baselines and trial results. The `simulation/` directory contains the portable C++17 implementation.

The following command rebuilds six source and summary tables from the archived trials.

```sh
python prepare_source.py --out rebuilt
```

This checks the means and sample standard deviations against the original plotter’s `panelB.csv` and `panelC.csv`. The source plotter rounded to seven significant digits. The rebuilt tables retain full precision.

- **3A** uses the first graph, seed 110, from `source/110.bin`. It has 1,000 vertices and 1,190 undirected edges. The display layout samples points uniformly in a unit disk with seed 597, exactly as in `source/figure3.py`. Each CSV row gives an edge and its two endpoint coordinates.
- **3B** uses a pool of 100,000 memories. The table contains 291 ECM checkpoints, 91 RSI checkpoints beginning at pool fill and one shortest-path reference. The methods share the exploration phase. Initial costs above 20 are retained in the table and fall outside the plotted range. Once the pool fills, the baseline remains fixed. RSI cost decreases from 11.3102 at fill to 10.5586 at 200,000 episodes and 10.3262 at one million.
- **3C** compares the initial pool and the final RSI pool for seven capacities from 1,000 to 100,000 memories. With 10,000 memories, mean cost decreases from 15.0528 to 11.6989 and success increases from 79.73% to 96.54%.

#### Tables and sampling

`per_graph.csv` contains 3,210 rows from the 110 files in `source/runs/`. It records the graph seed, capacity, condition, episode count, summed test cost, successful tests and cumulative replacements at each saved checkpoint. The original data also include total stored nodes and cumulative steps. The mapping is `stop0_1` for RSI, `blind_1` for automatic acceptance and `stop0_0` for no episodic votes during practice. Both controls use all votes at test. The additional `controls.csv` reports final performance for both controls and RSI at the two control capacities.

Every condition uses ten graphs, with 1,000 fixed ordered test pairs sampled with replacement on each. A failure at 27 steps costs 28. Each graph contributes one equally weighted mean at each checkpoint. Shading extends one sample SD above and below the mean of the ten graph observations. The gray band uses the corresponding shortest-path means in `shortest_paths.csv`. The overall shortest-path mean is 9.7633.

#### Independent portable rerun

The ten graph seeds run from 110 to 119. Initial random walks are sampled in balanced blocks of 1,000 with a different start node for each walk. Each walk ends at its sampled goal or after 27 steps. When sampling training tasks it excludes held-out start–goal pairs in both directions. After the pool fills, a practice attempt stops at the goal, the eighteenth distinct node or 27 steps. Each eligible vote is retained independently with probability 1/m, where m is the number of stored episodes containing the goal. When m is zero, no such votes exist. All votes are available at test time.

Recursive self-improvement (RSI) selects a memory slot uniformly and accepts a proposal only if replacing that slot increases the number of distinct node pairs covered by the memory pool. The two controls isolate the effects of unconditional replacement and withholding votes during practice. Use the following commands for all seven RSI capacities and the two control capacities.

```sh
python simulation/run.py --out fresh --workers 4
python simulation/verify.py fresh
```

A full check on macOS ARM64 reproduced all 3,210 recorded trial rows, 10 shortest-path rows, 383 Figure 3B rows, 15 Figure 3C rows and six control summaries. Each trial has a total budget of one million episodes, counting the initial pool and subsequent practice attempts. The Python driver requires NumPy and NetworkX. It invokes `c++` or the compiler specified by `CXX` with `-std=c++17 -O3 -ffp-contract=off`. Disabling fused multiply-add contraction preserves the two single-precision rounding steps when adding random tie noise. A different floating-point environment may change stochastic decisions. The driver uses a temporary executable and writes fresh results to the supplied directory, defaulting to `fresh`.

By default the driver reads `simulation/instances/`, a text representation of the ten original inputs. Each file begins with 1,000 adjacency rows in the original order, each prefixed by its degree. The next 1,000 rows contain start, goal and tie seed. The optional `--regenerate` flag builds these inputs from scratch in the requested output directory and warns about differences. Regeneration matched all ten archived inputs using Python 3.8.8, NumPy 1.24.4 and NetworkX 2.5. Traversal order can vary between Python and NetworkX versions.

For a direct rerun of the archived program, work in a separate copy of `source/`. Its original scripts write into their working directory and use platform-dependent C++ library distributions. Run `python run.py`, `python metrics.py`, `python stats.py` and `python figure3.py` there. This path requires GNU-compatible C++17, SciPy, NumPy, Matplotlib and Arial. The portable implementation is intended for platforms with different standard-library sampling conventions.

## context

### Figure 4. Context and blocked states

The Python sampler uses seed 1 to generate 20 walks of four distinct states. Two walks are swapped and five are specified by the authors. The notebooks check all 80 state entries against `data/episode_bank.csv`. The table orders the two contexts A then B. Repeated walks are retained.

Panel B displays independent random features. The eighth of eight consecutive 20 × 12 arrays from NumPy `RandomState(0)` matches the earlier plot. The choice of draw was inferred from that plot. C uses binary state membership in all walks. E and G select the ten episodes from context A. F and H select those from B. J uses all 20 walks. K uses the 11 walks without state 11. Its PCA retains the zero column for that state, but the plot omits the state and its edges. PCA centers each feature across nodes and normalizes the three scores to unit radius. Camera angles and sign choices affect only the visualization.

After gating, each action is scored by the inner product of destination and goal features. Ties follow the original action order. Each panel exports the ordered bank with inclusion flags, the projection inputs and the coordinates. G, H, J and K also export all candidate votes and decisions. State numbering starts at 1 and path step 0 is the start. The implementation checks the following routes.

| Panel | Condition | Route |
| --- | --- | --- |
| 4G | Context A | 1 → 8 → 9 → 2 |
| 4H | Context B | 1 → 6 → 11 → 2 |
| 4J | All episodes | 6 → 11 → 2 |
| 4K | Node 11 blocked | 6 → 3 → 12 → 2 |

## cost

### Navigation performance and computational cost

Run the following commands from the directory containing `cost_panels.py`. Each panel can be regenerated independently from the archived numerical records. No GPU or network access is needed for plotting.

```bash
python cost_panels.py Fig6A --out outputs
python cost_panels.py all --out outputs
```

The Python entry point is `render(panel, data, out)`. Pass a panel ID from the table, followed by the input and output directories. Each call writes a vector PDF, a 300 dpi PNG preview and a CSV with the plotted values and their supporting observations. All seven panels together took about three seconds to render on a CPU using Python 3.8, NumPy 1.24.4 and Matplotlib 3.5.1.

#### Inputs and outputs

| Panel | Input in `data/` | Quantity | Rows |
| --- | --- | --- | ---: |
| Fig5C | `paths_100_1.csv` | Mean capped steps vs MACs | 690 |
| Fig6A, Fig6B | `paths_1000_1.csv` | Mean capped steps vs MACs, FLOPs | 750 |
| FigS2A, FigS2B | `paths_1000_1.csv` | Success rate vs MACs, FLOPs | 750 |
| FigS3A | `paths_1000_10.csv` | Mean capped steps vs MACs | 720 |
| FigS3B | `rollout_means.csv` | Within-MDP variation vs MACs | 720 |

Each output row represents one graph at one checkpoint. Summary columns repeat for the ten graphs contributing to each point. The generator uses MDP seeds 100000–100009 for Fig. 5C and 300000–300009 for the larger MDPs. Corresponding stream seeds start at 500000 and 700000. The per-method offsets are 100 for value iteration (VI), 1,000 for successor representation (SR), 2,000 for Q-learning and 3,000 for ECM. In S3 the independent evaluation seed is 100 times the MDP seed plus the zero-based checkpoint index.

Each problem uses a strongly connected random MDP with two possible outcomes per state and action, Dirichlet parameter 0.8, no self-loops and a directed cycle for action zero. A 100-state MDP has two actions. A 1,000-state MDP has three. Episodes contain 20 transitions. VI uses the supplied transition probabilities. SR uses sequential temporal-difference updates with learning rate 0.1 and discount factor 0.95. Q-learning updates all goals with learning rate 0.1 and discount factor 1.

Each evaluation tests every distinct ordered start–goal pair. A first hit within 100 transitions counts as a success. Failures contribute 100 steps. The success columns contain proportions. For Figures 5C, 6A–B and S2A–B each pair is evaluated once per graph. Figure S3 uses ten rollouts per pair. Except for S3B, the plotted means and sample SDs use ten independent graphs. The shaded regions show one SD on each side of the mean, clipped to the range of the outcome. The zero-FLOP strip shows error bars at exactly zero.

Figure S3B measures a separate source of variation. For each graph, each of ten rollout indices gives a mean over 999,000 distinct ordered pairs. The sample SD of those ten means is computed separately for each graph. The half-width of the band is the average of these ten SDs, plotted symmetrically around zero. The source table contains all 7,200 rollout-index means. Figures S3A and S3B use separate runs of the protocol, recorded on an NVIDIA RTX PRO 4000 Blackwell and an NVIDIA RTX 4000 Ada Generation, respectively. Their ECM values can differ. The one-rollout and ten-rollout experiments also have different random stream handling and SR budgets.

#### Cost convention

For episode length L, number of states N, actions A and branching factor k = 2, the plot uses the following leading-order counts.

| Method | Checkpoint unit | Effective MACs per unit | FLOPs per unit |
| --- | --- | ---: | ---: |
| ECM | episode | L + 2 | 0 |
| VI | all-goal sweep | N²Ak | 2N²Ak |
| SR | episode | 2LN | 4LN |
| Q-learning | episode | 2LN | 5LN |

The ECM convention assigns one effective MAC-equivalent to each binary write, with at most L + 1 state entries and one additional weight entry. Writing a weight to one needs no floating-point arithmetic. The accelerated simulator accumulates temporal-order votes using arithmetic and uses a dense matrix multiplication for VI. The plotted values are algorithmic estimates. They exclude policy extraction, evaluation and simulator overhead. VI has no episode markers. The other curves connect all recorded points with hollow circles at the indicated episode counts.

At ten million episodes in Figure 6A the ECM budget is 220,000,000 MAC-equivalents and the mean path length is about 17.3073 steps. The corresponding Figure S2A success rate is 98.995%. All seven panels were checked against the original numerical summaries.

#### Optional simulations

The `simulation/` directory contains the benchmark functions adapted from `benchmark_core.py`, the original ten-rollout Triton evaluator `gpu_rollouts.py`, and a combined driver based on `run_benchmark.py` and `run_rollout_sd.py`. The driver uses the episode budgets in the archived tables. The historical SR cache extends to 500,000 episodes for Fig5C and ten million for Fig6 and FigS2. The ten-rollout SR runs stop at one million. The Q-learning limit is 500,000 for Fig5C and 100,000 for the larger MDPs. ECM extends to 500,000 and ten million, respectively.

For a small demo, install NumPy, PyTorch and tqdm in a separate environment. The command below ran in about three seconds on CPU with PyTorch 2.2.2, NumPy 1.24.4 and tqdm 4.67.1. It produces `demo/paths_12_1.csv` with eight data rows, two checkpoints for each method on a 12-state graph. This file is separate from the figure inputs.

```bash
python simulation/run.py demo --device cpu --out demo
```

The full simulations require a working Numba installation. The original ten-rollout protocol requires an NVIDIA GPU with CUDA and Triton. The recorded benchmark environment used Python 3.10.20, NumPy 2.2.6, PyTorch 2.11.0+cu128, Triton 3.6.0, Numba 0.67.0, llvmlite 0.49.0 and tqdm 4.67.3. GPU package installation depends on the platform and CUDA driver. Large reruns can be resource-intensive. Output files use exclusive creation so that a previous run cannot be overwritten.

```bash
python simulation/run.py Fig5C --device cuda --out reruns
python simulation/run.py Fig6 --device cuda --out reruns
python simulation/run.py FigS3A --device cuda --out reruns
python simulation/run.py FigS3B --device cuda --out reruns
python cost_panels.py all --data reruns --out rerun_plots
```

Run the simulation commands with the optional dependencies, then run the final plotting command in the standard panel environment. The Fig6 command also provides the input for both S2 panels. The two S3 commands follow the original Philox evaluation streams. Hardware, software versions and GPU reductions can affect rerun values. During preparation of this package, all plots and the CPU demo were run. The full GPU simulations were not repeated.

## examples

### Figure 5D–F. Risks and route frequencies

Each of the 12 states permits two actions with two outcomes each. In D the plotted scale spans the actual input probabilities from 0 to 7.5%. An earlier illustration labeled the upper end as 1%. The simulation uses 7% at state 2 and 7.5% at state 8. The exported table gives transitions, probabilities and the per-state accident risk as a fraction. The node layout is fixed for display. State numbers start at 1.

E and F draw 5,000 exploration episodes of seven transitions with seed 58. Each policy is then tested with 5,000 trials from state 1 to state 3, seed 123 and a 20-transition limit. E uses no safety gating. F weights each episode by `exp(-20 * (1 - safety))`, where safety is the product of survival probabilities over the visits in the episode. Each notebook checks all successful path counts against `data/successful_path_counts.csv`. The table shows the four most frequent successful paths as percentages of all 5,000 trials, and the CSV lists all successful paths.

## safety

### Figure 6C. Safety modulation

The input `data/modulation.csv` contains 130 measurements from the mixed-risk experiment, one per MDP and modulation setting. The two plotted quantities are `capped_length` in transitions and `mean_path_accident` as a probability. Multiply the latter by 100 for percent. The means and sample SDs over ten MDPs agree with `simulation/modulation/summary.csv` at all 13 settings.

| β | Mean length ± SD | Mean accident chance ± SD (%) |
| ---: | ---: | ---: |
| 0 | 27.072404 ± 0.415520 | 0.03111113 ± 0.00474075 |
| 1,000,000 | 32.468531 ± 0.310737 | 0.00677753 ± 0.00163975 |

#### Design

- Seeds 60000–60009 generate ten 1,000-state MDPs. Each action has two distinct possible successors and there are three actions per state. One million uniform random walks of 20 transitions are stored per MDP. Each memory votes for the first action at its start state once per distinct goal visited.
- Development seed 59603 tested six risk assignments separately. In the selected setting, unmodulated calibration rollouts identify the most visited node, assigned 0.3% risk per visit. A further 49 nodes receive 0.001% each. Calibration and evaluation use the graph seed plus 9,000,000 and 8,000,000, respectively.
- Each memory’s safety is the product of survival probabilities over all 21 visits, including repeats. The vote weight is `exp(-beta * (1 - safety))`. The implementation rescales votes by the same positive factor for all actions at each start–goal pair to avoid underflow. The risk map, memories, tie-breaking order and transition draws are fixed across β.
- One rollout is evaluated for each of the 999,000 distinct ordered pairs. Failures count as 100 transitions. Accident probabilities include all visits up to arrival or timeout. Accidents do not terminate a rollout.

#### Optional CPU rerun

Use a separate environment for the original numerical simulation. The instructions below start in the extracted `safety/simulation/modulation/` directory. Python 3.12.16, NumPy 2.5.3, Numba 0.67.0 and llvmlite 0.49.0 were used for the CPU checks. No GPU is required. To use the optional simulation cells in the notebooks, set the environment variable `SAFETY_PYTHON` to the absolute path of this environment’s Python interpreter before starting JupyterLab. The panel environment alone does not include Numba. The standard export uses the supplied numerical data.

```bash
cd "$ECM_RUNS/safety/simulation/modulation"
python3.12 -m venv "$ECM_RUNS/safety-env"
source "$ECM_RUNS/safety-env/bin/activate"
python -m pip install -r requirements.txt
export NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest test_experiment test_evaluate test_stable_votes test_risk_maps
python experiment.py --output rerun --selection traffic --severe-count 1 --severe-probability 0.003
python verify.py rerun/results/replicates.csv
```

All 16 tests passed in 4.6 seconds. A full ten-seed rerun with four CPU threads took 104 seconds, generated about 211 MiB of files and reproduced the original 130-row CSV byte for byte. Timings depend on hardware and thread settings.

The simulation entry point is `experiment.py`. It imports the shared generator and voting routines from `ecm_core.py`, which also contains an older standalone experiment. The main command writes environments, memory banks, policies and seed-level measurements under `rerun/`. It resumes completed seeds. For one seed, add `--seeds 60000` and use a separate output directory. The verification command checks all ten seeds. Running `python verify.py` without arguments checks the archived measurements against their archived summaries.

The separate `development/` directory preserves the pilot settings, code and results. Its script writes directly beside itself, so run it in a copy of the simulation directory. The optional command `python horizon_check.py --directory rerun` checks the endpoint policies at a longer horizon after the main run. The pilot and longer-horizon observations are excluded from Figure 6C.

### Figure 6D. Removal of episodes supporting the first action

The panel uses the first-action intervention from the September 2026 experiment. `data/removal.csv` is the original replicate table, with one row per environment seed and removal percentage. It contains 10,010 rows. At each of the 1,001 levels, the line is the mean of the ten `mean_path_length` values. The band spans one sample standard deviation on either side of the mean.

#### Experiment

Each of ten random environments (seeds 59700–59709) has 1,000 states, three actions per state and two possible successors per action. Exploration uses ten batches of one million uniformly sampled walks, each with 20 transitions. Each episode contributes one vote for its initial action for every distinct state it contains. The script regenerates the environments, action priorities and votes directly from their seeds. Processing one batch at a time avoids storing the full memory bank on disk.

For each of 999,000 distinct ordered start–goal pairs, a fraction of the episodes supporting the original winner is removed, rounding the count down. A change of first action is determined by the vote margin and fixed tie priority. The full-memory policy resumes immediately after step one, including on returns to the start. The implementation uses each pair's exact switching threshold to select between two sampled trajectories at every removal level. The trajectories share the transition random numbers. Every pair contributes its path length, capped at 100 transitions, including timeouts and unchanged actions.

#### Reproduction

Use the same Python 3.12 environment set up above for 6C. No GPU or saved training files are needed. Choose a new output file for each run.

```sh
cd "$ECM_RUNS/safety/simulation/removal"
python -m unittest discover -v
python first_action_paths.py --smoke --out example.csv
python first_action_paths.py --check --out removal_rerun.csv
```

The smoke test uses 24 states and 1,000 episodes. The full command fits all ten environments and checks each outcome in the generated table against the archived measurements to an absolute tolerance of 10⁻¹². Add `--seeds 59700` for one full-size replicate. The extra columns `same_action_percent` and `goal_completion_percent` report first-action agreement and arrival within the horizon.

The recorded mean path length increases from 19.191007 at 0% removal to 20.398425 at 100%.

A complete CPU rerun reproduced all 10,010 rows exactly, including the additional endpoints for first-action agreement and completion. All nine tests passed. The ten full runs took about 70 seconds on the test machine. After the optional safety simulations, run `deactivate` to leave the Python 3.12 environment and reactivate the panel environment before exporting other panels.

## foraging

### Figure S4. Navigation on a grid

A uses seed 42 for five 500-step walks on a reflecting 50 × 50 grid. B–D use a separate sample of 100,000 walks with seed 0. For each site the score is the number of walks that visited it and at least one active target. A walk contributes at most one count per site. The route starts at row 24, column 24, moves greedily to the highest-scoring unvisited neighbor, and drops the first target before the second leg. D shows the natural logarithm of the scores with four active targets. Its CSV reports the counts before transformation. All CSV files preserve the original row and column coordinates. B–D display row r at 49 − r.

The following Python code regenerates the count maps with four and three active targets and checks every entry against the supplied data.

```python
import numpy as np
from foraging_panels import train

with np.load("data/cooccurrence.npz") as saved:
    np.testing.assert_array_equal(train(episodes=100_000, seed=0), saved["scores"])
```

## topology

### Supplementary Figures S5 and S6

Each panel notebook uses the supplied data. Run `python topology_panels.py all` here to produce all ten panels with their source tables.

#### S5. Graph topology

For each of eight graph types, the simulation uses five 100-node graphs with seeds 0–4. In each graph it generates 1,000 walks per start node. The maximum length is the graph diameter multiplied by 1, 2, 3, 4, 6 or 8. The length of each walk is drawn uniformly from one to the maximum, inclusive, using seed 2000 + graph seed. Transitions use seed 1000 + graph seed. Walks prefer unvisited neighbors. If none are available, the weight of an outgoing edge halves for each earlier traversal in the same walk.

Each NPZ file gives the shortest and planned path lengths for all 9,900 distinct ordered pairs at all six settings. The plotter chooses the smallest multiplier attaining the minimum mean length across seeds, counting failures as 101 steps. All pairs succeeded under the selected settings. The CSV gives the frequency of each combination of lengths within each seed.

The graph generators in `simulation/graphs.py` reproduce all 396,000 shortest distances with NetworkX 2.8.7. The default simulation reads these regenerated neighbour lists from `graph_neighbors.json` to preserve tie order across NetworkX releases. The illustrative layouts in `examples.npz` reproduce the original drawing code with NetworkX 2.5. This version generated a slightly different scale-free illustration in S5C. All histograms and means use the measured paths.

To rerun the six-length sweep for panel A, use the commands below. Omit `--panels A` for all eight topologies. The optional `--jit` flag accelerates exploration with Numba.

```sh
python simulation/run_topology.py pairs.jsonl --panels A
python simulation/archive_pairs.py pairs.jsonl rerun
python topology_panels.py FigS5A --data rerun
```

#### S6. Graph size

The 140 final records in `data/scaling_runs.csv` compare the Cognitive Map Learner (CML) and ECM on graphs of 10, 20, 50, 100, 200, 500 and 1,000 nodes. The two methods use the same graph seeds 0–9 and the same evaluation pairs sampled with seed 10000 + graph seed. The planning limit is the number of nodes. S6A measures percentage excess mean length relative to shortest paths on the same successful pairs. S6B measures percent successful. Both panels use the mean and sample SD across seeds, checked against the original three-decimal plotting table. Success bands are capped at 100%.

The simulation follows [Cognitive Map Learner](https://github.com/IGITUGraz/Cognitive-Map-Learner) and the ECM algorithm. It uses PyTorch and SciPy. CUDA is optional. Numerical differences can occur across devices. The scripts default to the full run with ECM walk length equal to graph diameter and one CML trajectory per update.

```sh
python simulation/run_scaling.py --out results_s6
python simulation/archive_scaling.py results_s6 results_s6/scaling_runs.csv
python topology_panels.py FigS6A --data results_s6
python topology_panels.py FigS6B --data results_s6
```

## maze

### Figure S7. Continuous navigation

Run `python maze_panels.py all` here to export separate PDFs, PNGs and CSV source tables. Plotting uses NumPy and Matplotlib. The simulations additionally use PyTorch and SciPy.

#### A and B. Exploration and place cells

The CPU example uses seed 0 for 10,000 walks in Maze 1 and seed 1 for 1,000 place-cell centres. Panel A shows walks 1515, 8590, 8515, 5050 and 1555 (zero-based). Panel B shows each cell's largest response over the 400 positions of walk 5050. Of 1,000 cells, 258 responded. The NPZ also includes the ten wall segments.

#### C. Navigation

The original GPU experiment tested 200 pairs per maze. Maze indices 0–19 seed the exploration walks, and the place-cell centers use the maze index plus one. Panel C follows the original plotting procedure and uses the first 100 pairs from each of the first 20 mazes. Titles report mean ECM length followed by mean Dijkstra length on the same solved pairs. A percentage appears when some trials failed. Each example uses the first pair whose direct path is blocked.

The CSV contains the 2,000 plotted trials. For failures, the distance travelled is excluded from both means. The NPZ preserves all 4,000 trials, the utility fields, gradient arrows, walls and example paths. These results come from a separate run from the CPU illustration in A and B.

#### Repeating the experiments

```sh
mkdir -p rerun
python simulation/regenerate_AB.py rerun/panels_AB.npz
python simulation/run_navigation.py rerun/panel_C.npz
python maze_panels.py all --data rerun
```

The navigation script uses CUDA when available and reuses the archived start and goal coordinates. Pass `--resample` to regenerate mazes and pairs from the original seeds. CPU and CUDA random streams differ. The full run uses 10,000 exploration walks per maze and overlapping windows of 50, 100, 200 and 400 positions. A GPU is recommended. For a small implementation check run `python simulation/run_navigation.py example.npz --cpu --mazes 1 --grid 4`. This uses 16 walks for a single maze and produces only a test archive.

## scaling

### Figure S8. Episodes to reach the navigation criterion

The experiment uses ten connected graphs at each size N = 100, 200, 500, 1,000, 2,000, 5,000 and 10,000. Each exploration episode contains the smallest integer number of transitions greater than or equal to √N. Each graph has 1,000 ordered evaluation pairs with precomputed Dijkstra distances. Evaluation lasts at most 100 steps and failure costs 101. The statistic is the first **observed** checkpoint with mean cost ≤ 1.10 times the Dijkstra mean, up to 5N² attempts. A graph that never qualifies has a missing time. The means and 95% percentile bootstrap intervals are conditional on reaching the target. Of the ten graphs at each size, 6, 6, 9, 10, 10, 10 and 10 met the threshold, respectively. The shared seed 597 and original order across three length rules reproduce the exact 10,000-resample intervals. Only the square-root rule is plotted.

The notebook recalculates first crossings from seven curve CSV files. The per-graph table supplies the comparison rules for the random draw order. The summary table is checked against the new estimates.

#### Optional simulation

Use a Linux machine with a C++17 compiler and CUDA PyTorch. The original evaluation used NVIDIA A40 GPUs. The largest job uses several GB of host and device memory. The `graphs/` directory contains adjacency lists, test pairs, shortest distances and seeds. Tie noise uses PyTorch seed 20261221 + N. The C++ file is the variable-length version from the authors’ run.

```sh
cd "$ECM_RUNS/scaling/simulation"
g++ -O3 -std=c++17 -fPIC -shared walk.cpp -o large.so
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python lengths.py sqrt 100 200 500 1000 2000 5000 10000
```

The resulting curves are stored in the new `sqrt/` directory. From `$ECM_RUNS/scaling`, the following Python code summarizes the rerun in a separate table.

```python
from pathlib import Path
from scaling_panels import summarize

results = summarize(Path("data"), curves=Path("simulation/sqrt"))
results.to_csv("rerun_summary.csv", index=False)
```

## blocking

### Figure S9. Changing risks and blocked nodes

The experiment compares ECM with successor features and generalized policy improvement (SF-GPI) on ten 100-state MDPs. Both agents use the same five million exploration walks of 20 transitions per MDP. The test contexts vary the risk map and block zero, five or ten nodes. An attempted transition into a blocked node leaves the agent at the current node and consumes one step. ECM excludes episodes that contain a blocked node. SF-GPI applies a one-step correction to recorded outcomes of affected actions. This correction is specific to the study. The extracted `simulation/README.md` details the transfer rule, training sweeps and evaluation.

For each of the five draws per MDP, the simulator computes the success and accident probabilities over reachable ordered pairs of distinct open nodes, with a 100-transition limit. Each curve averages the five draws within each MDP, then weights the ten MDPs equally. Bands show one sample standard deviation over the ten MDP means. The `ci95` columns in the optional simulation summary are separate from the plotted SD. The zero weight has a separate tick. Positive weights use a logarithmic axis.

The default notebooks use `data/draws.csv` with 4,200 rows. The full run requires Bash, a little-endian CPU, about 3 GB of free storage, a C++17 compiler and Python 3 with NumPy, SciPy and Matplotlib. The original implementation ran on Apple silicon with Clang, Python 3.8, NumPy 1.24, SciPy 1.10 and Matplotlib 3.5. Run the following in a fresh copy. The script compiles five executables, trains and evaluates the policies, and checks decisions and selected scores independently.

```bash
cd "$ECM_RUNS/blocking/simulation"
bash run.sh
```

Look for one CSV per environment in `results/`, the aggregated `summary.csv` and `per_graph.csv`, and the numerical checks in `verification.txt`. Results in the per-environment files are fractions. The aggregate tables express success and risk as percentages.
