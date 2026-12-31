# Episodic Cognitive Map (ECM)

How can an agent choose an action for a new goal by recalling earlier episodes? These experiments accompany *Contextual encoding of states and indices for episodic memories make goal-directed action selection flexible, transparent, and efficient* by Yukun Yang and Wolfgang Maass.

**[Start with Figure 4](Figure4.ipynb)** · [Figure 1 schematic](figure1.pdf) · [Methods and seeds](METHODS.md) · [Panel index](panel_index.csv) · [Source data](Source_Data.zip)

The 14 self-contained notebooks cover 61 panels in the paper and six panels from an additional experiment with blocked nodes. Each notebook includes its plots, simulation code and any compiled kernels it uses. Choose **Restart Kernel and Run All Cells** to regenerate the results. No other notebooks or downloaded datasets are required.

The [nine-method benchmark](Figure6AB_S2_S3_S9-S12.ipynb) generates Figure 6A–B and the related supplementary figures from one set of policies. Figures S9–S12 compare the two variants of ECM, SR, Q and VI, respectively. The plots use SR for TD-SR and SR\* for MC-SR. [Figure 5C–F](Figure5CDEF.ipynb) measures how closely ECM approaches the optimal mean path length on 100-state MDPs and shows how safety gating changes routes in a 12-state example.

## Find an experiment

| Panels | Notebook | Kernel and hardware | Elapsed time |
| --- | --- | --- | ---: |
| 2A–D | [Graph representations and navigation](Figure2.ipynb) | Base · CPU | 36 s |
| 3A–C | [Recursive self-improvement](Figure3.ipynb) | Base · CPU, C++17 | 1 min 48 s |
| 4B–C, E–H, J–K | [Context-dependent recall and detours](Figure4.ipynb) | Base · CPU | 5 s |
| 5C–F | [ECM performance and risk-sensitive routes](Figure5CDEF.ipynb) | GPU · PyTorch, CPU | 41 s |
| 6A–B, S2A–D, S3A–D, S9–S12 | [Performance and computational cost](Figure6AB_S2_S3_S9-S12.ipynb) | Base · CPU, C++17 | See notebook |
| 6C | [Safety modulation](Figure6C.ipynb) | Safety · CPU, Numba | 2 min 4 s |
| 6D | [Removing episodes supporting the first action](Figure6D.ipynb) | Safety · CPU, Numba | 1 min 31 s |
| S1A–D | [Directed graphs](FigureS1.ipynb) | Base · CPU | 20 s |
| S4A–D | [Foraging with multiple targets](FigureS4.ipynb) | Base · CPU | 6 s |
| S5A–H | [Eight graph topologies](FigureS5.ipynb) | GPU environment · CPU, Numba | 1 min 51 s |
| S6A–B | [ECM and CML across graph sizes](FigureS6.ipynb) | GPU · PyTorch | 23 min 13 s |
| S7A–C | [Continuous mazes](FigureS7.ipynb) | GPU · CPU, C++17 and CUDA | 2 min 51 s for A–C |
| S8 | [Episode count versus graph size](FigureS8.ipynb) | GPU · CUDA, GNU C++17 | 2 min 46 s |
| Additional A–F | [Transfer with blocked nodes](BlockedNodes.ipynb) | Base · CPU, C++17 | 4 min 13 s |

Times are rounded wall-clock measurements from full runs, including plotting. Some experiments ran concurrently. They are indicative only. The table excludes hand-drawn schematics, presentation annotations and the qualitative comparison table.

## Install and run the demo

The base environment was tested with CPython 3.10.18 on macOS 15.6. A Linux or macOS terminal, Python and Git are sufficient for the demo. Allow roughly 2–10 minutes for the base installation with prebuilt wheels, depending on download speed. You can also download and extract the repository ZIP from GitHub and start at the virtual environment step.

```bash
git clone https://github.com/superrrpotato/Episodic-Cognitive-Map-ECM.git
cd Episodic-Cognitive-Map-ECM
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m jupyterlab
```

Open [Figure4.ipynb](Figure4.ipynb) in JupyterLab with the base Python kernel and run all cells. The notebook builds the 20-episode memory bank, calculates every action vote and displays eight plots. No input download is needed. The expected routes are

| Condition | Route |
| --- | --- |
| 4G, context A | 1 → 8 → 9 → 2 |
| 4H, context B | 1 → 6 → 11 → 2 |
| 4J, all nodes available | 6 → 11 → 2 |
| 4K, node 11 blocked | 6 → 3 → 12 → 2 |

Open `Fig4G/Fig4G_decisions.csv` in the printed run directory. Filter for `chosen = 1` to see the winning action at each step. For the first step, node 8 receives three votes and node 6 receives two.

## Run the remaining notebooks

Start JupyterLab in the base environment. The two additional kernels below are separate environments. Register each on the machine where JupyterLab runs. The notebooks specify the matching kernel. Check the kernel name in JupyterLab before starting a full run. For GPU work, use a Linux machine with a compatible NVIDIA driver. Allow additional installation time for CUDA packages.

### CPU simulations with compiled code

Figures 3, 6A–B, S7 (noise comparison) and the blocked-node experiment compile their inline C++17 sources with `c++`. The macOS runs used Apple Clang 17.0.0. To select another compiler, set `CXX` before starting JupyterLab. Set `RSI_WORKERS`, `ECM_WORKERS` or `BLOCKING_WORKERS` to limit parallel jobs in Figure 3, Figure 6A–B or the blocked-node experiment, respectively. The benchmark and the blocked-node experiment each need a little-endian machine and about 3 GB of free storage per run.

The benchmark evaluates 2,440 policies, each on ten repeats of 999,000 distinct ordered start–goal pairs. To check the learning and preprocessing costs independently, run the optional counter audit at the end of the notebook. It retrains Q\* with cached targets and verifies the selected actions against the saved policies.

For 6C and 6D, the safety environment used CPython 3.12.16 on macOS with four Numba threads. Register the kernel from the repository root in another terminal.

```bash
python3.12 -m venv .venv-safety
.venv-safety/bin/python -m pip install -r requirements-safety.txt
.venv-safety/bin/python -m pip check
.venv-safety/bin/python -m ipykernel install --user --name ecm-safety --display-name "ECM safety"
```

### CUDA and accelerated graph simulations

The Linux runs used the CUDA 12.8 build of PyTorch. Figure 5C ran on an NVIDIA RTX PRO 4000 Blackwell. The other GPU runs used an NVIDIA A40 per job, CPython 3.10.20 and GNU C++ 14.2.0. S5 uses the same packages but runs on CPU. S8 needs a C++17 compiler and several GB of host and device memory. For S8 allow at least 16 GB of system memory and 12 GB of GPU memory. Larger batches or concurrent runs can require more.

```bash
python3.10 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv-gpu/bin/python -m pip install -r requirements-gpu.txt
.venv-gpu/bin/python -m pip check
.venv-gpu/bin/python -m ipykernel install --user --name ecm-gpu --display-name "ECM GPU"
```

## Outputs and interpretation

Each run creates a new `outputs/<notebook name>/run-*/` directory. Rerunning leaves earlier directories intact. Panel directories contain CSV tables. The benchmark saves the PDF and PNG for each group of related panels at the run root and stores rollout totals, intermediate policy tables and generated sources in `data/`. Other notebooks save the plots with their panel tables.

[Source_Data.zip](Source_Data.zip) contains a guide and one CSV per figure for Figures 2–6 and S1–S12, plus `BlockedNodes.csv` for the additional experiment. Filter `panel_id` for the panel and `table_id` for the measurement or supporting table. The `benchmark/` folder holds 24,400 rollout totals, 244 summaries and 2,570 operation counts. Its `ecm_decision_depth.csv` reports the number of rounds and sequential steps used by ECM\* at all 30 exploration budgets (Supplementary Information, Section J). The `planning_noise/` folder contains the additional CPU experiment in Figure S7, including 22,000 trials. The notebooks never read this archive.

- Figures 1 and 4 use the same 12-node graph with 13 edges. Node 10 is connected only to node 7.
- Figure 2 uses one connected graph for all four panels. Seven links joining components were inferred from the earlier curves because the original choices were unrecorded. In C and D, unsuccessful trials count as 32 steps. The Dijkstra reference is the mean shortest path length of 4.77576.
- Figure 4 retains five explicitly specified example walks. The routes are computed by voting.
- Figure 5C saves the 16 plotted means in `Fig5C.csv` and all 160 measurements in `Fig5C_runs.csv`. The notebook also packages the plots and tables for C–F in `Figure5C-F.zip`.
- In Figure 5D, the per-visit accident probability ranges from 0% at state 3 to 7.5% at state 8.
- In S5C the original illustration shares 194 of 196 edges with the measured graph. The notebook draws the measured graph.
- Each action must be selected within 50 sequential computational steps under full parallelization. ECM\* uses at most 23 propagation rounds per decision (49 steps). After one million trajectories per environment, it averages 11.83 rounds or 26.66 steps per decision.
- VI and VI\* checkpoints count planning horizons. MaxP counts settled ordered pairs. ECM, SR and Q-learning variants count 20-transition walks. The horizontal axes measure learning or preprocessing before the goal is given. One logical ECM write counts as one MAC equivalent and zero FLOPs.
- In S1C–D the horizontal Dijkstra reference averages over all reachable ordered pairs, while ECM lengths use pairs solved unaided within 64 moves. The tables also report success rates and shortest paths on the same solved pairs for direct comparisons. S7C shows examples from Mazes 16 and 10. The source data retain all 100 evaluation pairs per maze. A separate seed controls the fallback for a zero heading.

The [methods](METHODS.md) give the sampling protocols, seeds, failure penalties, denominators and uncertainty estimates. Device-specific random streams, floating-point ties and library versions can change individual trials. Each printed run directory contains the measurements for that execution.

### Comparison with the manuscript

The plots and source data in this revision were generated together. The benchmark comparison uses the current manuscript data. S6, S7C and the blocked-node experiment compare with earlier runs at matching graph sizes or test conditions. The values in the notebooks have no post hoc curve shifts.

| Panels | Comparison |
| --- | --- |
| 5C | All 16 means and sample SDs match the curve in the manuscript. After one million trajectories per MDP (21 million MAC equivalents), ECM averaged 16.17 steps against an optimum of 14.92. |
| 6A–B, S2–S3, S9–S12 | All 24,400 integer rollout records match the manuscript experiment. Across 244 checkpoints, averaging ten repeats changed the mean length by at most 0.0227 steps relative to using the first repeat. |
| S6A–B | ECM results matched. CML means changed by up to 2.222 percentage points in excess length and 0.166 percentage points in success. |
| S7C | Both runs solved 1,979 of 2,000 pairs. The mean ECM length on successful trials changed from 4.4526 to 4.4464. |
| Blocked nodes | ECM results matched. The largest change in the mean SF-GPI length was less than 0.00011 steps. |

## Cite and report issues

See [CITATION.cff](CITATION.cff) for the software citation and the [MIT license](LICENSE) for reuse. Third-party packages retain their own licenses. Record the exact revision with `git rev-parse HEAD`. When [reporting an issue](https://github.com/superrrpotato/Episodic-Cognitive-Map-ECM/issues), include the notebook name, revision, Python and package versions, hardware and the first failing cell.
