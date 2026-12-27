# Episodic Cognitive Map (ECM)

How can an agent choose its next action for a new goal by recalling episodes of earlier exploration? This repository contains the simulations, numerical records and figure notebooks for *Contextual encoding of states and indices for episodic memories make goal-directed action selection flexible, transparent, and efficient* by Yukun Yang and Wolfgang Maass.

**[Browse the 55 notebooks](panels/README.md#notebook-directory)** · [Experimental methods](panels/METHODS.md) · [Source data](Source_Data.zip) · [Panel index](panels/panel_index.csv)

Each notebook generates one experimental panel. The quickest way to see ECM in action is [Figure 4G](panels/Fig4G.ipynb), which computes a route from stored episodes and shows which actions received votes. [Figure 6A](panels/Fig6A.ipynb) illustrates how the paper compares computational cost across algorithms.

## Installation

The tested environment uses CPython 3.10.18 on macOS 15.6 with the versions in [requirements.txt](requirements.txt). The standard exports run on a CPU. Allow about 30 MB for extracted inputs and generated outputs in addition to the repository and Python environment. For a fresh install with prebuilt wheels, budget roughly 2–10 minutes, depending on the network and package cache. This is an estimate.

From a terminal on macOS or Linux, run

```bash
git clone https://github.com/superrrpotato/Episodic-Cognitive-Map-ECM.git
cd Episodic-Cognitive-Map-ECM
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python panels/verify.py
```

Alternatively, download the repository ZIP from **Code → Download ZIP**, extract it and start at the virtual environment step in the extracted directory. The verification command checks notebook structure, the panel index, input files and the archive checksum.

## Run a demo

From the repository root, run

```bash
python panels/run_panels.py --plain Fig4G Fig6A
```

Look in `panels/outputs/Fig4G/` and `panels/outputs/Fig6A/`. Each contains a PDF, PNG and numerical CSV files.

| Panel | Expected result |
| --- | --- |
| [4G](panels/Fig4G.ipynb) | In context A the route is 1 → 8 → 9 → 2. In `Fig4G_decisions.csv`, filter for `chosen = 1` to see the selected actions and their votes. |
| [6A](panels/Fig6A.ipynb) | `Fig6A.csv` contains 750 records. For ECM at 10 million episodes the mean capped path length is 17.3073 steps across ten environments. The cost is 220 million effective multiply–accumulate operations under the paper’s counting convention. |

The first run extracts the bundled data and may build a font cache. Figure 6A took about 12 seconds on first use and 1 second on subsequent runs in the test environment. All 55 exports took about 75 seconds sequentially. These CPU timings cover the default exports, including analysis of stored experiment records. Full simulations have separate runtimes and hardware requirements.

## Reproduce the figures

Open the [notebook directory](panels/README.md#notebook-directory) to select a panel. For interactive use, run `python -m jupyterlab panels`, open the corresponding notebook and choose **Run All Cells**. Each notebook works independently. To run every panel in separate Python processes, verify the numerical results and rebuild the source tables, use

```bash
python panels/run_panels.py --plain
python panels/verify.py --outputs
python panels/build_source_data.py
```

Omit `--plain` to run with Jupyter kernels. Repeated runs overwrite the selected panels’ generated files. The final command regenerates `Source_Data.zip` from the default exports and supporting records.

Some notebooks simulate an experiment directly. Others use stored trials so the plots can be reproduced without repeating expensive training. The [index](panels/panel_index.csv) identifies each input and implementation. The [methods guide](panels/METHODS.md) covers seeds, units, uncertainty, optional simulation commands and additional environments, including C++17 and CUDA where needed. Manually drawn schematics and the qualitative comparison table are outside the notebook set.

## Data and interpretation

[Source_Data.zip](Source_Data.zip) contains a CSV for each of Figures 2–6 and S1–S9, with identifiers for panels and supporting tables. [resources.zip](panels/resources.zip) contains the inputs, trial records and supporting simulation programs. The standard exports run offline after installation. No external dataset download is needed.

- **Figure 2** uses one connected graph for all four panels. The two projections are seeded reconstructions. The performance sweeps follow the manuscript Methods and use the exact mean shortest path length of 4.77576 steps, rounded here for display.
- **Figure S1** compares path lengths on the pairs solved by ECM within 64 moves. Interpret these conditional means together with the success rates in the summary tables.
- **Figures 5D and S5C** have differences between the original illustrations and simulation inputs. The [panel notes](panels/README.md#interpretation-notes) identify the affected values and which records the code uses.

## Citation and license

Use [CITATION.cff](CITATION.cff) for the software citation. Record the exact revision with `git rev-parse HEAD` when reporting results. The software is distributed under the [MIT License](LICENSE). Third-party software retains its own terms. For questions or reproducibility issues, [open an issue](https://github.com/superrrpotato/Episodic-Cognitive-Map-ECM/issues) with the panel ID, revision, Python version and command you ran.
