# ECM experimental panels

[Installation and demo](../README.md#installation) · [Methods](METHODS.md) · [Inputs and provenance](panel_index.csv) · [Source data](../Source_Data.zip)

Select a panel below to inspect its notebook. Each runs independently and writes to `panels/outputs/<panel>/`. The table covers 23 main-text and 32 supplementary panels. The PDF and PNG exports use standalone labels and legends. Final figure assembly, the schematics in Figure 1, the hand-drawn illustrations in Figures 4 and 5, the worked voting example in 5G–J and the qualitative comparison in 6E are excluded.

## Notebook directory

| Figure | Experimental notebooks |
| --- | --- |
| 2 | [2A](Fig2A.ipynb) · [2B](Fig2B.ipynb) · [2C](Fig2C.ipynb) · [2D](Fig2D.ipynb) |
| 3 | [3A](Fig3A.ipynb) · [3B](Fig3B.ipynb) · [3C](Fig3C.ipynb) |
| 4 | [4B](Fig4B.ipynb) · [4C](Fig4C.ipynb) · [4E](Fig4E.ipynb) · [4F](Fig4F.ipynb) · [4G](Fig4G.ipynb) · [4H](Fig4H.ipynb) · [4J](Fig4J.ipynb) · [4K](Fig4K.ipynb) |
| 5 | [5C](Fig5C.ipynb) · [5D](Fig5D.ipynb) · [5E](Fig5E.ipynb) · [5F](Fig5F.ipynb) |
| 6 | [6A](Fig6A.ipynb) · [6B](Fig6B.ipynb) · [6C](Fig6C.ipynb) · [6D](Fig6D.ipynb) |
| S1 | [S1A](FigS1A.ipynb) · [S1B](FigS1B.ipynb) · [S1C](FigS1C.ipynb) · [S1D](FigS1D.ipynb) |
| S2 | [S2A](FigS2A.ipynb) · [S2B](FigS2B.ipynb) |
| S3 | [S3A](FigS3A.ipynb) · [S3B](FigS3B.ipynb) |
| S4 | [S4A](FigS4A.ipynb) · [S4B](FigS4B.ipynb) · [S4C](FigS4C.ipynb) · [S4D](FigS4D.ipynb) |
| S5 | [S5A](FigS5A.ipynb) · [S5B](FigS5B.ipynb) · [S5C](FigS5C.ipynb) · [S5D](FigS5D.ipynb) · [S5E](FigS5E.ipynb) · [S5F](FigS5F.ipynb) · [S5G](FigS5G.ipynb) · [S5H](FigS5H.ipynb) |
| S6 | [S6A](FigS6A.ipynb) · [S6B](FigS6B.ipynb) |
| S7 | [S7A](FigS7A.ipynb) · [S7B](FigS7B.ipynb) · [S7C](FigS7C.ipynb) |
| S8 | [S8](FigS8.ipynb) |
| S9 | [S9A](FigS9A.ipynb) · [S9B](FigS9B.ipynb) · [S9C](FigS9C.ipynb) · [S9D](FigS9D.ipynb) · [S9E](FigS9E.ipynb) · [S9F](FigS9F.ipynb) |

## Running individual panels

From the repository root, use `python panels/run_panels.py --plain Fig2C FigS1D` for two selected panels, or `python -m jupyterlab panels` for interactive use. The complete setup and expected demo results are in the [main README](../README.md). If working inside this directory, remove the `panels/` prefix from commands. The local [requirements file](requirements.txt) refers to the version pins at the repository root.

`panel_tools.py` verifies and extracts [resources.zip](resources.zip) into a versioned directory under `_extracted/`. Keep the archive and its [checksum](resources.sha256) together. The notebook variable `data` points to the relevant inputs and `out` to the export directory. You can inspect the extracted path with `python panels/panel_tools.py` from the repository root.

The default mode reproduces the reported plots from simulated data, input examples or stored runs. Some notebooks provide an optional `RUN_EXPERIMENT` cell. Read the corresponding [methods section](METHODS.md) before enabling it. Full reruns can require extra packages, a compiler or GPU resources. The standard CPU environment is sufficient for all default exports.

## Interpretation notes

| Panels | What the numerical files contain |
| --- | --- |
| 2A–D | All four panels use the same 145-edge graph. The original component connections were inferred by replaying the simulation. The layouts use new, seeded projections. C uses 16 transitions per episode. D varies the length from 2 to 25 transitions. Both use a graded width of one quarter of the transition count and an unshifted Dijkstra reference. |
| 3B–C | Graph-level results for ECM and recursive self-improvement (RSI). The two conditions start with the same pool of exploration episodes. |
| 4B–K | The episode bank includes five specified walks. The random baseline uses the eighth draw from seed 0, inferred from the original projection. Decision tables retain votes for every candidate action. |
| 5D–F | The original 5D color scale ends at 1%. The simulation and exported table use per-visit risk up to 7.5% at state 8. E and F report frequencies as a fraction of all 5,000 trials per condition. |
| 6A–B, S2–S3 | Value iteration uses sweeps over a supplied model. The successor representation uses temporal-difference learning. The paper counts a binary ECM write as one effective MAC for comparison. Assigning a weight of one requires no floating-point arithmetic. |
| 6C–D | The two experiments use separate sets of ten environments. C contains 13 modulation settings and D contains 1,001 intervention levels. |
| S1C–D | Tie choices use seed 0. C uses up to eight states, including the start. D varies the maximum number of states. Each graph receives equal weight. Read the paired path lengths together with the success rates in the `_summary.csv` files. |
| S5C | The original illustration and the measured network share 194 of 196 edges. The histogram uses distances on the measured network. |

The [methods guide](METHODS.md) describes the other experiments, including foraging, scaling, continuous mazes and node blockage. The [source-data builder](build_source_data.py) preserves panel identifiers and groups the numerical outputs by figure.
