# Scaling Closed-Loop Feature Channel Configuration with LLMs

Reproduction package for the [companion paper](https://arxiv.org/abs/2607.20516). This repository reproduces the statistical analysis of one archived search trajectory. It does not retrain the language model or generate new candidates.

## Reproduce the paper

The eight [manuscript figures](figures/) are available as vector PDFs. To regenerate them, install LaTeX with Computer Modern, T1 fonts and the `type1cm` and `type1ec` packages (e.g. TeX Live with `cm-super`). Check that `latex` is on your PATH. Use a fresh Python 3.11 environment for the statistical analysis. From the repository root:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

This command reads the sanitized records, recomputes the cohort, statistics and parameter-budget comparisons, and renders eight figures under `results/figs/`. Figures 6 through 8 use the saved measurements in `data/reference/` by default. No GPU, checkpoints, or CIFAR download is required.

For the manuscript layout, use `requirements-render.txt` instead of `requirements.txt` in a separate Python 3.14.4 environment with TeX Live 2026, then run `python reproduce.py`. The Python 3.11 environment can produce minor differences in label placement. The manuscript PDFs were compared at 300 dpi using the rendering environment. The `--figure-dir` option selects a different output directory.

| Paper | Output in `results/` | Check |
|---|---|---|
| Table 1, Figure 1 | `rrpr_cycle_accounting.csv` | 2,000 proposals, 462 verified evaluations in A0 through A7 |
| Table 2, Figure 2 | `rrpr_cycle_accuracy.csv`, `trend_tests.csv` | Cycle means between 0.2107 and 0.2203 |
| Sections 5 and 6, Figure 3 | `timing.csv`, `budgets.csv` | 7.37 hours of recorded evaluations, cumulative parameter limits in millions |
| Table 3, Figures 4 and 5 | `top_models.csv`, `width_groups.csv`, `depth_winners.csv`, `layers.csv` | A6/B190: 0.3676; 193 models with at least one non-power-of-two width |
| Figures 6 through 8 | `figs/fig6_resolution.pdf`, `figs/fig7_prediction.pdf`, `figs/fig8_controls.pdf` | Low-resolution share vs. accuracy: Spearman correlation 0.477 |

## Recompute network measurements

The optional command below executes the archived, generated Python model definitions. Review them first and use an isolated environment. The CPU analysis reconstructs all networks, runs a dummy input through each one, verifies parameter counts and widths, recomputes the resolution statistics, predictive models and confound checks, and compares the resulting CSV files with the archived references.

```sh
python -m pip install -r requirements-full.txt
python reproduce.py --extract
```

`matched_structure.csv` is an additional descriptive check. It compares the top score from each width class within groups sharing convolution count, kernel, stride and resolution sequences, pooling, batch size, learning rate, momentum, transformation and selected training-code flags. Model sizes and other details can still differ. Neither matching nor comparing maxima establishes a causal effect of width.

## Trace a result

`data/inventory.csv` records all 2,250 attempts. `ERRFILE` indicates a recorded failure; raw traces, machine paths, identifiers and prompts are omitted. `accounting.csv` includes interrupted cycle A8 for auditing only. `data/proposals.csv` contains the verified A0 through A7 architectures, with channel sequences in convolutional layer order.

For example, `data/models/A6/B190/` contains the proposed network (`new_nn.py`), one-epoch accuracy and duration in nanoseconds (`1.json`), evaluation settings (`eval_info.json`) and proposal overrides (`proposal.json`). Some training diagnostics also appear in evaluation inputs and are used only for sensitivity analysis.

**Interpreting Figure 3.** Section 7 reconstructs proposed architectures by applying `proposal.json` over the recorded evaluation settings. The accuracy comes from the actual one-epoch evaluation. Two programs multiply their layer widths by `exp_ratio` and have different proposed and evaluated channel counts:

| Candidate | Proposed / evaluated ratio | Proposed parameters (plotted) | Parameters reconstructed from evaluation settings |
|---|---:|---:|---:|
| [A6/B150](data/models/A6/B150/) | 2 / 4 | 118,896,484 | 475,295,332 |
| [A7/B142](data/models/A7/B142/) | 1 / 4 | 29,760,484 | 475,295,332 |

The evaluation settings for these two networks used the reference value of 4. The plotted parameter counts are not the sizes of the evaluated networks for these two points. Neither point lies on the observed Pareto frontier.

Each cycle has 250 generation attempts. The [nn-dataset epoch limit](https://github.com/ABrain-One/nn-dataset/blob/07706d90ba8060a1fc3d094fa499ed2d930c9553/ab/nn/util/Const.py#L73) defaults to 30 minutes. Recorded times cover verified one-epoch evaluations only, not the complete search. Independent searches with [NNGPT](https://github.com/ABrain-One/nn-gpt) can produce different programs and scores.
