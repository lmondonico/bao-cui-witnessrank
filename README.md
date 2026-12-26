# Witness Rank for Budgeted Model Selection

[Paper](paper_updated/main.pdf) · [LaTeX source](paper_updated/main.tex) · [Results](paper_updated/data/) · [Figures](paper_updated/figures/)

Witness rank counts how many candidates must be tested in a fixed order to improve on a model’s first choice by more than a specified margin. The protocol uses witness ranks on a measured batch to set a common shortlist length, then compares models by the outcomes their shortlists deliver.

The studies cover protein and DNA sequences, battery electrolytes and neural network configurations. See the [dataset descriptions](data/datasets.md), [electrolyte audit](notes/calisol.md) and [network search analysis](notes/lcbench.md).

The [experiments](experiments/) directory contains the study code. Local runs store predictions, splits and checkpoints by study under `experiments/results/`. The [paper data](paper_updated/data/) contain the tables needed to check the findings and redraw the plots without rerunning the experiments.

## Check the saved results

Run from the repository root with Python 3.12. These checks use the included tables without downloading data or fitting models.

```bash
python3.12 -m venv --copies .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r paper_updated/src/lcbench/requirements.txt
python -m unittest discover -s paper_updated/tests -v
python -m paper_updated.tests.verify_measurements
python -m paper_updated.tests.verify_calisol
python -m paper_updated.src.lcbench.report
```

The network report reads the saved scores for all six predictors. It gives held-out R² across 525 splits, the conditional comparisons in Figure 4 and the switching decisions in Table 19. To save the derived tables, append `--export` and a new directory name to the report command.

## Rebuild the figures

Figure 1 is the original workshop schematic. These commands redraw Figures 2–11 from the saved results, producing PDFs for the paper and PNG previews. The [shared plotting style](paper_updated/src/origin_style.py) sets the fonts, axes, ticks and legends.

```bash
python -m paper_updated.src.paper_figures
python -m paper_updated.src.electrolyte_figures
python -m paper_updated.src.decision_figures
```

## Workshop materials

We presented an earlier version, [Hard to Find, Easy to Fool: Witness Rank for Budgeted Scientific Verification](paper/camera_ready.pdf), as an oral at the NeurIPS 2026 AI for Science Workshop. The [poster](poster/main.pdf) and [slides](slides/witness_rank_talk.pdf) accompany that presentation.
