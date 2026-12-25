# Hard to Find, Easy to Fool

[Witness Rank for Budgeted Model Selection](paper_updated/main.pdf) · [LaTeX source](paper_updated/main.tex) · [Results](paper_updated/data/) · [Figures](paper_updated/figures/)

Witness rank counts how many candidates must be tested in a fixed order to improve on a model’s first choice by more than a specified margin. The protocol uses witness ranks on a measured batch to set a common shortlist length, then compares models by the outcomes their shortlists deliver.

The paper covers protein and DNA sequences, battery electrolytes and neural network configurations. The [network analysis](notes/exploratory/lcbench.md) explains why different predictors often led to the same network in Figure 4. A separate [Matbench Discovery check](notes/exploratory/matbench.md) explores crystal stability screening.

## Check the saved results

Run from the repository root with Python 3.12. These checks use the included tables without downloading data or fitting models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r paper_updated/src/lcbench/requirements.txt
python -m unittest discover -s paper_updated/tests -v
python -m notes.reproduction.checks.verify_measurements
python -m paper_updated.src.lcbench.report
```

## Network search

To reproduce the network comparison from recorded LCBench runs, download the data and fit the five predictors once. The scoring commands rebuild the result tables.

```bash
python -m paper_updated.src.lcbench.data
python -m paper_updated.src.lcbench.fit --workers 4
python -m paper_updated.src.lcbench.score
python -m paper_updated.src.lcbench.records
python -m notes.exploratory.lcbench
python -m notes.reproduction.checks.cost_check
python -m notes.reproduction.checks.verify_lcbench
```

The [original study](paper/camera_ready.pdf), [poster](poster/main.pdf) and [talk](slides/witness_rank_talk.pdf) accompany the NeurIPS 2026 AI for Science workshop paper. The original [datasets](data/datasets.md) and [experiments](experiments/) remain available.
