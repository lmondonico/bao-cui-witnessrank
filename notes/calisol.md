# Reproducing the electrolyte results

The eight models predict ionic conductivity. Table 16 reports how accurately they predict log conductivity for 1,028 held-out CALiSol-23 records. The laboratory study compares how they rank [nine measured formulations](../paper_updated/data/calisol/lab_inputs.csv). PerForm’s R² of 0.986 on the benchmark is distinct from its performance on those nine formulations.

## Check the paper

After the [standard setup](../README.md#check-the-saved-results), run these commands from the project root.

```sh
python -m paper_updated.tests.verify_calisol
python -m paper_updated.tests.verify_measurements
```

The first command checks the splits, then recomputes the test scores from all 40 sets of [predictions](../paper_updated/data/calisol/test_predictions.csv). It checks the mean prediction for each test ID against the values used for the parity plots. The second checks the table entries and rebuilds the lab summaries from the 360 individual predictions. These checks need no network access. The original eight training pipelines and their weights are outside this repository.

The common test set is fixed across folds. For each model, average the five predictions of log10 conductivity in mS/cm for each test record, then compute R² over the 1,028 records. Table 16 also reports the mean and sample standard deviation of five individual fold scores. For the laboratory comparison, convert each prediction to mS/cm before averaging across folds. Each measured value enters the comparison once.

## Trace the data

[Paolo de Blasio and colleagues](https://doi.org/10.1038/s41597-024-03575-8) released [CALiSol-23 v1](https://doi.org/10.11583/DTU.24559960.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [benchmark extract](../paper_updated/data/calisol/benchmark.csv) contains the 10,280 rows used by the [PerForm study](https://arxiv.org/abs/2612.02688), with the original source indices, split assignments and fit order. Temperatures are in Celsius. Components are encoded as SMILES and amounts, and the target is log10 conductivity. To check the targets, temperature conversion, concentration, units and solvent amounts against the original release, run

```sh
mkdir -p data/calisol/raw
curl --fail --location https://ndownloader.figshare.com/files/43151344 -o data/calisol/raw/v1.csv
python -m paper_updated.tests.verify_calisol --source data/calisol/raw/v1.csv
```

A validation fold of zero marks the common test set. In each of folds 1 through 5, the matching rows form the validation set and the other nonzero rows form the training set. All 95 combinations of salt and solvents in the test set appear among the 9,252 development records. Of the 1,028 test rows, 687 share a composition key with at least one development record. The key groups components and amounts across temperatures. Four rows match every input field.
