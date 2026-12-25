# Neural network search on LCBench

The [paper](../paper_updated/main.pdf) uses 15 splits on each of 35 classification tasks. The [saved scores](../paper_updated/data/lcbench/) cover all 525 splits. The protocol assigned a shortlist length on 491 splits where at least one original model had a finite witness rank on the calibration batch.

## Finding an improvement

For each of the four original predictors, we held its first choice fixed and compared its next 15 recommendations with 15 configurations sampled uniformly without replacement from the remaining 615. At a margin of 0.05 pool standard deviations, the ranking found an improvement in 1,021 of 2,100 cases (48.6%). The exact probability under random sampling averaged 17.0%. Both rates include cases where no improvement was possible.

Appendix H counts any strict gain in accuracy. The [successive witness ranks](../paper_updated/data/lcbench/records.csv) use the same order throughout. The first witness beats the initial choice and the second beats the first witness. Subtracting the two ranks on the 1,191 rankings with both gives a median of six additional tests.

## Reading Figure 4b and Table 20

Figure 4b includes only splits where the new predictor led all four original models in held-out R². The ensemble and TabICLv2 met this condition on 218 and 438 splits, respectively. The two shortlists contained a common best configuration in 119 of the ensemble’s 130 ties and 166 of TabICLv2’s 191 ties.

Table 20 compares the decision to switch on all 491 eligible splits. It uses the same incumbent, batch and shortlist length for both new predictors. The last two rows report changes in mean accuracy in percentage points, weighting the 35 tasks equally.

## Reproduce the network results

The [standard checks](../README.md#check-the-saved-results) summarize the included tables. To rebuild the results from the recorded network runs, use a fresh checkout and the same environment. Fitting stops if the original predictions already exist.

```sh
python -m paper_updated.src.lcbench.data
python -m paper_updated.src.lcbench.fit --workers 4
python -m paper_updated.src.lcbench.score
python -m paper_updated.src.lcbench.records
python -m paper_updated.src.lcbench.analysis
python -m paper_updated.tests.verify_lcbench
```

### Pretrained predictor

After fitting the four original predictors and their ensemble, install the optional TabICL package and download the [regressor weights](https://huggingface.co/jingang/TabICL). The fit checks the weights and uses the original splits. Each run writes to a new directory.

```sh
python -m pip install tabicl==2.2.1
mkdir -p data/tabicl/raw experiments/results/lcbench
curl --fail --location https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt -o data/tabicl/raw/tabicl-regressor-v2-20260212.ckpt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
run=$(mktemp -d experiments/results/lcbench/tabicl.XXXXXXXX)
python -m paper_updated.src.lcbench.fit_tabicl "$run/raw" --workers 4
python -m paper_updated.src.lcbench.score_tabicl "$run/raw" "$run/splits.csv" --verify
```

Each prediction file contains configuration IDs, query indices and predictions in the order of the validation, calibration and held-out pools. The scorer verifies the original decisions before comparing the new predictor with the incumbent. Verification checks each decision and compares the numerical columns against the published split records.
