# How quickly a ranking improves on its first choice

This exploratory analysis reuses the saved LCBench predictions. The [primary comparison](../../paper_updated/main.pdf) concerns how to allocate tests across searches. Here the budget stays fixed within each search so that we can isolate the effect of candidate order.

## Following the ranking after the first test

We held each model's first choice fixed and compared its next 15 recommendations with 15 configurations sampled uniformly without replacement from the other 615. We computed the exact random probability from the number of qualifying configurations in each pool, as in Appendix A. Each row includes all 2,100 rankings from four predictors, 15 splits and 35 tasks, including cases where no improvement was possible. The median uses only rankings with a witness.

| Required improvement | Rankings with a witness | Median witness rank | Found by test 16 | Expected at random | Difference in percentage points (95% interval) |
|---|---:|---:|---:|---:|---:|
| More than 0.05 pool SD, as in Figure 2 | 1,309 | 3 | 1,021 (48.6%) | 17.0% | +31.6 [25.2, 38.0] |
| Any strict improvement | 1,737 | 3 | 1,482 (70.6%) | 26.5% | +44.1 [36.9, 50.9] |

At the margin used for Figure 2, dividing the observed rate by the exact random expectation gives 2.86483. Intervals use 20,000 paired bootstrap resamples of the 35 tasks. Each resampled task retains all its models and splits.

## Transfer of the calibrated budget

Following the ranking after the first test and choosing the number of tests are separate decisions. On the 491 eligible splits we compared the original budgets with the same lengths randomly reassigned within each task. This control keeps both the calibration data and total cost fixed. We used the exact average over assignments and reselected the model at each length.

The original assignment changed mean best network accuracy by +0.048 percentage points (95% task interval [−0.042, +0.155]). Across the four existing models it changed the rate of finding a strict improvement within budget by −0.51 points [−1.23, +0.20]. These estimates give little evidence that the calibration batch identified which searches would benefit from additional tests.

Against even allocation, the planned comparison gave +0.018 points in best network accuracy [−0.102, +0.148]. The rate of finding a strict improvement was 50.6% with calibrated budgets and 53.0% with even allocation, a difference of −2.41 points [−3.56, −1.37]. These comparisons use zero margin and the assigned budget, unlike the fixed 16-test comparison above.

## Why different predictors often produced the same outcome

Among 218 splits where the ensemble led all four predictors in held-out R², its shortlist improved the best accuracy on 42, matched it on 130 and fell short on 46. In 119 of the 130 ties, a single configuration achieved the best accuracy on the ensemble's shortlist and on every winning incumbent's shortlist. The check requires matching configuration IDs within the same split. Equal scores alone do not count.

The decision to switch uses only the calibration batch. Across all 491 eligible splits, that decision identified 6 of the 97 improvements available on held-out configurations. Of the 27 switches recommended, 6 improved accuracy, 16 left it unchanged and 5 reduced it.

## Reproduction

Run `.venv/bin/python -m notes.exploratory.lcbench` from the project root after [preparing the data and predictions](../../README.md#network-search). The [replay](lcbench.py) checks both witness ranks against the saved audits and compares the reconstructed shortlist outcomes with the saved decisions. It needs no additional fits and writes no results to the manuscript or benchmark directories.
