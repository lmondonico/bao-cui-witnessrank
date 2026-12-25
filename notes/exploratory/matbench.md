# Crystal stability screening on Matbench Discovery

This exploratory check uses [Matbench Discovery](https://arxiv.org/abs/2308.14920) to test how quickly a ranking improves on its first choice. It uses published predictions and DFT calculations. No models were refitted and no new materials were measured.

## Finding a better candidate

After the same first choice, following the model for 15 more tests found a witness in 152 of 696 rankings (21.8%). Uniform sampling without replacement gave an exact expectation of 7.9%. The ratio was 2.77. At the margin of 0.05 pool SD, a witness existed in 154 rankings, with median rank two. In most rankings no alternative cleared that margin.

## Choosing a model

We used the four earlier models to set the budget, withholding EquiformerV3+DeNS-MP until comparison. Each of the 174 searches had separate calibration and evaluation pools. In 115 calibration pools all four models already ranked an optimum first, so no finite budget could be estimated. Exhausting those pools used 71,199 of 71,607 calibration evaluations. The other 59 searches required 154 held-out tests, with median budget two.

In all 59 eligible searches the new model led the four earlier models in held-out R². It improved the best shortlisted result once, matched it 56 times and fell short twice. In all 56 ties both sides shared a best shortlisted material. In 55 it was also a pool optimum. The protocol recommended nine switches, all ties. Mean scores were 731.06 meV/atom with calibration and 731.14 with even allocation at equal total cost. These are descriptive results for one benchmark, with little opportunity to improve and a high cost of establishing that no witness exists.

## Reproduction

Run `.venv/bin/python -m notes.exploratory.matbench` from the project root. The [script](matbench.py) downloads six checksum-pinned [benchmark files](https://github.com/janosh/matbench-discovery) into `data/matbench-discovery/raw/` and writes two tables under `results/matbench-discovery/`. Both directories are ignored by Git.

- All five predictors list MPtrj as their training set. Mean held-out R² over the 174 pools was 0.678 for CHGNet, 0.689 for MACE-MP-0, 0.755 for SevenNet-0, 0.757 for ORB v2 MPtrj and 0.840 for EquiformerV3+DeNS-MP.
- We used the benchmark's 215,488 unique prototypes. MACE lacked predictions for 34, leaving 215,454 rows shared by all models. We joined by material ID, retained all complete cases and applied a single permutation with seed 20261225. Consecutive pools of 619 or 620 candidates formed disjoint pairs. The pairs share models and a materials database.
- The quantity maximized is the negative signed energy above the Materials Project reference hull. Each prediction subtracts the model's formation energy from the same composition-specific reference energy, reconstructed as the corrected DFT formation energy minus its signed hull distance. This is a continuous ranking task. It differs from the benchmark's binary stability classification.
- The study uses the same calibration, ordering and equal-cost comparison rules as the network replay. We checked the input hashes, material IDs, eligibility, budgets and selected outcomes independently. A tolerance of 10⁻¹² eV/atom absorbs roundoff when averaging the scores of tied incumbents. Recomputing comparisons in integer microelectronvolts per atom confirmed the counts. The random baseline agreed with a separate hypergeometric calculation.
