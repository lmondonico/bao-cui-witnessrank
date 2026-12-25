"""Retrospective controls for the four-model comparison in Appendix E.

Run .venv/bin/python -m paper_updated.src.selection_controls from the repository root.
The original selection results supply the total test counts and replay checks.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from experiments.audits.common import MODELS, SEEDS, load_dataset, ranked_order, split_indices
from paper_updated.src.model_selection import (
    LANDSCAPES, OUT, calibrated_budget, calibration_batch, pool_halves, r_squared, score, witness_rank,
)
from paper_updated.src.score_scale import study_predictions

CONTROLS = OUT.with_name("selection_controls.csv")


def validation_ensemble(predictions, validation, labels):
    x = np.column_stack([predictions[m] for m in MODELS])
    model = LinearRegression(positive=True).fit(x[validation], labels)
    return model.predict(x)


def selected_outcome(scores, held_out, budget):
    best = max(scores.values())
    return np.mean([held_out[m][:budget].max() for m in scores if scores[m] == best])


def compare(name, seed, y, ids, split, predictions):
    pool, val = split["selection"], split["validation"]
    first, second = pool_halves(name, seed, pool)
    batch = calibration_batch(predictions, MODELS, first, ids)
    measured = {m: y[ranked_order(predictions[m], batch, ids)] for m in MODELS}
    ranks = {m: witness_rank(values) for m, values in measured.items()}
    budget = calibrated_budget(ranks, MODELS)
    if not 1 <= budget <= len(batch):
        raise ValueError(f"Invalid comparison budget for {name}, {seed}")
    held_out = {m: y[ranked_order(predictions[m], second, ids)] for m in MODELS}

    # Both the calibration comparison and evaluation use the assigned length.
    row = dict(landscape=name, seed=seed, batch_size=len(batch), budget=budget)
    scores = {m: score(measured[m], budget) for m in MODELS}
    row["protocol"] = selected_outcome(scores, held_out, budget)
    batch_r2 = {m: r_squared(y[batch], predictions[m][batch]) for m in MODELS}
    row["by_batch_r2"] = selected_outcome(batch_r2, held_out, budget)

    # The fifth model cannot change the batch, budget or original incumbent.
    combined = validation_ensemble(predictions, val, y[val])
    for group, indices in (("pool", pool), ("held_out", second)):
        row[f"ensemble_{group}_r2"] = r_squared(y[indices], combined[indices])
        row[f"best_single_{group}_r2"] = max(r_squared(y[indices], predictions[m][indices]) for m in MODELS)
    new_score = score(y[ranked_order(combined, batch, ids)], budget)
    row["switch"] = new_score > max(scores.values())
    row["ensemble"] = y[ranked_order(combined, second, ids)[:budget]].max()
    row["screen"] = row["ensemble"] if row["switch"] else row["protocol"]
    return row


def run(name, original):
    ref = original[original.landscape == name]
    _, tokens, y, ids = load_dataset(name)
    rows = []
    for seed in SEEDS:
        split = split_indices(name, ids, seed)
        predictions, _ = study_predictions(name, seed, tokens, y, split)
        row = compare(name, seed, y, ids, split, predictions)
        saved = ref[ref.seed == seed]
        if set(saved.model) != set(MODELS) or len(saved) != len(MODELS):
            raise ValueError(f"Missing or duplicate models for {name}, {seed}")
        if any(not saved[k].eq(row[k]).all() for k in ("budget", "batch_size")):
            raise ValueError(f"Calibration replay failed for {name}, {seed}")
        np.testing.assert_allclose(row["protocol"], saved[saved.chosen].deployed_best.mean(),
                                   rtol=0, atol=1e-12)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    original = pd.read_csv(OUT).query("newcomer.isna()")
    results = pd.concat([run(name, original) for name in LANDSCAPES])
    results.to_csv(CONTROLS, index=False)
    print(results.groupby("landscape").mean().drop(columns="seed").round(5).T)


if __name__ == "__main__":
    main()
