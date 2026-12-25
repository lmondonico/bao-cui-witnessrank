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


def compare(name, seed, y, ids, split, predictions, budgets):
    pool, val = split["selection"], split["validation"]
    first, second = pool_halves(name, seed, pool)
    batch = calibration_batch(predictions, MODELS, first, ids)
    measured = {m: y[ranked_order(predictions[m], batch, ids)] for m in MODELS}
    ranks = {m: witness_rank(values) for m, values in measured.items()}
    budget = calibrated_budget(ranks, MODELS)
    if budget not in budgets or max(budgets) > len(batch):
        raise ValueError(f"Invalid comparison budgets for {name}, {seed}")
    held_out = {m: y[ranked_order(predictions[m], second, ids)] for m in MODELS}

    # Both the calibration comparison and evaluation use the assigned length.
    row = dict(landscape=name, seed=seed, batch_size=len(batch), budget=budget)
    scores = {b: {m: score(measured[m], b) for m in MODELS} for b in budgets}
    for b, comparisons in scores.items():
        row[f"fixed_{b}"] = selected_outcome(comparisons, held_out, b)
    row["protocol"] = row[f"fixed_{budget}"]
    batch_r2 = {m: r_squared(y[batch], predictions[m][batch]) for m in MODELS}
    row["by_batch_r2"] = selected_outcome(batch_r2, held_out, budget)

    # The fifth model cannot change the batch, budget or original incumbent.
    combined = validation_ensemble(predictions, val, y[val])
    for group, indices in (("pool", pool), ("held_out", second)):
        row[f"ensemble_{group}_r2"] = r_squared(y[indices], combined[indices])
        row[f"best_single_{group}_r2"] = max(r_squared(y[indices], predictions[m][indices]) for m in MODELS)
    new_score = score(y[ranked_order(combined, batch, ids)], budget)
    row["switch"] = new_score > max(scores[budget].values())
    row["ensemble"] = y[ranked_order(combined, second, ids)[:budget]].max()
    row["screen"] = row["ensemble"] if row["switch"] else row["protocol"]
    return row


def matched_outcomes(frame):
    """Exact expectations over all assignments, separately within each dataset."""
    n = len(frame)
    low, remainder = divmod(int(frame.budget.sum()), n)
    even = frame[f"fixed_{low}"]
    if remainder:
        even = ((n - remainder) * even + remainder * frame[f"fixed_{low + 1}"]) / n
    counts = frame.budget.value_counts()
    shuffled = sum(count * frame[f"fixed_{b}"] for b, count in counts.items()) / n
    return frame.assign(even=even, shuffled=shuffled)


def run(name, original):
    ref = original[original.landscape == name]
    budgets = range(int(original.budget.min()), int(original.budget.max()) + 1)
    _, tokens, y, ids = load_dataset(name)
    rows = []
    for seed in SEEDS:
        split = split_indices(name, ids, seed)
        predictions, _ = study_predictions(name, seed, tokens, y, split)
        row = compare(name, seed, y, ids, split, predictions, budgets)
        saved = ref[ref.seed == seed]
        if set(saved.model) != set(MODELS) or len(saved) != len(MODELS):
            raise ValueError(f"Missing or duplicate models for {name}, {seed}")
        if any(not saved[k].eq(row[k]).all() for k in ("budget", "batch_size")):
            raise ValueError(f"Calibration replay failed for {name}, {seed}")
        np.testing.assert_allclose(row["protocol"], saved[saved.chosen].deployed_best.mean(),
                                   rtol=0, atol=1e-12)
        rows.append(row)
    return matched_outcomes(pd.DataFrame(rows))


def main():
    original = pd.read_csv(OUT).query("newcomer.isna()")
    results = pd.concat([run(name, original) for name in LANDSCAPES])
    results.to_csv(CONTROLS, index=False)
    print(results.groupby("landscape").mean().drop(columns="seed").round(5).T)


if __name__ == "__main__":
    main()
