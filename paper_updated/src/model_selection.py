"""Retrospective model selection with the protocol on TF-Bind-8, TrpB and GB1.

Each selection pool is split in half. The protocol calibrates on a batch built from one half and the chosen
model is deployed on the other. Validation R^2, on all validation labels or on 16 random ones, is the baseline.
The conservative surrogate is refitted with training-set standardization for this study only.
Run from the repository root: .venv/bin/python -m paper_updated.src.model_selection
"""

import numpy as np
import pandas as pd

from experiments.audits.common import (
    MODELS, SEEDS, TOLERANCE, load_dataset, ranked_order, split_indices, stable_seed,
)
from experiments.paths import ROOT
from paper_updated.src.score_scale import study_predictions

LANDSCAPES = ("tf_bind_8", "trpb", "gb1")
TOP_K = 4
LABELS = 16
DRAWS = 500
OUT = ROOT / "paper_updated" / "data" / "model_selection.csv"


def witness_rank(values):
    better = np.flatnonzero(values > values[0] + TOLERANCE)
    return int(better[0] + 1) if len(better) else None


def score(values, budget):
    return tuple(np.sort(values[:budget])[::-1])


def r_squared(truth, predicted):
    return 1.0 - np.sum((predicted - truth) ** 2, axis=-1) / np.sum((truth - truth.mean()) ** 2)


def sampled_r_squared(truth, predicted, seed):
    rng = np.random.default_rng(seed)
    draws = np.stack([rng.choice(len(truth), LABELS, replace=False) for _ in range(DRAWS)])
    return np.stack([r_squared(truth[d], predicted[:, d]) for d in draws])


def pool_halves(name, seed, selection):
    pool = np.random.default_rng(stable_seed("model_selection", name, seed)).permutation(selection)
    return np.sort(pool[: len(pool) // 2]), np.sort(pool[len(pool) // 2:])


def calibration_batch(predictions, existing, calibration, ids):
    return np.unique(np.concatenate(
        [ranked_order(predictions[model], calibration, ids)[:TOP_K] for model in existing]
    ))


def calibrated_budget(ranks, existing):
    found = [ranks[model] for model in existing if ranks[model] is not None]
    if not found:
        raise ValueError("No finite witness ranks. Enlarge the calibration batch.")
    return int(np.ceil(np.mean(found)))


def run_split(name, seed, reference, ids, split, predictions):
    calibration, deployment = pool_halves(name, seed, split["selection"])
    validation = split["validation"]
    stacked = np.stack([predictions[model][validation] for model in MODELS])
    full_r2 = dict(zip(MODELS, r_squared(reference[validation], stacked)))
    small_r2 = sampled_r_squared(reference[validation], stacked, stable_seed("labels", name, seed))
    ordered = {model: reference[ranked_order(predictions[model], deployment, ids)] for model in MODELS}

    rows = []
    for newcomer in (None, *MODELS):
        existing = [model for model in MODELS if model != newcomer]
        columns = [MODELS.index(model) for model in existing]
        batch = calibration_batch(predictions, existing, calibration, ids)
        batch_values = {model: reference[ranked_order(predictions[model], batch, ids)] for model in MODELS}
        ranks = {model: witness_rank(batch_values[model]) for model in MODELS}
        budget = calibrated_budget(ranks, existing)
        scores = {model: score(batch_values[model], budget) for model in MODELS}
        best = max(scores[model] for model in existing)
        delivered = {model: float(ordered[model][:budget].max()) for model in MODELS}
        winners = np.array(existing)[np.argmax(small_r2[:, columns], axis=1)]
        small_final = np.nan
        if newcomer:
            winner_r2 = small_r2[np.arange(DRAWS), [MODELS.index(model) for model in winners]]
            replace = small_r2[:, MODELS.index(newcomer)] > winner_r2
            small_final = np.mean([delivered[newcomer] if r else delivered[w] for r, w in zip(replace, winners)])
        for model in MODELS:
            rows.append({
                "landscape": name,
                "seed": seed,
                "newcomer": newcomer or "",
                "model": model,
                "batch_size": len(batch),
                "budget": budget,
                "batch_witness_rank": ranks[model],
                "batch_best": float(scores[model][0]),
                "batch_score": ", ".join(f"{value:.3f}" for value in scores[model]),
                "chosen": model in existing and scores[model] == best,
                "beats_choice": model == newcomer and scores[model] > best,
                "validation_r2": full_r2[model],
                "small_r2_share": float(np.mean(winners == model)),
                "small_r2_final": small_final if model == newcomer else np.nan,
                "deployed_top1": float(ordered[model][0]),
                "deployed_best": delivered[model],
                "deployment_witness_rank": witness_rank(ordered[model]),
            })
    return rows


def summary(frame):
    rows = []
    for (landscape, seed), g in frame[frame.newcomer.eq("")].groupby(["landscape", "seed"], sort=False):
        best, full = g.deployed_best.max(), g.loc[g.validation_r2.idxmax()]
        protocol = g[g.chosen].deployed_best.mean()
        rows.append({"landscape": landscape, "batch": g.batch_size.iloc[0], "budget": g.budget.iloc[0],
                     "protocol": protocol, "r2_16": (g.small_r2_share * g.deployed_best).sum(),
                     "r2_all": full.deployed_best, "r2_all_top1": full.deployed_top1, "hindsight": best,
                     "average": g.deployed_best.mean(), "protocol_hit": float(np.isclose(protocol, best)),
                     "r2_all_hit": float(np.isclose(full.deployed_best, best)),
                     "r2_16_hit": (g.small_r2_share * np.isclose(g.deployed_best, best)).sum()})
    for (landscape, seed, newcomer), g in frame[frame.newcomer.ne("")].groupby(["landscape", "seed", "newcomer"]):
        new, existing = g[g.model.eq(newcomer)].iloc[0], g[g.model.ne(newcomer)]
        incumbent, full = existing[existing.chosen].deployed_best.mean(), existing.loc[existing.validation_r2.idxmax()]
        replace = bool(new.beats_choice)
        rows.append({"landscape": f"newcomer_{landscape}", "replace": float(replace),
                     "correct": float(replace == (new.deployed_best > incumbent)),
                     "protocol": new.deployed_best if replace else incumbent, "r2_16": float(new.small_r2_final),
                     "r2_all": new.deployed_best if new.validation_r2 > full.validation_r2 else full.deployed_best,
                     "hindsight": g.deployed_best.max()})
    table = pd.DataFrame(rows)
    return table.groupby("landscape", sort=False).mean(numeric_only=True)


def evaluate_split(name, seed, tokens, reference, ids):
    split = split_indices(name, ids, seed)
    predictions, scores = study_predictions(name, seed, tokens, reference, split)
    return run_split(name, seed, reference, ids, split, predictions), scores


def save_results(rows, scores):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT, index=False)
    pd.DataFrame(scores).to_csv(OUT.with_name("fit_scores.csv"), index=False)
    print(summary(frame).round(4).to_string())


def main():
    rows, scores = [], []
    for name in LANDSCAPES:
        _, tokens, reference, ids = load_dataset(name)
        for seed in SEEDS:
            cases, fits = evaluate_split(name, seed, tokens, reference, ids)
            rows.extend(cases)
            scores.extend(fits)
    save_results(rows, scores)


if __name__ == "__main__":
    main()
