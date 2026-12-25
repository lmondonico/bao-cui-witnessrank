"""Refit the four model families for the selection study, leaving the original audits intact."""

import numpy as np
from sklearn.metrics import r2_score

from experiments.audits.common import DATASETS, MODELS, SEEDS, stable_seed
from experiments.audits.models import fit_model


def fit_seed(name, seed, model):
    # The first three splits come from the initial runs, the other twelve from the main audit.
    if seed in SEEDS[:3]:
        return stable_seed(name, seed, model)
    return stable_seed("night2_external_many_splits", name, seed, model)


def refit(name, seed, model, tokens, y, split, *, standardize=False):
    train = split["train"]
    target = y
    if standardize:
        center, scale = y[train].mean(), y[train].std()
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("The training scores must have finite, nonzero variance.")
        target = (y - center) / scale
    fit = fit_model(
        model, tokens, target, train, split["validation"], split["selection"],
        DATASETS[name]["alphabet_size"], fit_seed(name, seed, model),
    )
    if standardize:
        return center + scale * fit.prediction
    # Match the precision used when saving the original audit predictions.
    return fit.prediction.astype(np.float32).astype(float)


def study_predictions(name, seed, tokens, y, split):
    masked = y.copy()
    masked[split["selection"]] = np.nan
    predictions = {m: refit(name, seed, m, tokens, masked, split, standardize=(m == "com")) for m in MODELS}
    scores = []
    for model, prediction in predictions.items():
        row = dict(landscape=name, seed=seed, model=model)
        for key, index in split.items():
            row[key + "_r2"] = r2_score(y[index], prediction[index])
        scores.append(row)
    return predictions, scores
