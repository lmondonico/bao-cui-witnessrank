"""Checks shared by the configuration and materials replays."""
from math import comb

import numpy as np

from experiments.audits.common import TOLERANCE


def first_improvement(scores, margin, budget=16):
    """Return the one-based witness rank and exact random-order detection probability."""
    if not 1 <= budget <= len(scores):
        raise ValueError("Budget must include the nomination and fit in the pool.")
    threshold = scores[0] + (margin * scores.std() if margin else TOLERANCE)
    hits = np.flatnonzero(scores > threshold)
    rank = int(hits[0] + 1) if len(hits) else np.nan
    n, draws = len(scores) - 1, budget - 1
    return rank, 1 - comb(n - len(hits), draws) / comb(n, draws)


def shared_best(y, shortlists):
    """Require one candidate to attain the best score on every supplied shortlist."""
    best_ids = [set(idx[y[idx] == y[idx].max()]) for idx in shortlists]
    return bool(set.intersection(*best_ids))
