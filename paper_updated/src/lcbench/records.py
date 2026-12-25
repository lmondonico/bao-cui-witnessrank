"""Describe successive strict improvements in the original held-out rankings."""
import numpy as np
import pandas as pd

from experiments.audits.common import SEEDS, ranked_order
from paper_updated.src.model_selection import witness_rank
from .data import CACHE, DATA, OUTPUT
from .fit import MODELS, partition


def successive_ranks(values):
    """One-based positions in the original list, with the nomination at one."""
    first = witness_rank(values)
    if first is None:
        return None, None
    # The first witness becomes the reference. Do not rerank the remaining pool.
    offset = witness_rank(values[first - 1:])
    return first, None if offset is None else first + offset - 1


def main():
    rows = []
    for task, group in pd.read_parquet(DATA).groupby("task"):
        group = group.sort_values("config")
        task_id = int(group.openml_task.iloc[0])
        y, ids = group.accuracy.to_numpy(), group.config.to_numpy()
        with np.load(CACHE / f"{task_id}.npz") as f:
            np.testing.assert_array_equal(f["config"], ids)
            np.testing.assert_array_equal(f["seeds"], SEEDS)
            predictions = f["predictions"]
        for seed, p in zip(SEEDS, predictions, strict=True):
            held = partition(task_id, seed, len(ids))[-1]
            for j, model in enumerate(MODELS):
                scores = y[ranked_order(p[:, j], held, ids)]
                first, second = successive_ranks(scores)
                rows.append(dict(task=task, seed=seed, model=model, first=first, second=second,
                                 top=scores[0], optimum=scores.max(),
                                 first_score=scores[first-1] if first else None,
                                 second_score=scores[second-1] if second else None))
    records = pd.DataFrame(rows)
    records["additional_tests"] = records.second - records["first"]
    records.to_csv(OUTPUT / "records.csv", index=False)
    print("Held-out rankings", len(records))
    for col in ["first", "second", "additional_tests"]:
        x = records[col]
        print(col, "finite", x.count(), "median", x.median(), "within four", x.le(4).sum())
    print("First witness attains optimum", records.first_score.eq(records.optimum).sum())


if __name__ == "__main__":
    main()
