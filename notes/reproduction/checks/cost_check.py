"""Optional cost check with a single calibration batch and no abstentions."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.audits.common import SEEDS, ranked_order
from paper_updated.src.lcbench.data import CACHE, DATA, OUTPUT
from paper_updated.src.lcbench.fit import MODELS, partition
from paper_updated.src.lcbench.report import task_interval
from paper_updated.src.lcbench.score import budget_curve
from paper_updated.src.model_selection import TOP_K, calibrated_budget, witness_rank

OUT = Path(__file__).resolve().parents[1] / "tables"


def even(curves, total):
    """Expected result for an even allocation of exactly total measurements."""
    n, max_length = curves.shape
    assert n <= total <= n * max_length
    low, extra = divmod(total, n)
    if not extra:
        return curves[:, low - 1]
    return ((n - extra) * curves[:, low - 1] + extra * curves[:, low]) / n


def replay(task, rows):
    task_id = int(rows.openml_task.iloc[0])
    y, ids = rows.accuracy.to_numpy(), rows.config.to_numpy()
    with np.load(CACHE / f"{task_id}.npz") as f:
        np.testing.assert_array_equal(f["config"], ids)
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        predictions = f["predictions"]
    records, batch_curves, validation_curves = [], [], []
    for seed, p in zip(SEEDS, predictions, strict=True):
        _, val, first, second = partition(task_id, seed, len(ids))
        base = p[:, :len(MODELS)]
        batch = np.unique([ranked_order(col, first, ids)[:TOP_K] for col in base.T])
        measured = [y[ranked_order(col, batch, ids)] for col in base.T]
        deployed = np.array([y[ranked_order(col, second, ids)] for col in base.T])
        ranks = [witness_rank(v) for v in measured]
        fallback = all(r is None for r in ranks)
        budget = TOP_K if fallback else calibrated_budget(ranks, range(len(MODELS)))
        curve = budget_curve(measured, deployed, TOP_K * len(MODELS))
        batch_curves.append([d["outcome"] for d in curve])
        error = np.square(base[val] - y[val, None]).mean(axis=0)
        winners = deployed[error == error.min()]
        validation_curves.append(np.maximum.accumulate(winners, axis=1).mean(axis=0))
        records.append(dict(task=task, seed=seed, measured=len(batch), budget=budget,
                            fallback=fallback, capped=curve[budget - 1]["outcome"]))
    result = pd.DataFrame(records)
    result["even"] = even(np.stack(batch_curves), result.budget.sum())
    result["direct"] = even(np.stack(validation_curves), result.budget.sum() + result.measured.sum())
    return result


def main():
    records = pd.concat([replay(t, g.sort_values("config"))
                         for t, g in pd.read_parquet(DATA).groupby("task")])
    original = pd.read_csv(OUTPUT / "splits.csv")
    check = records.merge(original, on=["task", "seed"], validate="one_to_one", suffixes=("", "_old"))
    assert len(check) == len(original) == len(records) == 525
    assert check.fallback.eq(check.width > TOP_K).all()
    initial = check[~check.fallback]
    np.testing.assert_array_equal(initial.budget, initial.budget_old)
    np.testing.assert_array_equal(initial.measured, initial.batch_size)
    np.testing.assert_allclose(initial.capped, initial.protocol)
    tasks = records.groupby("task").agg(dict(measured="sum", budget="sum", fallback="sum",
                                             capped="mean", even="mean", direct="mean"))
    OUT.mkdir(parents=True, exist_ok=True)
    records.to_csv(OUT / "cost_splits.csv", index=False)
    tasks.to_csv(OUT / "cost_tasks.csv")
    print(tasks[["measured", "budget", "fallback"]].sum())
    print(tasks[["capped", "even", "direct"]].mean())
    for rule in ["even", "direct"]:
        print("Capped minus", rule, np.round(task_interval(tasks.capped - tasks[rule]), 6))


if __name__ == "__main__":
    main()
