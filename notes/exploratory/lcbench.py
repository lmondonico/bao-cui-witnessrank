"""Replay saved LCBench predictions. From the project root, run .venv/bin/python -m notes.exploratory.lcbench."""
import numpy as np
import pandas as pd

from experiments.audits.common import SEEDS, ranked_order
from paper_updated.src.lcbench.data import CACHE, DATA, OUTPUT
from paper_updated.src.lcbench.fit import MODELS, partition
from paper_updated.src.lcbench.report import task_interval
from .ordering import first_improvement, shared_best


def replay():
    saved = pd.read_csv(OUTPUT / "audits.csv", float_precision="round_trip").set_index(["task", "seed", "model"])
    splits = pd.read_csv(OUTPUT / "splits.csv", float_precision="round_trip").set_index(["task", "seed"])
    audits, decisions = [], []
    for task, frame in pd.read_parquet(DATA).groupby("task"):
        task_id = int(frame.openml_task.iloc[0])
        frame = frame.sort_values("config")
        ids, y = frame.config.to_numpy(), frame.accuracy.to_numpy()
        with np.load(CACHE / f"{task_id}.npz") as cache:
            assert np.array_equal(cache["config"], ids)
            assert np.array_equal(cache["seeds"], SEEDS)
            predictions = cache["predictions"]
            assert np.isfinite(predictions).all()
        for seed, pred in zip(SEEDS, predictions, strict=True):
            _, _, _, pool = partition(task_id, seed, len(ids))
            assert len(pool) == 616
            orders = [ranked_order(col, pool, ids) for col in pred.T]
            for j, model in enumerate(MODELS):
                scores = y[orders[j]]
                original = saved.loc[task, seed, model]
                for margin, key in [(0, "rank"), (0.05, "rank_margin")]:
                    rank, chance = first_improvement(scores, margin)
                    assert rank == original[key] or (np.isnan(rank) and pd.isna(original[key]))
                    audits.append((task, margin, rank, rank <= 16, chance))

            row = splits.loc[task, seed]
            if not row.decision:
                continue
            lists = [order[:int(row.budget)] for order in orders]
            best = [y[idx].max() for idx in lists]
            winners = [MODELS.index(name) for name in row.selected.split("|")]
            incumbent = np.mean([best[j] for j in winners])
            assert (best[-1], incumbent) == (row.ensemble, row.protocol)
            common = shared_best(y, [lists[j] for j in [*winners, -1]])
            r2 = 1 - ((pred[pool] - y[pool, None]) ** 2).mean(axis=0) / y[pool].var()
            decisions.append((r2[-1] > max(r2[:-1]), np.sign(row.ensemble - row.protocol),
                              common, row.switch))
    return (pd.DataFrame(audits, columns=["task", "margin", "rank", "found", "random"]),
            pd.DataFrame(decisions, columns=["leads", "change", "common_best", "switch"]))


if __name__ == "__main__":
    audits, decisions = replay()
    for margin, group in audits.groupby("margin"):
        assert len(group) == 2100 and group.groupby("task").size().eq(60).all()
        effect = 100 * (group.found - group.random).groupby(group.task).mean()
        print(f"Margin {margin} SD, {group['rank'].count()} finite, median {group['rank'].median():g}")
        print(f"Through test 16, {group.found.sum()} of {len(group)} ({group.found.mean():.3%}), random {group.random.mean():.3%}")
        print(f"Ratio of detection rates {group.found.mean() / group.random.mean():.5f}")
        print("Difference in percentage points and task bootstrap 95% interval", np.round(task_interval(effect), 3))
    leaders = decisions[decisions.leads]
    assert len(decisions) == 491 and len(leaders) == 218
    print("When the ensemble led in R², counts by shortlist outcome and shared best configuration")
    print(pd.crosstab(leaders.change, leaders.common_best))
    print("All eligible splits by shortlist outcome and switch recommendation")
    print(pd.crosstab(decisions.change, decisions.switch))
    # Redistribution changes which split receives each length, preserving the task total.
    splits = pd.read_csv(OUTPUT / "splits.csv").query("decision")
    tasks = splits.groupby("task")[["protocol", "shuffled", "recall", "recall_shuffled", "recall_even"]].mean()
    for metric, baseline in (("protocol", "shuffled"), ("recall", "recall_shuffled"), ("recall", "recall_even")):
        scale = 100 if metric == "recall" else 1
        delta = scale * (tasks[metric] - tasks[baseline])
        print(metric, "minus", baseline, "in percentage points, 95% interval", np.round(task_interval(delta), 3))
