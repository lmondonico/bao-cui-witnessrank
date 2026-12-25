"""Estimate paired effects across tasks. The split repeats are not independent tasks."""
import numpy as np
import pandas as pd

from .data import OUTPUT
from paper_updated.src.model_selection import TOP_K


def task_interval(delta):
    values = delta.dropna().to_numpy()
    rng = np.random.default_rng(20261224)
    means = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return values.mean(), *np.quantile(means, [0.025, 0.975])


def analyze(splits):
    costs = splits.groupby("task").agg(replays=("seed","size"), decisions=("decision","sum"),
                                        calibration_count=("batch_size","sum"), tests=("budget","sum"))
    valid = splits[splits.decision].copy()
    valid["difference"] = valid.protocol - valid.even
    valid["changed"] = valid.switch.astype(bool)
    valid["better"] = valid.ensemble > valid.protocol
    valid["improved"] = valid.better & valid.changed
    columns = ["budget","protocol","even","difference","shuffled","fixed_3","fixed_4","by_batch_r2",
               "by_full_r2","by_16_r2","random","oracle","ensemble","screen","recall","recall_even"]
    summary = costs.join(valid.groupby("task")[columns].mean())
    summary = summary.join(valid.groupby("task")[["changed","better","improved"]].sum())
    summary["inclusive_difference"] = splits.assign(
        difference=(splits.protocol - splits.even).where(splits.decision, 0)
    ).groupby("task").difference.mean()
    return summary


def initial_batches(splits, curves):
    """Post hoc check restricted to splits where the initial batch sufficed."""
    initial = splits[splits.decision & splits.width.eq(TOP_K)]
    rows = []
    for task, g in initial.groupby("task"):
        fixed = curves[curves.task == task].groupby("b")
        low, extra = divmod(int(g.budget.sum()), len(g))
        even = 0
        for length, count in ((low, len(g)-extra), (low+1, extra)):
            if count:
                values = fixed.get_group(length).set_index("seed").loc[g.seed, "outcome"]
                even += count * values.mean() / len(g)
        rows.append(dict(task=task, decisions=len(g), tests=int(g.budget.sum()),
                         protocol=g.protocol.mean(), even=even, difference=g.protocol.mean()-even))
    return pd.DataFrame(rows)


def main():
    splits = pd.read_csv(OUTPUT / "splits.csv", float_precision="round_trip")
    audits = pd.read_csv(OUTPUT / "audits.csv", float_precision="round_trip")
    tasks = analyze(splits)
    tasks.to_csv(OUTPUT / "tasks.csv")
    initial = initial_batches(splits, pd.read_csv(OUTPUT / "curves.csv", float_precision="round_trip"))
    initial.to_csv(OUTPUT / "initial_batches.csv", index=False)
    print("Planned paired effects in accuracy percentage points, 95% task bootstrap")
    for name in ("difference", "inclusive_difference"):
        print(name, [round(float(v), 8) for v in task_interval(tasks[name])])
    print("Exploratory initial batch only",len(initial),initial.decisions.sum(),
          [round(float(v), 8) for v in task_interval(initial.difference)])
    print("Task outcomes: higher, equal, lower")
    diff = tasks.difference.round(12)
    print(diff.gt(0).sum(), diff.eq(0).sum(), diff.lt(0).sum())
    print("Task means")
    print(tasks.mean().round(7))
    print("Decisions and total counts")
    print(tasks[["replays","decisions","calibration_count","tests","changed","better","improved"]].sum())
    print("Calibration contributions per model",splits.width.value_counts().sort_index().to_dict())
    print("Split budgets",splits.budget.value_counts(dropna=False).sort_index().to_dict())
    base = audits[audits.model != "Ensemble"]
    print("Nomination audits, finite, median rank and recall@16 at margin 0.05 SD",
          len(base), base.rank_margin.count(), base.rank_margin.median(), base.rank_margin.le(16).mean())
    print(audits.groupby("model")[["val_r2","held_out_r2"]].agg(["mean","median"]).round(5))
    accuracy = audits.pivot(index=["task","seed"],columns="model",values="held_out_r2")
    higher = accuracy.Ensemble > accuracy.drop(columns="Ensemble").max(axis=1)
    valid = splits.set_index(["task","seed"]).loc[lambda s: s.decision]
    valid = valid.loc[higher.reindex(valid.index)]
    print("Ensemble most accurate, eligible and better:",higher.sum(),len(valid),
          valid.ensemble.gt(valid.protocol).sum())


if __name__ == "__main__":
    main()
