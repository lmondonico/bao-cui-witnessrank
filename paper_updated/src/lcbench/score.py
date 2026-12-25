"""Apply the paper's selection and release protocol to the frozen LCBench predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from experiments.audits.common import SEEDS, ranked_order, stable_seed
from paper_updated.src.model_selection import DRAWS, LABELS, TOP_K, calibrated_budget, score, witness_rank
from paper_updated.src.selection_controls import matched_outcomes
from .data import DATA, CACHE, OUTPUT
from .fit import MODELS, partition


def calibrate(y, first_orders):
    """Expand only when no model has a finite rank. Count the union once."""
    width = TOP_K
    while True:
        batch = np.unique(first_orders[:len(MODELS), :width])
        in_batch = np.zeros(len(y), dtype=bool)
        in_batch[batch] = True
        ordered = np.array([y[idx[in_batch[idx]]] for idx in first_orders])
        ranks = [witness_rank(v) for v in ordered[:-1]]
        if any(r is not None for r in ranks):
            return batch, ordered, calibrated_budget(ranks, range(len(MODELS))), width
        if width == first_orders.shape[1]:
            return batch, ordered, None, width
        width = min(2 * width, first_orders.shape[1])


def accuracy_rule(y, predictions, indices, best):
    # R² and negative MSE rank models identically for a shared nonconstant target.
    errors = np.square(predictions[indices, :-1] - y[indices, None]).mean(axis=-2)
    winners = errors == errors.min(axis=-1, keepdims=True)
    return ((winners @ best) / winners.sum(axis=-1)).mean()


def split_record(task, task_id, seed, ids, y, p):
    _, val, first, second = partition(task_id, seed, len(ids))
    first_orders = np.stack([ranked_order(col, first, ids) for col in p.T])
    batch, measured, budget, width = calibrate(y, first_orders)
    deployed = np.stack([y[ranked_order(col, second, ids)] for col in p.T])
    key = dict(task=task, seed=seed)
    record = dict(**key, batch_size=len(batch), width=width, budget=budget, decision=budget is not None)
    audits = []
    for j, model in enumerate((*MODELS, "Ensemble")):
        values = deployed[j]
        better = np.flatnonzero(values > values[0] + 0.05 * values.std())
        audits.append(dict(**key, model=model, batch_rank=witness_rank(measured[j]),
                           rank=witness_rank(values), rank_margin=int(better[0]+1) if len(better) else None,
                           val_r2=r2_score(y[val],p[val,j]), held_out_r2=r2_score(y[second],p[second,j]),
                           top1=values[0], best=values[:budget].max() if budget else np.nan))
    if budget is not None:
        best = deployed[:-1, :budget].max(axis=1)
        rng = np.random.default_rng(stable_seed("lcbench-labels", task_id, seed))
        draws = np.stack([rng.choice(val, LABELS, replace=False) for _ in range(DRAWS)])
        selected = [score(v, budget) for v in measured]
        incumbent = max(selected[:-1])
        winners = [s == incumbent for s in selected[:-1]]
        switch = selected[-1] > incumbent
        record.update(protocol=best[winners].mean(), selected="|".join(np.array(MODELS)[winners]),
                      by_batch_r2=accuracy_rule(y,p,batch,best), by_full_r2=accuracy_rule(y,p,val,best),
                      by_16_r2=accuracy_rule(y,p,draws,best), random=best.mean(), oracle=best.max(),
                      ensemble=deployed[-1, :budget].max(), switch=switch)
        record["screen"] = record["ensemble"] if switch else record["protocol"]
    return record, audits, measured[:-1], deployed[:-1]


def budget_curve(measured, deployed, limit):
    ranks = np.array([witness_rank(v) or np.inf for v in deployed])
    rows = []
    for b in range(1, limit + 1):
        scores = [score(v, b) for v in measured]
        best = max(scores)
        selected = [s == best for s in scores]
        value = deployed[selected, :b].max(axis=1).mean()
        rows.append(dict(b=b, outcome=value, witness_found=np.mean(ranks <= b)))
    return rows


def evaluate_task(task, frame):
    task_id = int(frame.openml_task.iloc[0])
    ids = frame.config.to_numpy()
    y = frame.accuracy.to_numpy()
    with np.load(CACHE / f"{task_id}.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["config"], ids)
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        predictions = f["predictions"]
    if predictions.shape != (len(SEEDS), len(y), len(MODELS)+1) or not np.isfinite(predictions).all():
        raise ValueError(f"Invalid predictions for {task}")
    records, audits, curves = [], [], []
    outcomes = {}
    for seed, p in zip(SEEDS, predictions):
        row, details, measured, deployed = split_record(task, task_id, seed, ids, y, p)
        records.append(row)
        audits.extend(details)
        if row["decision"]:
            outcomes[seed] = (measured, deployed)
    results = pd.DataFrame(records)
    if not outcomes:
        return results, audits, curves
    limit = max(4, int(results.budget.max()))
    for seed, (measured, deployed) in outcomes.items():
        for row in budget_curve(measured, deployed, limit):
            curves.append(dict(task=task, seed=seed, **row))
    surface = pd.DataFrame(curves)
    decisions = results.loc[results.decision, ["seed", "budget", "protocol"]].set_index("seed")
    decisions["budget"] = decisions.budget.astype(int)
    for metric, prefix in [("outcome",""), ("witness_found","recall_")]:
        fixed = surface.pivot(index="seed",columns="b",values=metric).add_prefix("fixed_")
        valid = decisions.join(fixed)
        assigned = [valid.at[s, f"fixed_{b}"] for s, b in valid.budget.items()]
        if not prefix:
            np.testing.assert_allclose(assigned, valid.protocol)
        else:
            results.loc[results.decision, "recall"] = assigned
        matched = matched_outcomes(valid)
        for col in ("even", "shuffled", "fixed_3", "fixed_4"):
            results[prefix + col] = results.seed.map(matched[col])
    return results, audits, curves


def main():
    frame = pd.read_parquet(DATA)
    records, audits, curves = [], [], []
    for task, group in frame.groupby("task"):
        result, details, table = evaluate_task(task, group.sort_values("config"))
        records.append(result)
        audits.extend(details)
        curves.extend(table)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.concat(records,ignore_index=True).to_csv(OUTPUT / "splits.csv", index=False)
    pd.DataFrame(audits).to_csv(OUTPUT / "audits.csv", index=False)
    pd.DataFrame(curves).to_csv(OUTPUT / "curves.csv", index=False)


if __name__ == "__main__":
    main()
