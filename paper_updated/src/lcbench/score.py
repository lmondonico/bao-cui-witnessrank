"""Apply the paper's selection and release protocol to the frozen LCBench predictions."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from experiments.audits.common import SEEDS, ranked_order
from paper_updated.src.model_selection import TOP_K, calibrated_budget, score, witness_rank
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
        selected = [score(v, budget) for v in measured]
        incumbent = max(selected[:-1])
        winners = [s == incumbent for s in selected[:-1]]
        switch = selected[-1] > incumbent
        record.update(protocol=best[winners].mean(), selected="|".join(np.array(MODELS)[winners]),
                      ensemble=deployed[-1, :budget].max(), switch=switch)
        record["screen"] = record["ensemble"] if switch else record["protocol"]
    return record, audits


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
    records, audits = [], []
    for seed, p in zip(SEEDS, predictions, strict=True):
        row, details = split_record(task, task_id, seed, ids, y, p)
        records.append(row)
        audits.extend(details)
    return records, audits


def main():
    frame = pd.read_parquet(DATA)
    records, audits = [], []
    for task, group in frame.groupby("task"):
        rows, details = evaluate_task(task, group.sort_values("config"))
        records.extend(rows)
        audits.extend(details)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(OUTPUT / "splits.csv", index=False)
    pd.DataFrame(audits).to_csv(OUTPUT / "audits.csv", index=False)


if __name__ == "__main__":
    main()
