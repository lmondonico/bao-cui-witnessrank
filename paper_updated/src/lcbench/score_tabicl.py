"""Compare TabICLv2 with the incumbent chosen by the original four predictors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from experiments.audits.common import ranked_order
from .ordering import shared_best
from paper_updated.src.model_selection import score
from .data import CACHE, DATA, OUTPUT
from .fit import MODELS, SEEDS, partition
from .report import task_interval
from .score import calibrate


def replay(raw):
    splits = pd.read_csv(OUTPUT / "splits.csv", float_precision="round_trip").set_index(["task", "seed"])
    for task, frame in pd.read_parquet(DATA).groupby("task"):
        frame = frame.sort_values("config")
        ids, y = frame.config.to_numpy(), frame.accuracy.to_numpy()
        number = int(frame.openml_task.iloc[0])
        with np.load(CACHE / f"{number}.npz") as base:
            np.testing.assert_array_equal(base["config"], ids)
            np.testing.assert_array_equal(base["seeds"], SEEDS)
            predictions = base["predictions"]

        for seed, p in zip(SEEDS, predictions, strict=True):
            row = splits.loc[task, seed]
            _, val, first, last = partition(number, seed, len(y))
            original = np.stack([ranked_order(col, first, ids) for col in p.T])
            batch, measured, b, width = calibrate(y, original)
            if (b is not None) != row.decision or len(batch) != row.batch_size or width != row.width:
                raise ValueError(f"Calibration mismatch for {task}, {seed}")

            query = np.concatenate([val, first, last])
            pred = np.full(len(y), np.nan)
            with np.load(raw / f"{number}_{seed}.npz") as fit:
                np.testing.assert_array_equal(fit["ids"], ids)
                np.testing.assert_array_equal(fit["query"], query)
                pred[query] = fit["pred"]
            if not np.isfinite(pred[query]).all():
                raise ValueError(f"Incomplete predictions for {task}, {seed}")

            r2 = r2_score(y[last], pred[last])
            best_original = max(r2_score(y[last], col[last]) for col in p[:, :len(MODELS)].T)
            record = dict(task=task, seed=seed, held_out_r2=r2, best_individual_r2=best_original,
                          higher=r2 > best_original, budget=b)
            if b is not None:
                scores = [score(values, b) for values in measured[:len(MODELS)]]
                winners = [j for j, value in enumerate(scores) if value == max(scores)]
                selected = "|".join(MODELS[j] for j in winners)
                lists = [ranked_order(p[:, j], last, ids)[:b] for j in winners]
                incumbent = np.mean([y[idx].max() for idx in lists])
                if b != row.budget or selected != row.selected or incumbent != row.protocol:
                    raise ValueError(f"Incumbent mismatch for {task}, {seed}")
                switch = score(y[ranked_order(pred, batch, ids)], b) > max(scores)
                new = ranked_order(pred, last, ids)[:b]
                record.update(incumbent=incumbent, best=y[new].max(), switch=switch,
                              shared_best=shared_best(y, [*lists, new]))
            yield record


def report(frame):
    eligible = frame[frame.budget.notna()]
    delta = eligible.best - eligible.incumbent
    leads = delta[eligible.higher]
    switches = eligible.switch.astype(bool)
    print(f"Mean R² across {len(frame)} splits: {frame.held_out_r2.mean():.6f}")
    for label, outcomes in [("Eligible", delta), ("Higher R²", leads), ("Switched", delta[switches])]:
        print(label, len(outcomes), "better / equal / worse",
              (outcomes > 0).sum(), (outcomes == 0).sum(), (outcomes < 0).sum())
    print("Shared best among ties with higher R²:", eligible.loc[leads[leads == 0].index, "shared_best"].sum())
    for label, gain in [("Always switch", delta), ("Screen", delta.where(switches, 0.0))]:
        print(label, "gain in percentage points and 95% interval",
              np.round(task_interval(gain.groupby(eligible.task).mean()), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="Directory of TabICLv2 predictions")
    parser.add_argument("output", type=Path, help="New CSV for split outcomes")
    parser.add_argument("--verify", action="store_true", help="Compare with published outcomes")
    args = parser.parse_args()
    frame = pd.DataFrame(replay(args.raw))
    report(frame)
    frame.to_csv(args.output, mode="x", index=False)
    if args.verify:
        saved = pd.read_csv(OUTPUT / "tabicl.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(frame, saved, rtol=0, atol=1e-6)
        print(f"Verified all {len(frame)} split records.")


if __name__ == "__main__":
    main()
