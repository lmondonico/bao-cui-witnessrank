"""Recount decisions from frozen predictions with a separate implementation."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from experiments.audits.common import SEEDS, stable_seed
from paper_updated.src.lcbench.data import CACHE, DATA, OUTPUT
from paper_updated.src.lcbench.fit import MODELS
from paper_updated.src.lcbench.report import task_interval


def rank(x, margin=0):
    return next((i for i,v in enumerate(x,1) if v>x[0]+margin+1e-12), np.nan)


def check_cost(costs, row, calibration, held, validation_errors):
    """Enumerate the two possible lengths for each allocation on this task."""
    finite = [rank(v) for v in calibration[:4] if np.isfinite(rank(v))]
    b = int(np.ceil(np.mean(finite))) if finite else 4
    assert b == row.budget and row.fallback == (not finite)
    assert len(calibration[0]) == row.measured

    def best(k, direct=False):
        if direct:
            score = list(-validation_errors)
        else:
            score = [sorted(v[:k], reverse=True) for v in calibration[:4]]
        return np.mean([max(v[:k]) for v, s in zip(held[:4], score) if s == max(score)])

    np.testing.assert_allclose(best(b), row.capped)
    for direct, expected in [(False, row.even), (True, row.direct)]:
        total = costs.budget.sum() + (costs.measured.sum() if direct else 0)
        lengths = [len(r) for r in np.array_split(np.arange(total), len(costs))]
        assert max(lengths) <= len(held[0])
        np.testing.assert_allclose(np.mean([best(k, direct) for k in lengths]), expected)


def check():
    records = pd.read_csv(OUTPUT/"splits.csv").set_index(["task","seed"])
    audits = pd.read_csv(OUTPUT/"audits.csv").set_index(["task","seed","model"])
    curves = pd.read_csv(OUTPUT/"curves.csv").set_index(["task","seed","b"])
    successive = pd.read_csv(OUTPUT/"records.csv").set_index(["task","seed","model"])
    assert successive.index.is_unique and len(successive) == 2100
    allocations = []
    costs = pd.read_csv(Path(__file__).resolve().parents[1]/"tables/cost_splits.csv").set_index(["task","seed"])
    assert len(records) == len(costs) == 525 and records.index.equals(costs.index)
    for task,g in pd.read_parquet(DATA).groupby("task"):
        task_id = int(g.openml_task.iloc[0])
        data = g.sort_values("config")
        y = data.accuracy.to_numpy()
        assert len(y) == len(set(data.config)) == 2000
        decisions = records.loc[task].query("decision")
        low, extra = divmod(int(decisions.budget.sum()), len(decisions))
        weight = extra / len(decisions)
        with np.load(CACHE / f"{task_id}.npz") as z:
            assert np.array_equal(z["config"],data.config)
            forecasts = z["predictions"]
        for seed,p in zip(SEEDS,forecasts,strict=True):
            key = task, seed
            row = records.loc[key]
            order = np.random.default_rng(stable_seed("lcbench",task_id,seed)).permutation(2000)
            val,first,second = order[512:768], order[768:1384], order[1384:]
            x = np.column_stack([p[:,:4],np.ones(len(y))])
            weights = lsq_linear(x[val],y[val],bounds=([0]*4+[-np.inf], np.inf),method="bvls").x
            np.testing.assert_allclose(x@weights,p[:,4],atol=1e-6,rtol=1e-7)
            def sort(indices, j):
                indices = np.sort(indices)
                return indices[np.argsort(-p[indices,j],kind="stable")]
            orders = [sort(first,j) for j in range(4)]
            for depth in [4,8,16,32,64,128,256,512,616]:
                batch = np.array(sorted(set().union(*(o[:depth] for o in orders))))
                calibration = [y[sort(batch,j)] for j in range(5)]
                if depth == 4:
                    initial = calibration
                ranks = [rank(v) for v in calibration]
                if np.isfinite(ranks[:4]).any():
                    break
            assert len(batch)==row.batch_size and depth==row.width
            held = [y[sort(second,j)] for j in range(5)]
            errors = np.square(p[val,:4] - y[val, None])
            check_cost(costs.loc[task], costs.loc[key], initial, held, errors.sum(axis=0))
            zero = [rank(v) for v in held]
            for m, scores in zip(MODELS, held[:4], strict=True):
                # Positions of the first two strict changes in the running maximum.
                steps = np.flatnonzero(np.diff(np.maximum.accumulate(scores)) > 0) + 1
                positions = np.full(2, np.nan)
                gains = np.full(2, np.nan)
                positions[:len(steps)] = steps[:2] + 1
                gains[:len(steps)] = scores[steps[:2]]
                obs = successive.loc[(task,seed,m)]
                np.testing.assert_allclose(obs[["first","second","additional_tests","top","optimum",
                                                "first_score","second_score"]].to_numpy(),
                                           [*positions, positions[1]-positions[0], scores[0], max(scores), *gains],
                                           equal_nan=True)
            for j,m in enumerate((*MODELS,"Ensemble")):
                obs = audits.loc[(task,seed,m)]
                r2 = 1 - np.mean((p[second,j]-y[second])**2)/np.var(y[second])
                np.testing.assert_allclose([obs.batch_rank,obs["rank"],obs.rank_margin,obs.held_out_r2],
                     [ranks[j],zero[j],rank(held[j],0.05*np.std(y[second])),r2],equal_nan=True)
            if not row.decision:
                assert len(batch)==616 and np.isnan(ranks[:4]).all()
                continue
            b = int(np.ceil(np.nanmean(ranks[:4])))
            assert b==row.budget
            for k,entry in curves.loc[key].iterrows():
                scores = [sorted(v[:k],reverse=True) for v in calibration]
                best = max(scores[:4])
                winners = [j for j in range(4) if scores[j]==best]
                outcomes = np.array([v[:k].max() for v in held])
                selected = outcomes[winners].mean()
                np.testing.assert_allclose([entry.outcome,entry.witness_found],
                       [selected,sum(r<=k for r in zero[:4])/4])
                if k == b:
                    assert row.switch==(scores[-1]>best)
                    assert row.selected=="|".join(MODELS[j] for j in winners)
                    np.testing.assert_allclose([row.protocol,row.ensemble],[selected,outcomes[-1]])
                    # Change only test counts. Keep the models chosen at the original budget.
                    fixed = np.maximum.accumulate(np.array(held)[winners], axis=1).mean(axis=0)
                    even = (1-weight)*fixed[low-1] + weight*fixed[low] if extra else fixed[low-1]
                    np.testing.assert_allclose(fixed[b-1],row.protocol)
                    allocations.append(dict(task=task, seed=seed, budget=b, batch=len(batch),
                                            even_low=low, extra_probability=weight,
                                            original=selected, even_reselect=row.even,
                                            even_same_models=even, optimum=y[second].max()))
                    for idx,ref in [(batch,row.by_batch_r2),(val,row.by_full_r2)]:
                        err = np.sum((y[idx,None]-p[idx,:4])**2,axis=0)
                        np.testing.assert_allclose(outcomes[:4][err==err.min()].mean(),ref)
                    rng = np.random.default_rng(stable_seed("lcbench-labels",task_id,seed))
                    draws = [rng.choice(len(val), 16, replace=False) for _ in range(500)]
                    totals = errors[np.array(draws)].sum(axis=1)
                    winners = totals == totals.min(axis=1,keepdims=True)
                    pooled = np.average(np.tile(outcomes[:4], (500,1)), weights=winners, axis=1)
                    np.testing.assert_allclose(pooled.mean(), row.by_16_r2)
    print(f"Recomputed {len(records)} splits, {len(audits)} model records and {len(curves)} budget comparisons.")
    print(f"Verified {len(costs)} one-batch decisions and both cost controls.")
    print(f"Verified {len(successive)} rankings using running maxima.")
    df = pd.DataFrame(allocations)
    df.to_csv(Path(__file__).resolve().parents[1]/"tables/allocation.csv", index=False)
    means = df.groupby("task")[["original","even_reselect","even_same_models"]].mean()
    print(means.mean())
    for col in ["even_reselect", "even_same_models"]:
        print("Original minus", col, np.round(task_interval(means.original-means[col]), 8))
    joined = df.set_index(["task","seed"]).join(records[["ensemble"]])
    r2 = audits.held_out_r2.unstack().loc[joined.index]
    higher = r2.Ensemble > r2.drop(columns="Ensemble").max(axis=1)
    print("Higher held-out R², incumbent already optimal, outcome signs")
    print(pd.crosstab([higher, np.isclose(joined.original, joined.optimum, rtol=0, atol=1e-10)],
                      np.sign((joined.ensemble-joined.original).round(10))))


if __name__ == "__main__":
    check()
