"""Recount decisions from frozen predictions with a separate implementation."""

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from experiments.audits.common import SEEDS, stable_seed
from paper_updated.src.lcbench.data import CACHE, DATA, OUTPUT
from paper_updated.src.lcbench.fit import MODELS


def rank(x, margin=0):
    return next((i for i,v in enumerate(x,1) if v>x[0]+margin+1e-12), np.nan)


def check():
    records = pd.read_csv(OUTPUT/"splits.csv").set_index(["task","seed"])
    audits = pd.read_csv(OUTPUT/"audits.csv").set_index(["task","seed","model"])
    successive = pd.read_csv(OUTPUT/"records.csv").set_index(["task","seed","model"])
    assert successive.index.is_unique and len(successive) == 2100
    assert records.index.is_unique and len(records) == 525
    assert audits.index.is_unique and len(audits) == 2625
    for task,g in pd.read_parquet(DATA).groupby("task"):
        task_id = int(g.openml_task.iloc[0])
        data = g.sort_values("config")
        y = data.accuracy.to_numpy()
        assert len(y) == len(set(data.config)) == 2000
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
                ranks = [rank(v) for v in calibration]
                if np.isfinite(ranks[:4]).any():
                    break
            assert len(batch)==row.batch_size and depth==row.width
            held = [y[sort(second,j)] for j in range(5)]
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
            scores = [sorted(v[:b], reverse=True) for v in calibration]
            best = max(scores[:4])
            winners = [j for j in range(4) if scores[j] == best]
            outcomes = np.array([v[:b].max() for v in held])
            assert row.switch == (scores[-1] > best)
            assert row.selected == "|".join(MODELS[j] for j in winners)
            np.testing.assert_allclose([row.protocol, row.ensemble], [outcomes[winners].mean(), outcomes[-1]])
            np.testing.assert_allclose(row.screen, row.ensemble if row.switch else row.protocol)
    print(f"Verified {len(records)} splits, {len(audits)} predictor scores and {len(successive)} rankings.")


if __name__ == "__main__":
    check()
