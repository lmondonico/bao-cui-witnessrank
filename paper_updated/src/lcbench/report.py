"""Estimate paired effects across tasks. The split repeats are not independent tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import OUTPUT


def task_interval(delta):
    values = delta.dropna().to_numpy()
    rng = np.random.default_rng(20261224)
    means = rng.choice(values, size=(20000, len(values)), replace=True).mean(axis=1)
    return values.mean(), *np.quantile(means, [0.025, 0.975])


def predictor_tables(splits, audits, tabicl):
    """Use all splits for R², conditional leads for Figure 4 and all decisions for Table 20."""
    index = ["task", "seed"]
    old = splits.set_index(index).sort_index()
    new = tabicl.set_index(index).sort_index()
    r2 = audits.pivot(index=index, columns="model", values="held_out_r2").sort_index()
    if not old.index.is_unique or not old.index.equals(new.index) or not old.index.equals(r2.index):
        raise ValueError("Predictor results cover different splits.")
    if (not old.budget.notna().equals(old.decision) or not old.budget.equals(new.budget)
            or not old.protocol.equals(new.incumbent)):
        raise ValueError("The two comparisons need the same incumbent and shortlist length.")
    best = r2.drop(columns="Ensemble").max(axis=1)
    r2["TabICLv2"] = new.held_out_r2
    if r2.isna().any().any() or not np.allclose(best, new.best_individual_r2, rtol=0, atol=1e-10):
        raise ValueError("Incomplete or inconsistent held-out scores.")

    outcomes, decisions = {}, {}
    for name, result, switch in [("Ensemble", old.ensemble, old.switch),
                                 ("TabICLv2", new.best, new.switch)]:
        gain = (result - old.protocol)[old.decision]
        if gain.isna().any() or switch[old.decision].isna().any():
            raise ValueError(f"Missing decision for {name}.")
        leads = gain[(r2[name] > best).loc[gain.index]]
        outcomes[name] = dict(Leads=len(leads), Better=leads.gt(0).sum(),
                              Equal=leads.eq(0).sum(), Worse=leads.lt(0).sum())
        change = switch.loc[gain.index].eq(True)
        changed = gain[change]
        decisions[name] = {
            "Available improvements": gain.gt(0).sum(),
            "Recommended switches": len(changed),
            "Better": changed.gt(0).sum(),
            "Equal": changed.eq(0).sum(),
            "Worse": changed.lt(0).sum(),
            "Switch on batch (pp)": gain.where(change, 0).groupby(level="task").mean().mean(),
            "Always switch (pp)": gain.groupby(level="task").mean().mean(),
        }
    return r2, pd.DataFrame(outcomes).T, pd.DataFrame(decisions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="New directory for derived tables")
    args = parser.parse_args()
    splits = pd.read_csv(OUTPUT / "splits.csv", float_precision="round_trip")
    audits = pd.read_csv(OUTPUT / "audits.csv", float_precision="round_trip")
    new = pd.read_csv(OUTPUT / "tabicl.csv", float_precision="round_trip")
    r2, outcomes, decisions = predictor_tables(splits, audits, new)
    print(f"Held-out R² over {len(r2)} splits on {splits.task.nunique()} tasks")
    print(r2.agg(["mean", "median"]).T.round(6))
    print("Figure 4. Shortlist outcomes when the predictor led the original four in R²")
    print(outcomes)
    print(f"Table 20. Decisions on {splits.decision.sum()} eligible splits (pp = percentage points)")
    print(decisions.to_string(float_format=lambda x: f'{x:.0f}' if x.is_integer() else f'{x:+.3f}'))
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        r2.groupby(level="task").mean().to_csv(args.export / "r2-by-task.csv")
        outcomes.to_csv(args.export / "outcomes.csv")
        decisions.to_csv(args.export / "decisions.csv")


if __name__ == "__main__":
    main()
