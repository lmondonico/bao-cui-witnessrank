"""Replay Matbench Discovery predictions. Run python -m notes.exploratory.matbench."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from experiments.audits.common import TOLERANCE, ranked_order
from paper_updated.src.lcbench.score import budget_curve, calibrate
from paper_updated.src.model_selection import score
from paper_updated.src.selection_controls import matched_outcomes
from .ordering import first_improvement, shared_best

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/matbench-discovery/raw"
OUT = ROOT / "results/matbench-discovery"
FILES = {
    "wbm": (71653870, "68441da399d68f0da3183c692f51b115957e8da1e2ed809fd03e8859302992a2"),
    "chgnet-0.3.0": (71653801, "b46584771b4612fd6a2d7020490a0d108b62d53d38f447cc79e5bfc530183496"),
    "mace-mp-0": (71653786, "f1b6b185556b9729d4dacaa0db22922352426fe059c4c3fdb4f9fb1a3ce89911"),
    "sevennet-0": (72927994, "7c119e493e0c63b037c6220d317d0faa54261c04ca4c9f91f3cc6f82d686a157"),
    "orb-v2-mptrj": (66646292, "76c2258e9338012f1d2fd287ef0e3455f3a57114a1e6330f0e2f23ea57cc0e89"),
    "equiformer-v3-mp": (66646223, "2ec83e5dfd89591158107ee38cd6d9e97b7eb7dbb63274f221e62b9e198eb825"),
}
MODELS = list(FILES)[1:]  # The last model is withheld from calibration.


def read(name):
    file_id, checksum = FILES[name]
    path = RAW / f"{name}.csv.gz"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"https://ndownloader.figshare.com/files/{file_id}", timeout=90) as response:
            data = response.read()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Unexpected input for {name}")
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    frame = pd.read_csv(path, index_col="material_id")
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate material IDs in {name}")
    return frame


def materials():
    wbm = read("wbm").query("unique_prototype").sort_index()
    pred = pd.DataFrame({m: read(m).e_form_per_atom for m in MODELS}, index=wbm.index)
    assert len(wbm) == 215488 and pred.isna().sum().tolist() == [0, 34, 0, 0, 0]
    pred = pred.dropna()
    wbm = wbm.loc[pred.index]
    # Subtract each energy from the same composition-specific MP hull reference.
    y = -wbm.e_above_hull_mp2020_corrected_ppd_mp.to_numpy()
    hull = wbm.e_form_per_atom_mp2020_corrected.to_numpy() + y
    p = hull[:, None] - pred.to_numpy()
    assert np.isfinite(y).all() and np.isfinite(p).all()
    return wbm.index.to_numpy(), y, p


def replay():
    ids, y, pred = materials()
    rng = np.random.default_rng(20261225)
    # Use every eligible material once, with pools close to the LCBench size.
    pairs = len(ids) // (2 * 616)
    pools = np.array_split(rng.permutation(len(ids)), 2 * pairs)
    audits, rows, comparisons = [], [], []
    for pair, (first, last) in enumerate(zip(pools[::2], pools[1::2], strict=True)):
        first_orders = np.stack([ranked_order(col, first, ids) for col in pred.T])
        batch, measured, b, _ = calibrate(y, first_orders)
        order = np.stack([ranked_order(col, last, ids) for col in pred.T])
        deployed = y[order]
        r2 = 1 - ((pred[last] - y[last, None]) ** 2).mean(axis=0) / y[last].var()
        for model, values, fit in zip(MODELS, deployed, r2, strict=True):
            rank, chance = first_improvement(values, 0.05)
            audits.append(dict(pair=pair, model=model, r2=fit, rank=rank, random=chance))
        row = dict(pair=pair, batch=len(batch), budget=b)
        rows.append(row)
        if b is None:
            assert len(batch) == len(first) and np.all(measured[:-1, 0] == y[first].max())
            continue
        scores = [score(values, b) for values in measured]
        incumbent = max(scores[:-1])
        winners = [j for j, value in enumerate(scores[:-1]) if value == incumbent]
        best = deployed[:, :b].max(axis=1)
        row.update(leads=r2[-1] > max(r2[:-1]), switch=scores[-1] > incumbent,
                   incumbent=best[winners].mean(), new=best[-1], optimum=y[last].max(),
                   shared_best=shared_best(y, order[[*winners, -1], :b]))
        comparisons.append((measured[:-1], deployed[:-1]))

    splits = pd.DataFrame(rows).set_index("pair")
    eligible = splits.budget.dropna().astype(int)
    curves = [[x["outcome"] for x in budget_curve(a, b, eligible.max())] for a, b in comparisons]
    fixed = pd.DataFrame(curves, index=eligible.index, columns=range(1, eligible.max() + 1))
    np.testing.assert_allclose([fixed.at[i, b] for i, b in eligible.items()], splits.incumbent.dropna())
    matched = matched_outcomes(fixed.add_prefix("fixed_").assign(budget=eligible))
    return pd.DataFrame(audits), splits.join(matched[["even", "shuffled"]])


if __name__ == "__main__":
    audits, splits = replay()
    OUT.mkdir(parents=True, exist_ok=True)
    audits.to_csv(OUT / "audits.csv", index=False)
    splits.to_csv(OUT / "splits.csv")
    print("Mean held-out R² by model", audits.groupby("model").r2.mean(), sep="\n")
    base = audits[audits.model != MODELS[-1]]
    found = base["rank"].le(16)
    print("Rankings, finite, median, hits, ranked, random, ratio", len(base), base["rank"].count(),
          base["rank"].median(), found.sum(), found.mean(), base.random.mean(), found.mean()/base.random.mean())
    valid = splits.dropna(subset=["budget"])
    print("Pairs, eligible, batch cost, evaluation cost, median B",
          len(splits), len(valid), splits.batch.sum(), valid.budget.sum(), valid.budget.median())
    # Averaging tied incumbents can introduce machine roundoff on identical scores.
    delta = valid.new - valid.incumbent
    change = np.sign(delta.mask(delta.abs() <= TOLERANCE, 0)).astype(int)
    ties = valid[change == 0]
    print("Cost of abstentions", splits.loc[splits.budget.isna(), "batch"].sum())
    print("Ties sharing a shortlist winner, ties sharing a pool optimum",
          ties.shared_best.sum(), (ties.shared_best & (ties.new == ties.optimum)).sum())
    print("Mean scores (meV/atom)", valid[["incumbent", "new", "even", "shuffled"]].mean() * 1000)
    print("Held-out outcome by R² lead", pd.crosstab(valid.leads, change), sep="\n")
    print("Held-out outcome by decision", pd.crosstab(valid.switch, change), sep="\n")
