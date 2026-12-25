"""Verify the eight original predictors and optionally compare all inputs with DTU v1."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from paper_updated.src.calisol import (
    CALISOL, DATA, FOLDS, INPUTS, PREDICTIONS, SOLVENTS, load_benchmark, split,
)


def check_source(frame, source):
    raw = pd.read_csv(source, index_col=0)
    if len(raw) != 13825 or not raw.index.is_unique:
        raise ValueError("Use the original DTU CALiSol-23 v1 release")
    src = raw.loc[frame.source_row].set_axis(frame.index)
    np.testing.assert_allclose(frame.Target, np.log10(src.k), atol=1e-12, rtol=0)
    np.testing.assert_allclose(frame.Temperature, src["T"] - 273.15, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(frame.Source_ratio_type, src["solvent ratio type"])
    np.testing.assert_array_equal(frame.Source_concentration_unit, src["c units"])

    structures = pd.read_csv(CALISOL / "structures.csv")
    salts = structures[structures.role == "salt"].set_index("name").smiles
    salt = frame.Salt_1.str.rsplit(":", n=1, expand=True)
    np.testing.assert_array_equal(salt[0], src.salt.str.strip().map(salts))
    np.testing.assert_allclose(salt[1].astype(float), src.c, atol=1e-12, rtol=0)

    solvents = structures[structures.role == "solvent"].set_index("name").smiles
    parts = frame[SOLVENTS].stack().str.rsplit(":", n=1, expand=True)
    amounts = parts[1].astype(float).groupby([parts.index.get_level_values(0), parts[0]]).sum()
    actual = amounts.unstack(fill_value=0).loc[frame.index]
    if set(actual.columns) != set(solvents) or set(src.columns[7:]) != set(solvents.index):
        raise ValueError("Solvent vocabulary differs from DTU v1")
    np.testing.assert_allclose(actual[solvents], src[solvents.index], atol=1e-12, rtol=0)
    print(f"Verified targets, temperature, units and component amounts on {len(src):,} DTU rows.")


def systems(frame):
    def key(row):
        return tuple(sorted(cell.rsplit(":", 1)[0] for cell in row if pd.notna(cell)))

    return pd.Series([key(row) for row in frame[[*SOLVENTS, "Salt_1"]].itertuples(
        index=False, name=None)], index=frame.index)


def check_splits(frame):
    lab = pd.read_csv(CALISOL / "lab_inputs.csv", index_col="Formulation")
    np.testing.assert_array_equal(lab.index, pd.read_csv(DATA / "summary.csv").formulation)
    dev = frame[frame.validation_fold != 0]
    test = frame[frame.validation_fold == 0]
    for i in FOLDS:
        train, val, held = split(frame, i)
        assert set(held.index) == set(test.index)
        assert set(train.index).isdisjoint(val.index)
        assert set(train.index).union(val.index) == set(dev.index)
    known, held, measured = systems(dev), systems(test), systems(lab)
    assert held.nunique() == 95 and held.isin(known).all()
    assert list(lab.index[measured.isin(known)]) == ["PC"]
    pc = frame[systems(frame).isin([measured.at["PC"]])]
    assert len(pc) == 33 and pc.Salt_1.eq(lab.at["PC", "Salt_1"]).all()
    assert pc.Source_concentration_unit.eq("mol/l").all()
    nearest = pc.loc[(pc.Temperature - lab.at["PC", "Temperature"]).abs().idxmin()]
    assert nearest.validation_fold in FOLDS
    assert round(nearest.Temperature, 1) == 23.8 and round(10 ** nearest.Target, 2) == 4.89
    assert len(test[INPUTS].merge(dev[INPUTS].drop_duplicates())) == 4
    assert test.composition.isin(dev.composition).sum() == 687
    print("95/95 test systems and 1/9 lab systems occur in the training and validation pool.")
    print("687/1,028 test compositions recur there, including four exact input matches.")


def check_predictions(frame):
    metrics = json.loads((DATA / "metrics.json").read_text())
    records = pd.read_csv(CALISOL / "test_predictions.csv", float_precision="round_trip")
    _, _, test = split(frame, 1)
    assert len(metrics) == 8 and set(records.model) == set(metrics)
    for key, saved in metrics.items():
        rows = records[records.model == key].set_index("row_id")
        np.testing.assert_array_equal(rows.index, test.index)
        truth = test.Target.to_numpy()
        pred = rows[PREDICTIONS].to_numpy()
        avg = pred.mean(axis=1)
        original = pd.read_csv(DATA / f"calisol_test_{key}.csv")
        np.testing.assert_array_equal(original.row_id, test.index)
        np.testing.assert_allclose(original.measured_log10_ic_ms_cm, truth, rtol=0, atol=1e-12)
        np.testing.assert_allclose(original.predicted_log10_ic_ms_cm, avg, rtol=0, atol=1e-12)
        scores = [r2_score(truth, column) for column in pred.T]
        r2 = r2_score(truth, avg)
        np.testing.assert_allclose(
            [r2, np.mean(scores), np.std(scores, ddof=1)],
            [saved["r2_fold_mean_prediction"], saved["r2_per_fold_mean"], saved["r2_per_fold_sd"]],
            rtol=0, atol=1e-12,
        )
        print(f"{key:14s} R² of mean prediction {r2:.6f}, fold R² {np.mean(scores):.6f} ± {np.std(scores, ddof=1):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional path to the DTU v1 CSV")
    args = parser.parse_args()
    frame = load_benchmark()
    if args.source:
        check_source(frame, args.source)
    check_splits(frame)
    check_predictions(frame)


if __name__ == "__main__":
    main()
