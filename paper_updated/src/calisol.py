"""Shared CALiSol-23 inputs. Order columns preserve the original fit order."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
CALISOL = DATA / "calisol"
FOLDS = range(1, 6)
PREDICTIONS = [f"fold_{i}" for i in FOLDS]
SOLVENTS = [f"Solvent_{i}" for i in range(1, 5)]
INPUTS = ["Temperature", "Source_ratio_type", "Source_concentration_unit", *SOLVENTS, "Salt_1"]


def load_benchmark():
    frame = pd.read_csv(CALISOL / "benchmark.csv", index_col="Row_ID")
    if len(frame) != 10280 or not frame.index.is_unique or not frame.source_row.is_unique:
        raise ValueError("Expected 10,280 distinct benchmark and source IDs")
    if frame.validation_fold.value_counts().sort_index().to_dict() != {
        0: 1028, 1: 1851, 2: 1851, 3: 1850, 4: 1850, 5: 1850
    }:
        raise ValueError("Unexpected CALiSol fold assignments")
    return frame


def split(frame, fold):
    """The common test set has fold 0. Each remaining row validates exactly once."""
    if fold not in FOLDS:
        raise ValueError("Expected a fold number from 1 through 5")
    ordered = frame.sort_values(f"order_{fold}")
    np.testing.assert_array_equal(ordered[f"order_{fold}"], np.arange(len(frame)))
    validation = ordered.validation_fold.eq(fold)
    test = ordered.validation_fold.eq(0)
    train = ~(validation | test)
    parts = ordered[train], ordered[validation], ordered[test]
    np.testing.assert_array_equal(pd.concat(parts).index, ordered.index)
    return parts
