"""Refit the LCBench challenger. Each run gets a fresh output directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from tabicl import TabICLRegressor
import torch

from .data import DATA, ROOT
from .fit import SEEDS, feature_matrix, partition

WEIGHTS = ROOT / "data/tabicl/raw/tabicl-regressor-v2-20260212.ckpt"
SHA256 = "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a"


def fit_task(task, output):
    torch.set_num_threads(1)
    rows = pd.read_parquet(DATA, filters=[("task", "=", task)]).sort_values("config")
    number = int(rows.openml_task.iloc[0])
    x = feature_matrix(rows)
    for seed in SEEDS:
        train, validation, first, last = partition(number, seed, len(rows))
        query = np.concatenate([validation, first, last])
        model = TabICLRegressor(model_path=WEIGHTS, allow_auto_download=False, device="cpu",
                                batch_size=2, random_state=int(seed), use_amp=False, n_jobs=1)
        model.fit(x[train], rows.accuracy.to_numpy()[train])
        pred = model.predict(x[query])
        if pred.shape != query.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {task}, split {seed}")
        with (output / f"{number}_{seed}.npz").open("xb") as f:
            np.savez_compressed(f, query=query, pred=pred, ids=rows.config.to_numpy())
    print(f"Finished {task}, {len(SEEDS)} splits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A new directory for the raw split predictions")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    with WEIGHTS.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected TabICLv2 checkpoint")
    tasks = pd.read_parquet(DATA, columns=["task"]).task.unique()
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(partial(fit_task, output=args.output), tasks))


if __name__ == "__main__":
    main()
