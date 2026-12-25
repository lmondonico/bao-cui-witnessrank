"""Fit four surrogates on configurations, hiding both pools from model training."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from rtdl_num_embeddings import LinearReLUEmbeddings
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from tabm import TabM
from xgboost import XGBRegressor

from experiments.audits.common import SEEDS, stable_seed
from .data import CACHE, DATA, FEATURES

MODELS = ("ExtraTrees", "CatBoost", "XGBoost", "TabM")


def partition(task_id, seed, n):
    rng = np.random.default_rng(stable_seed("lcbench", task_id, seed))
    return np.split(rng.permutation(n), [512, 768, 768 + (n - 768) // 2])


def tabm_predictions(x, train, val, y_train, y_val, seed):
    torch.manual_seed(seed)
    center = y_train.mean()
    scale = y_train.std() or 1.0
    features = torch.tensor(x, dtype=torch.float32)
    targets = torch.tensor((y_train - center) / scale, dtype=torch.float32)
    validation = torch.tensor((y_val - center) / scale, dtype=torch.float32)
    model = TabM.make(n_num_features=x.shape[1], d_out=1, k=16, n_blocks=2,
                      d_block=128, dropout=0.1, num_embeddings=LinearReLUEmbeddings(x.shape[1], 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0003)
    best, last, state = np.inf, 0, None
    for epoch in range(150):
        model.train()
        for idx in torch.randperm(len(train)).split(128):
            loss = (model(features[train[idx.numpy()]]).squeeze(-1) - targets[idx, None]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            error = (model(features[val]).mean(dim=1).flatten() - validation).square().mean().item()
        if error < best:
            best, last = error, epoch
            state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch - last >= 20:
            break
    if state is None:
        raise ValueError("TabM did not produce a finite validation result.")
    model.load_state_dict(state)
    with torch.no_grad():
        prediction = torch.cat([model(batch).mean(dim=1).flatten() for batch in features.split(256)])
    return prediction.numpy().astype(float) * scale + center


def predict(x, train, val, y_train, y_val, seed):
    x = StandardScaler().fit(x[train]).transform(x)
    trees = ExtraTreesRegressor(n_estimators=256, random_state=seed, n_jobs=1)
    cat = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, thread_count=1,
                            random_seed=seed, verbose=False, allow_writing_files=False)
    xgb = XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.05, n_jobs=1,
                       random_state=seed, early_stopping_rounds=35, tree_method="hist")
    trees.fit(x[train], y_train)
    cat.fit(x[train], y_train, eval_set=(x[val], y_val), early_stopping_rounds=35, use_best_model=True)
    xgb.fit(x[train], y_train, eval_set=[(x[val], y_val)], verbose=False)
    neural = tabm_predictions(x, train, val, y_train, y_val, seed)
    preds = np.column_stack([trees.predict(x), cat.predict(x), xgb.predict(x), neural])
    ensemble = LinearRegression(positive=True).fit(preds[val], y_val)
    return np.column_stack([preds, ensemble.predict(preds)])


def feature_matrix(rows):
    """Use the same seven inputs and log transforms for every network predictor."""
    x = rows[FEATURES].to_numpy(dtype=float, copy=True)
    for name in ("batch_size", "max_units", "learning_rate", "weight_decay"):
        j = FEATURES.index(name)
        x[:, j] = np.log(x[:, j])
    return x


def fit_task(task):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows = pd.read_parquet(DATA, filters=[("task", "=", task)]).sort_values("config")
    task_id = int(rows.openml_task.iloc[0])
    x = feature_matrix(rows)
    y = rows.accuracy.to_numpy(dtype=float)
    output = []
    for seed in SEEDS:
        train, val, _, _ = partition(task_id, seed, len(rows))
        predictions = predict(x, train, val, y[train], y[val], seed)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Nonfinite predictions for {task}, {seed}")
        output.append(predictions)
        print(task, seed, flush=True)
    path = CACHE / f"{task_id}.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, predictions=np.stack(output), config=rows.config.to_numpy(), seeds=SEEDS)
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True, parents=True)
    if any(CACHE.glob("*.npz")):
        parser.error(f"Predictions already exist in {CACHE}. Use a fresh checkout for a new fit.")
    tasks = pd.read_parquet(DATA, columns=["task", "openml_task"]).drop_duplicates()
    if not tasks.openml_task.is_unique or not tasks.task.is_unique:
        raise ValueError("Task names and task IDs must correspond one to one.")
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        done = list(workers.map(fit_task, tasks.task))
    print("Completed", len(done), "tasks and", len(done) * len(SEEDS), "splits.")


if __name__ == "__main__":
    main()
