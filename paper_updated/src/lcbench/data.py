"""Extract the seven configuration inputs and epoch-50 validation accuracy from LCBench."""
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "data/lcbench/raw/data_2k_lw.zip"
DATA = ROOT / "data/lcbench/configurations.parquet"
OUTPUT = ROOT / "paper_updated/data/lcbench"
CACHE = ROOT / "results/lcbench"
URL = "https://ndownloader.figshare.com/files/21188598"
SHA256 = "e1e286b8908e079b18951f06536cae11757517b2ff294d73d0f5427b2911ffa7"
FEATURES = ["batch_size", "learning_rate", "momentum", "weight_decay",
            "num_layers", "max_units", "max_dropout"]


def prepare():
    ARCHIVE.parent.mkdir(exist_ok=True, parents=True)
    if not ARCHIVE.exists():
        tmp = ARCHIVE.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=180) as incoming, tmp.open("wb") as f:
            shutil.copyfileobj(incoming, f)
        tmp.replace(ARCHIVE)
    with ARCHIVE.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("LCBench archive does not match the pinned release.")
    with zipfile.ZipFile(ARCHIVE) as z, z.open("data_2k_lw.json") as f:
        raw = json.load(f)
    rows = []
    for task, configs in raw.items():
        for key, item in configs.items():
            log = item["log"]
            epoch = log["epoch"].index(50)
            rows.append(dict(task=task, config=int(key), openml_task=item["results"]["OpenML_task_id"],
                             accuracy=log["Train/val_accuracy"][epoch],
                             **{k: item["config"][k] for k in FEATURES}))
    frame = pd.DataFrame(rows).sort_values(["task", "config"]).reset_index(drop=True)
    # The lightweight JSON represents the one-layer setting as true.
    frame["num_layers"] = frame["num_layers"].astype(int)
    if set(frame.num_layers) != {1, 2, 3, 4}:
        raise ValueError("Unexpected layer-count encoding.")
    if frame.duplicated(["task", "config"]).any() or frame.duplicated(["task", *FEATURES]).any():
        raise ValueError("Check repeated configuration keys or inputs before splitting.")
    if not np.isfinite(frame[FEATURES + ["accuracy"]]).all().all():
        raise ValueError("Inspect nonfinite features or scores before splitting.")
    if not frame.accuracy.between(0, 100).all() or frame.accuracy.max() <= 1:
        raise ValueError("Expected accuracy in percentage points.")
    print(frame.groupby("task").agg(n=("config","size"), openml=("openml_task","first")).to_string())
    print(len(frame), "configurations on", frame.task.nunique(), "tasks")
    frame.to_parquet(DATA, index=False)


if __name__ == "__main__":
    prepare()
