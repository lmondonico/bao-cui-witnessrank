"""Held-out outcomes when the new ensemble led on predictive accuracy."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullLocator

from paper_updated.src import origin_style


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"


def comparison_counts():
    """Restrict to calibrated splits where the new ensemble led on held-out R²."""
    seq = pd.read_csv(DATA / "selection_controls.csv", float_precision="round_trip")
    seq = seq[seq.ensemble_held_out_r2 > seq.best_single_held_out_r2]
    groups = {label: seq[seq.landscape.eq(key)] for key, label in
              [("trpb", "TrpB"), ("gb1", "GB1"), ("tf_bind_8", "TF-Bind-8")]}
    index = ["task", "seed"]
    audits = pd.read_csv(DATA / "lcbench/audits.csv", float_precision="round_trip")
    r2 = audits.pivot(index=index, columns="model", values="held_out_r2")
    higher = r2.Ensemble > r2.drop(columns="Ensemble").max(axis=1)
    splits = pd.read_csv(DATA / "lcbench/splits.csv", float_precision="round_trip").set_index(index)
    groups["Neural networks"] = splits.loc[splits.decision & higher]
    counts = {}
    for label, df in groups.items():
        diff = df.ensemble - df.protocol
        counts[label] = [(diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()]
    return pd.DataFrame.from_dict(counts, orient="index", columns=["Better", "Equal", "Worse"])


def replacements():
    counts = comparison_counts()
    networks = counts.loc["Neural networks"]
    sequences = counts.drop(index="Neural networks").sum()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.65))
    fig.subplots_adjust(wspace=.29)
    for ax, name, values, step in [
        (axes[0], "Protein and DNA sequences", sequences, 5),
        (axes[1], "Network configurations", networks, 25),
    ]:
        bars = ax.bar(range(3), values, width=.65, color=["#237863", "#ACB6C0", "#B7562C"])
        ax.bar_label(bars, padding=3, fontsize=16, weight="bold")
        ax.set_title(f"{name} ({values.sum()} splits)", fontsize=16, pad=10)
        ax.set_xticks(range(3), ["Higher", "Equal", "Lower"], fontsize=15)
        ax.set_yticks(range(0, 6 * step + 1, step))
        ax.set_ylim(0, 6 * step + step / 3)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylabel("Number of splits", fontsize=15)
    fig.supxlabel("Best score on the new model's shortlist relative to the incumbent's", y=-.13, fontsize=16)
    origin_style.save(fig, FIG / "fig_replacement", None, formats=("png",))


if __name__ == "__main__":
    replacements()
