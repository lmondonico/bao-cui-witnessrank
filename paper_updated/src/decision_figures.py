"""Held-out outcomes when the new predictor led on predictive accuracy."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

from paper_updated.src import origin_style
from paper_updated.src.lcbench.report import predictor_tables


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"


def comparison_counts():
    """Restrict to calibrated splits where the new predictor led on held-out R²."""
    seq = pd.read_csv(DATA / "selection_controls.csv", float_precision="round_trip")
    seq = seq[seq.ensemble_held_out_r2 > seq.best_single_held_out_r2]
    groups = {label: seq[seq.landscape.eq(key)] for key, label in
              [("trpb", "TrpB"), ("gb1", "GB1"), ("tf_bind_8", "TF-Bind-8")]}
    differences = {label: df.ensemble - df.protocol for label, df in groups.items()}
    counts = {label: [(diff > 0).sum(), (diff == 0).sum(), (diff < 0).sum()]
              for label, diff in differences.items()}
    sequence = pd.DataFrame.from_dict(counts, orient="index", columns=["Better", "Equal", "Worse"])
    splits, audits, new = [pd.read_csv(DATA / "lcbench" / name, float_precision="round_trip")
                           for name in ("splits.csv", "audits.csv", "tabicl.csv")]
    _, outcomes, _ = predictor_tables(splits, audits, new)
    network = outcomes.rename(index={"Ensemble": "Network ensemble"})
    return pd.concat([sequence, network[sequence.columns]])


def replacements():
    counts = comparison_counts()
    panels = [
        ("Protein and DNA", ["TF-Bind-8", "TrpB", "GB1"]),
        ("Neural network tuning", ["Network ensemble", "TabICLv2"]),
    ]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 5.4),
                             gridspec_kw={"height_ratios": [3, 2], "hspace": .50})
    fig.subplots_adjust(left=.22, right=.98, top=.92, bottom=.26)
    for ax, (title, rows) in zip(axes, panels, strict=True):
        panel = counts.loc[rows]
        totals = panel.sum(axis=1)
        y = np.arange(len(rows))
        left = np.zeros(len(rows))
        for outcome, color in [("Better", "#1F5987"), ("Equal", "white"), ("Worse", "#F4B875")]:
            pct = (100 * panel[outcome] / totals).to_numpy()
            bars = ax.barh(y, pct, height=.69, left=left, color=color, label=outcome, lw=1.2)
            ax.bar_label(bars, labels=[f"{x:.1f}" for x in pct], label_type="center",
                         fontsize=14, color="white" if outcome == "Better" else "black")
            left += pct
        labels = [("Ensemble" if name == "Network ensemble" else name) + f" ({n})"
                  for name, n in totals.items()]
        ax.set_yticks(y, labels)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(0, 100), xticks=range(0, 101, 20), ylim=(len(rows) - .5, -.5))
        ax.set_title(title, pad=8)
    axes[1].set_xlabel("Share of splits (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, fontsize=14,
               handlelength=1.55)
    origin_style.panel_labels(axes)
    origin_style.save(fig, FIG / "fig_replacement", None, formats=("pdf", "png"))


if __name__ == "__main__":
    replacements()
