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
        ("Network search", ["Network ensemble", "TabICLv2"]),
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.6, 4.4),
                             gridspec_kw={"width_ratios": [3, 2], "wspace": 0.10})
    fig.subplots_adjust(bottom=0.30)
    for ax, (title, rows) in zip(axes, panels, strict=True):
        panel = counts.loc[rows]
        totals = panel.sum(axis=1)
        x = np.arange(len(rows))
        bottom = np.zeros(len(rows))
        for outcome, color in [("Better", "#207462"), ("Equal", "#D4DAE0"), ("Worse", "#AD512C")]:
            heights = (100 * panel[outcome] / totals).to_numpy()
            bars = ax.bar(x, heights, width=.70, bottom=bottom, color=color, label=outcome)
            ax.bar_label(bars, labels=panel[outcome].tolist(), label_type="center",
                         fontsize=14, color="black" if outcome == "Equal" else "white", weight="bold")
            bottom += heights
        ax.set_title(title, pad=9)
        labels = [("Ensemble" if name == "Network ensemble" else name) + f"\n({total} splits)"
                  for name, total in totals.items()]
        ax.set_xticks(x, labels)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-.55, len(rows) - .45)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Share of splits (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, fontsize=14)
    origin_style.panel_labels(axes)
    origin_style.save(fig, FIG / "fig_replacement", None, formats=("png",))


if __name__ == "__main__":
    replacements()
