"""Origin-style figures for the workshop talk, in the paper's landscape colors; written to slides/figures/<name>/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

import origin_style as osty

SLIDES = Path(__file__).resolve().parents[1]
DATA = SLIDES / "data"
FIG = SLIDES / "figures"
WETLAB = DATA / "wetlab"
BUDGETS = [8, 16, 32, 64, 128, 256]

ORDER = ["av_gfp", "gb1", "tf_bind_8", "trpb"]
LABEL = {"av_gfp": "avGFP", "gb1": "GB1", "tf_bind_8": "TF-Bind-8", "trpb": "TrpB"}
COLOR = {"av_gfp": "#9467BD", "gb1": "#2CA02C", "tf_bind_8": "#1F77B4", "trpb": "#FF7F0E"}
MARKER = {"av_gfp": "o", "gb1": "s", "tf_bind_8": "^", "trpb": "D"}
GREY = "#808080"
MODEL = {"geomix": ("GeoMix", "#2F5597"), "smited": ("SMI-TED-IC", "#C55A11")}


def save(fig, name, data):
    osty.save(fig, FIG / name / name, data, formats=("png", "svg"))


def budget_axis(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(6.5, 310)
    ax.set_xlabel("Tests B")


def audit():
    ranks = pd.read_csv(DATA / "fig2_audit_ranks.csv")
    recall = pd.read_csv(DATA / "fig2_audit_recall.csv")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.3})
    rows = ORDER[::-1]
    for row, name in enumerate(rows):
        values = np.sort(ranks.loc[ranks.landscape.eq(name), "R_delta"].to_numpy(float))
        for r in np.unique(values):
            n = int((values == r).sum())
            offsets = np.linspace(-0.3, 0.3, n) if n > 1 else np.zeros(1)
            ax_a.plot(np.full(n, r), row + offsets, ls="none", marker="o", ms=6, color=COLOR[name], alpha=0.6,
                      markeredgewidth=0.5)
        ax_a.plot(np.median(values), row, "D", ms=13, markerfacecolor="white", markeredgecolor="black",
                  markeredgewidth=2.0, zorder=5)
    ax_a.set_xscale("log")
    ax_a.set(xlim=(0.8, 700), ylim=(-0.6, 3.6), xlabel="First Δ-witness rank $R_\\Delta$")
    ax_a.set_xticks([1, 10, 100], ["1", "10", "100"])
    ax_a.set_yticks(range(4), [LABEL[n] for n in rows])
    ax_a.yaxis.set_minor_locator(NullLocator())
    median = Line2D([], [], ls="none", marker="D", ms=11, markerfacecolor="white", markeredgecolor="black",
                    markeredgewidth=2.0, label="median")
    ax_a.legend(handles=[median], loc="lower right", handletextpad=0.3)

    for name in ORDER:
        part = recall[recall.landscape.eq(name)]
        ax_b.plot(BUDGETS, 100 * part.proxy_recall, marker=MARKER[name], color=COLOR[name], lw=2.0,
                  markeredgecolor=COLOR[name])
        ax_b.plot(BUDGETS, 100 * part.random_recall, marker=MARKER[name], color=GREY, ls="--", lw=1.4,
                  markerfacecolor="white", markeredgecolor=GREY, markeredgewidth=1.2)
    ax_b.axvline(16, color="black", ls=":", lw=1.2, zorder=0)
    ax_b.text(16, 103, "B = 16", ha="center", va="bottom")
    budget_axis(ax_b)
    ax_b.set(ylim=(0, 102), ylabel="Witness found within B (%)")
    keys = [Line2D([], [], marker=MARKER[n], color=COLOR[n], markeredgecolor=COLOR[n], lw=2.0, label=LABEL[n])
            for n in ORDER]
    keys.append(Line2D([], [], color=GREY, lw=1.4, ls="--", label="random order"))
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=5, columnspacing=1.6)
    save(fig, "audit", recall)


def shuffle():
    summary = pd.read_csv(DATA / "rank_shuffle_summary.csv")
    means = summary.groupby(["landscape", "condition"]).mean_recall_delta_16.mean().unstack()
    conditions = {"identity": "Model order", "top_1pct_shuffle": "Shuffle top 1%", "global_shuffle": "Shuffle all"}
    shades = ["#000000", "#7F7F7F", "#FFFFFF"]
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    pos, w = np.arange(len(ORDER)), 0.26
    for i, (key, label) in enumerate(conditions.items()):
        ax.bar(pos + (i - 1) * w, 100 * means.loc[ORDER, key], w, color=shades[i], label=label, lw=1.2)
    ax.set_xticks(pos, [LABEL[n] for n in ORDER])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(ylabel="Witness found within 16 tests (%)", ylim=(0, 100), xlim=(-0.55, 3.55))
    data = means.loc[ORDER, list(conditions)].rename(columns=conditions).mul(100).round(1)
    save(fig, "shuffle", data.reset_index().rename(columns={"landscape": "Landscape"}))


def parity():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), sharey=True)
    lo, hi = -2.6, 1.6
    data = {}
    for ax, (folder, (label, color)) in zip(axes, MODEL.items()):
        pred = pd.read_csv(WETLAB / folder / "calisol/predictions.csv")
        y, p = pred.measured_log10_ic_ms_cm, pred.predicted_log10_ic_ms_cm
        r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        ax.plot([lo, hi], [lo, hi], ls="--", color="0.4", lw=1.2, zorder=0)
        ax.plot(y, p, ls="none", marker="o", ms=2.5, color=color, alpha=0.5, markeredgewidth=0)
        ax.text(0.05, 0.95, f"{label}\n$R^2$ = {r2:.2f}", transform=ax.transAxes, va="top",
                color=color)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal", xlabel="Measured")
        ax.set_xticks([-2, -1, 0, 1])
        ax.set_yticks([-2, -1, 0, 1])
        ax.tick_params(which="both", top=False, right=False)
        data[f"{label} measured log10 IC (mS/cm)"], data[f"{label} predicted log10 IC (mS/cm)"] = y, p
    axes[0].set_ylabel("Predicted")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "calisol_parity", data)


def electrolytes():
    table = pd.read_csv(SLIDES / "data/electrolytes.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 5.8), gridspec_kw={"hspace": 0.45, "wspace": 0.06})
    rows = []
    for r, (pool, top) in enumerate([("carbonates", 9.0), ("ethers", 14.0)]):
        for c, (key, (label, color)) in enumerate(MODEL.items()):
            ax = axes[r, c]
            part = table[table.pool.eq(pool)].sort_values(key, ascending=False).reset_index(drop=True)
            pick = part.measured[0]
            better = part.index[part.measured > pick]
            witness = better[0] if len(better) else None
            shade = ["#D9D9D9"] * len(part)
            shade[0] = color
            if witness is not None:
                shade[witness] = "black"
            ax.bar(part.index, part.measured, 0.45, color=shade, edgecolor="black", lw=1.0)
            ax.axhline(pick, color=color, ls="--", lw=1.4, zorder=0)
            if witness is None:
                ax.text(-0.22, pick + 0.04 * top, "pick is best", va="bottom", fontweight="bold")
            else:
                ax.text(witness, part.measured[witness] + 0.04 * top, f"$R$ = {witness + 1}", ha="center",
                        va="bottom", fontweight="bold")
            ax.set_xticks(part.index, part.solvent.str.replace("PC:DEC ", "PC:DEC\n"), fontsize=12)
            if not r:
                ax.set_title(label, color=color, fontweight="bold")
            else:
                ax.set_xlabel("Model's ranking →")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.set(ylim=(0, top), xlim=(-0.6, len(part) - 0.4))
            ax.set_yticks(range(0, int(top) + 1, 2 if pool == "carbonates" else 5))
            if c:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel("σ (mS cm$^{-1}$)")
            rows += [{"pool": pool, "model": label, "test": i + 1, "solvent": s, "measured": m}
                     for i, (s, m) in enumerate(zip(part.solvent, part.measured))]
    fig.subplots_adjust(left=0.1, bottom=0.2, top=0.93)
    for r, pool in enumerate(["Carbonates", "Ethers"]):
        box = axes[r, 0].get_position()
        fig.text(0.015, (box.y0 + box.y1) / 2, pool, rotation=90, ha="center", va="center", fontweight="bold",
                 fontsize=16)
    keys = [plt.Rectangle((0, 0), 1, 1, fc="#D9D9D9", ec="black", label="other solvents"),
            plt.Rectangle((0, 0), 1, 1, fc="black", ec="black", label="first better (witness)")]
    keys += [plt.Rectangle((0, 0), 1, 1, fc=color, ec="black", label=f"{label} pick") for label, color in MODEL.values()]
    fig.legend(handles=keys, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncols=4, columnspacing=1.4)
    save(fig, "electrolytes", pd.DataFrame(rows))


def repair():
    removal = pd.read_csv(DATA / "fig3_regret_removal.csv")
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    for name in ORDER:
        part = removal[removal.landscape.eq(name)]
        ax.fill_between(BUDGETS, 100 * part["low"], 100 * part["high"], color=COLOR[name], alpha=0.12, lw=0)
        ax.plot(BUDGETS, 100 * part["mean"], marker=MARKER[name], color=COLOR[name], label=LABEL[name])
    ax.axhline(0, color=GREY, ls="--", lw=1.2)
    budget_axis(ax)
    ax.set(ylim=(-5, 100), ylabel="Selection regret removed (%)")
    ax.legend(loc="upper left")
    save(fig, "repair", removal)


if __name__ == "__main__":
    for make in (audit, shuffle, parity, electrolytes, repair):
        make()
