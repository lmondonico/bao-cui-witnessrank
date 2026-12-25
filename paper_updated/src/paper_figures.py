"""Origin-style versions of the audit, repair, model-selection and appendix figures, from paper_updated/data/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from paper_updated.src import origin_style as osty

matplotlib.rcParams["lines.markeredgecolor"] = "auto"

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
BUDGETS = [8, 16, 32, 64, 128, 256]
GREY = "#808080"

LANDSCAPES = ["tf_bind_8", "trpb", "gb1", "av_gfp"]
LABEL = {"av_gfp": "avGFP", "gb1": "GB1", "tf_bind_8": "TF-Bind-8", "trpb": "TrpB"}
COLOR = {"av_gfp": "#9467BD", "gb1": "#2CA02C", "tf_bind_8": "#1F77B4", "trpb": "#FF7F0E"}
MARKER = {"av_gfp": "o", "gb1": "s", "tf_bind_8": "^", "trpb": "D"}
MODELS = {"pairwise_ridge": ("pairwise ridge", "#0000FF", "s"), "extra_trees": ("ExtraTrees", "#008080", "^"),
          "ranking": ("ranking", "#7030A0", "o"), "com": ("conservative", "#B2182B", "D")}


def save(fig, name):
    osty.save(fig, FIG / name, None, formats=("png",))


def budget_axis(ax, label="Budget $B$"):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(6.5, 310)
    ax.set_xlabel(label)


def categorical_y(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.yaxis.set_minor_locator(NullLocator())


def audit():
    ranks = pd.read_csv(DATA / "fig2_audit_ranks.csv")
    recall = pd.read_csv(DATA / "fig2_audit_recall.csv")
    order = ["av_gfp", "gb1", "tf_bind_8", "trpb"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.8), gridspec_kw={"width_ratios": [1.05, 1.0],
                                                                            "wspace": 0.3})
    bins = [2, 3, 4, 5, 6, 9, 17, np.inf]
    counts = np.array([np.histogram(ranks.loc[ranks.landscape == name, "R_delta"], bins)[0]
                       for name in order])
    totals = counts.sum(axis=1)
    shares = counts / totals[:, None]
    ax_a.imshow(shares, cmap="Blues", vmin=0, vmax=0.5, aspect="auto", interpolation="nearest")
    for (row, col), count in np.ndenumerate(counts):
        ax_a.text(col, row, str(count), ha="center", va="center", fontsize=16,
                  color="white" if shares[row, col] >= 0.3 else "black")
    ax_a.set_yticks(range(len(order)), [f"{LABEL[n]} ({total})" for n, total in zip(order, totals)])
    ax_a.set_xticks(range(len(bins) - 1), ["2", "3", "4", "5", "6–8", "9–16", ">16"])
    ax_a.set_xlabel("Witness rank $R_\\Delta$")
    osty.image_axes(ax_a)

    for name in order:
        part = recall[recall.landscape.eq(name)]
        ax_b.plot(BUDGETS, part.proxy_recall, marker=MARKER[name], color=COLOR[name], lw=2.0)
        ax_b.plot(BUDGETS, part.random_recall, marker=MARKER[name], color=GREY, markerfacecolor="white",
                  markeredgecolor=GREY, ls="--", lw=1.5)
    ax_b.axvline(16, color="black", ls=":", lw=1.2, zorder=0)
    ax_b.text(16, 1.03, "$B$ = 16", ha="center", va="bottom", fontsize=14)
    budget_axis(ax_b)
    ax_b.set(ylim=(0, 1.02), ylabel="Certification recall")
    handles = [Line2D([], [], color=COLOR[n], marker=MARKER[n], lw=2.0, label=LABEL[n]) for n in order]
    handles.append(Line2D([], [], color=GREY, ls="--", lw=1.5, label="random order"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=5, columnspacing=1.6)
    fig.subplots_adjust(bottom=0.25)
    osty.panel_labels([ax_a, ax_b])
    save(fig, "fig2_audit")


def repair():
    removal = pd.read_csv(DATA / "fig3_regret_removal.csv")
    gain = pd.read_csv(DATA / "fig3_gain_over_random.csv").set_index("landscape")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"width_ratios": [1.15, 1.0],
                                                                            "wspace": 0.38})
    for name in LANDSCAPES:
        part = removal[removal.landscape.eq(name)]
        ax_a.fill_between(BUDGETS, part["low"], part["high"], color=COLOR[name], alpha=0.12, lw=0)
        ax_a.plot(BUDGETS, part["mean"], marker=MARKER[name], color=COLOR[name], lw=2.0)
    ax_a.axhline(0, color=GREY, ls="--", lw=1.2)
    ax_a.text(9, 0.035, "no improvement", color="0.3", fontsize=13)
    budget_axis(ax_a)
    ax_a.set(ylim=(-0.03, 1.0), ylabel="Mean $L_B / G_{\\mathrm{verifier}}$")

    rows = LANDSCAPES[::-1]
    for row, name in enumerate(rows):
        v = gain.loc[name]
        ax_b.errorbar(v.mean_difference, row, xerr=[[v.mean_difference - v.ci95_low], [v.ci95_high - v.mean_difference]],
                      fmt=MARKER[name], color=COLOR[name], ms=9, capsize=4, lw=1.8)
    ax_b.axvline(0, color=GREY, ls="--", lw=1.2)
    ax_b.text(0.02, 3.42, "no difference", color="0.3", fontsize=13, va="center")
    categorical_y(ax_b, [LABEL[n] for n in rows])
    ax_b.set(xlim=(-0.08, 0.71), ylim=(-0.6, 3.7))
    ax_b.set_xlabel("Gain in regret removed\n(top-$B$ over random, $B$ = 256)")
    handles = [Line2D([], [], color=COLOR[n], marker=MARKER[n], lw=2.0, label=LABEL[n]) for n in LANDSCAPES]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=4, columnspacing=1.6)
    fig.subplots_adjust(bottom=0.3)
    osty.panel_labels([ax_a, ax_b])
    save(fig, "figA_certified_repair")


def selection_cases(frame):
    rows = []
    for (landscape, seed), g in frame[frame.newcomer.eq("")].groupby(["landscape", "seed"]):
        full = g.loc[g.validation_r2.idxmax()]
        rows.append({"study": "existing", "landscape": landscape, "seed": seed,
                     "protocol": g[g.chosen].deployed_best.mean(), "r2_16": (g.small_r2_share * g.deployed_best).sum(),
                     "r2_all": full.deployed_best, "best": g.deployed_best.max(), "average": g.deployed_best.mean()})
    for (landscape, seed, newcomer), g in frame[frame.newcomer.ne("")].groupby(["landscape", "seed", "newcomer"]):
        new, existing = g[g.model.eq(newcomer)].iloc[0], g[g.model.ne(newcomer)]
        full = existing.loc[existing.validation_r2.idxmax()]
        rows.append({"study": "newcomer", "landscape": landscape, "seed": seed,
                     "protocol": new.deployed_best if new.beats_choice else existing[existing.chosen].deployed_best.mean(),
                     "r2_16": float(new.small_r2_final),
                     "r2_all": new.deployed_best if new.validation_r2 > full.validation_r2 else full.deployed_best,
                     "best": g.deployed_best.max(), "average": g.deployed_best.mean()})
    return pd.DataFrame(rows)


RULES = ["protocol", "r2_16", "r2_all"]


def gain_statistics(cases, rng):
    """Resample whole splits so the four comparisons within a split stay paired."""
    by_split = cases.groupby("seed")[[*RULES, "best", "average"]].mean().to_numpy()
    gains = by_split[:, :-1] - by_split[:, -1:]
    n = len(gains)
    # Each row gives the multiplicity of each split in a bootstrap sample.
    draws = rng.multinomial(n, np.full(n, 1 / n), size=100_000) @ gains
    if (draws[:, -1] <= 0).any():
        raise ValueError("No gain over random choice in a bootstrap sample.")
    total = gains.sum(axis=0)
    share = total[:-1] / total[-1]
    se = (draws[:, :-1] / draws[:, -1:]).std(axis=0, ddof=1)
    return share, se


def model_selection():
    cases = selection_cases(pd.read_csv(DATA / "model_selection.csv", keep_default_na=False))
    rng = np.random.default_rng(253)
    names = ["tf_bind_8", "trpb", "gb1"]
    styles = [("Witness rank protocol", "#A52824", "o"),
              ("$R^2$ on 16 examples", "#555555", "s"),
              ("$R^2$ on all validation examples", "#225C92", "^")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (study, title) in zip(axes, [("existing", "Choosing among four models"),
                                         ("newcomer", "Screening a new model")]):
        ax.axhline(0, color="#555555", lw=1.1)
        ax.axhline(100, color="#555555", ls="--", lw=1.1)
        for i, name in enumerate(names):
            part = cases[cases.study.eq(study) & cases.landscape.eq(name)]
            share, se = gain_statistics(part, rng)
            for j, (label, color, marker) in enumerate(styles):
                ax.errorbar(i + (j - 1) * 0.22, 100 * share[j], yerr=100 * se[j],
                            fmt=marker, ms=8, color=color, mec=color, elinewidth=1.9,
                            capsize=4, capthick=1.6, label=label if i == 0 else None)
        ax.set_xticks(range(len(names)), [LABEL[n] for n in names])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_title(title, fontsize=16)
    axes[0].set_ylim(-55, 110)
    axes[0].set_yticks([-50, -25, 0, 25, 50, 75, 100])
    axes[0].set_ylabel("Available gain recovered (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3)
    fig.subplots_adjust(bottom=0.24)
    osty.panel_labels(axes)
    save(fig, "fig3_model_selection")


def probe_policies():
    table = pd.read_csv(DATA / "figA_probe_policies.csv")
    policies = {"top_b": ("top-$B$", "#1F77B4", "o"), "local_neighborhood": ("local neighborhood", "#FF7F0E", "s"),
                "ensemble_disagreement": ("disagreement", "#2CA02C", "^"),
                "diversity_high_ranked": ("diversity", "#9467BD", "D"), "random": ("random", GREY, "o")}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"wspace": 0.3})
    for policy, (label, color, marker) in policies.items():
        part = table[table.policy.eq(policy)]
        dashed = policy == "random"
        for ax, column in zip(axes, ("recall", "removal")):
            ax.fill_between(BUDGETS, part[f"{column}_low"], part[f"{column}_high"], color=color, alpha=0.1, lw=0)
            ax.plot(BUDGETS, part[f"{column}_mean"], marker=marker, color=color, ls="--" if dashed else "-",
                    markerfacecolor="white" if dashed else color, lw=2.0)
    for ax in axes:
        budget_axis(ax)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Certification recall")
    axes[1].set_ylabel("Mean $L_B / G_{\\mathrm{verifier}}$")
    handles = [Line2D([], [], color=c, marker=m, ls="--" if p == "random" else "-", lw=2.0,
                      markerfacecolor="white" if p == "random" else c, label=l)
               for p, (l, c, m) in policies.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=5, columnspacing=1.4)
    fig.subplots_adjust(bottom=0.27)
    osty.panel_labels(axes)
    save(fig, "figA_probe_policies")


def published_methods():
    regret = pd.read_csv(DATA / "figA_published_methods_regret.csv")
    recall = pd.read_csv(DATA / "figA_published_methods_recall.csv").set_index(["pipeline", "landscape", "budget"])
    names = ["tf_bind_8", "trpb", "gb1"]
    pipelines = {"ranking": "#7030A0", "conservative": "#B2182B"}
    fig = plt.figure(figsize=(13.0, 5.0))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.42)
    ax_a = fig.add_subplot(outer[0])
    grid = outer[1].subgridspec(2, 1, hspace=0.35)
    heat = [fig.add_subplot(grid[0]), fig.add_subplot(grid[1])]
    rows = names[::-1]
    for row, name in enumerate(rows):
        for offset, (pipeline, color) in zip((0.15, -0.15), pipelines.items()):
            values = regret.loc[regret.pipeline.eq(pipeline) & regret.landscape.eq(name), "g_verifier"].to_numpy()
            center = np.median(values)
            ax_a.errorbar(center, row + offset, xerr=[[center - values.min()], [values.max() - center]], fmt="o",
                          color=color, ms=9, capsize=4, lw=1.8)
    ax_a.set_xscale("log")
    ax_a.set(xlim=(0.0015, 2.6), ylim=(-0.6, 2.6), xlabel="Selection regret")
    categorical_y(ax_a, [LABEL[n] for n in rows])
    for ax, (pipeline, color) in zip(heat, pipelines.items()):
        base = np.asarray(to_rgb(color))
        values = np.array([[recall.loc[(pipeline, name, b), "recall"] for b in BUDGETS] for name in names])
        for (i, j), v in np.ndenumerate(values):
            ax.add_patch(plt.Rectangle((j - 0.45, i - 0.38), 0.9, 0.76, fc=1 - (1 - base) * v**2, ec="none"))
            ax.text(j, i, "1" if np.isclose(v, 1) else f"{v:.1f}".lstrip("0"), ha="center", va="center",
                    color="white" if v >= 0.8 else "black", fontsize=13, fontweight="bold")
        osty.image_axes(ax)
        ax.set(xlim=(-0.5, len(BUDGETS) - 0.5), ylim=(2.5, -0.5))
        ax.set_yticks(range(3), [LABEL[n] for n in names])
        ax.set_xticks(range(len(BUDGETS)), [str(b) for b in BUDGETS])
        ax.tick_params(labelbottom=ax is heat[1])
        ax.set_title(f"{pipeline}: certification recall", color=color, fontsize=14, loc="left")
    heat[1].set_xlabel("Budget $B$")
    handles = [Line2D([], [], ls="none", marker="o", ms=9, color=c, label=p) for p, c in pipelines.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=2, columnspacing=1.6)
    fig.subplots_adjust(bottom=0.25)
    osty.panel_labels([ax_a, heat[0]])
    save(fig, "figA_published_methods")


def scaling():
    rows = pd.read_csv(DATA / "figA_scaling_rank_measured.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True,
                             gridspec_kw={"width_ratios": [4, 5, 5], "wspace": 0.12})
    for ax, name in zip(axes, ["tf_bind_8", "trpb", "gb1"], strict=True):
        ranks = rows[rows.dataset.eq(name)].pivot(index="selection_size", columns="model", values="median_R")
        x = np.arange(len(ranks))
        for j, (model, (label, color, marker)) in enumerate(MODELS.items()):
            ax.plot(x + 0.19 * (j - 1.5), ranks[model], ls="none", marker=marker,
                    color=color, ms=7.5, label=label)
        ax.set_xticks(x, [f"{n:,}" for n in ranks.index], rotation=35, ha="right", rotation_mode="anchor")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(-0.55, len(x) - 0.45), ylim=(1.55, 6.45), yticks=range(2, 7), title=LABEL[name])
    axes[0].set_ylabel("Median witness rank $R$")
    axes[1].set_xlabel("Pool size $N$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4)
    fig.subplots_adjust(bottom=0.39)
    save(fig, "figA_scaling_rank")


if __name__ == "__main__":
    for make in (audit, repair, model_selection, probe_policies, published_methods, scaling):
        make()
