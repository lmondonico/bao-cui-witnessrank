"""Origin-style versions of the audit, repair, model-selection and appendix figures, from paper_updated/data/."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

from paper_updated.src import origin_style as osty

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
BUDGETS = [8, 16, 32, 64, 128, 256]
# Keep the marks at 0 and 1 clear of the ticks on the opposite edges.
FRACTION_LIMITS = (-0.04, 1.06)
GREY = "#808080"
BLUE, PALE_BLUE, ORANGE = "#1F5987", "#DFEAF2", "#F4B875"

LANDSCAPES = ["tf_bind_8", "trpb", "gb1", "av_gfp"]
LABEL = {"av_gfp": "avGFP", "gb1": "GB1", "tf_bind_8": "TF-Bind-8", "trpb": "TrpB"}
COLOR = {"av_gfp": "#9467BD", "gb1": "#2CA02C", "tf_bind_8": "#1F77B4", "trpb": "#FF7F0E"}
MARKER = {"av_gfp": "o", "gb1": "s", "tf_bind_8": "^", "trpb": "D"}


def save(fig, name):
    osty.save(fig, FIG / name, None, formats=("pdf", "png"))


def budget_axis(ax, label="Budget $B$"):
    ax.set_xscale("log", base=2)
    ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
    # One whole-number subdivision between consecutive powers of two.
    ax.xaxis.set_minor_locator(FixedLocator([3 * b // 2 for b in BUDGETS[:-1]]))
    ax.xaxis.set_minor_formatter(NullFormatter())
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
        ax_b.plot(BUDGETS, part.proxy_recall, marker=MARKER[name], color=COLOR[name],
                  lw=2.0, label=LABEL[name])
        ax_b.plot(BUDGETS, part.random_recall, marker=MARKER[name], color=GREY, markerfacecolor="white",
                  markeredgecolor=GREY, markeredgewidth=1, ls="--", lw=1.5)
    ax_b.axvline(16, color="black", ls=":", lw=1.2, zorder=0)
    ax_b.text(16, 1.08, "$B$ = 16", ha="center", va="bottom", fontsize=14)
    budget_axis(ax_b)
    ax_b.set(ylim=FRACTION_LIMITS, ylabel="Certification recall")
    handles, _ = ax_b.get_legend_handles_labels()
    handles.append(Line2D([], [], color=GREY, ls="--", lw=1.5, label="Random order"))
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
        ax_a.plot(BUDGETS, part["mean"], marker=MARKER[name], color=COLOR[name],
                  lw=2.0, label=LABEL[name])
    budget_axis(ax_a)
    ax_a.set(ylim=(0, 1.0), ylabel="Mean $L_B / G_{\\mathrm{verifier}}$")

    rows = LANDSCAPES[::-1]
    for row, name in enumerate(rows):
        v = gain.loc[name]
        ax_b.errorbar(v.mean_difference, row, xerr=[[v.mean_difference - v.ci95_low], [v.ci95_high - v.mean_difference]],
                      fmt=MARKER[name], color=COLOR[name], ms=9, capsize=4, capthick=1.2, lw=1.8)
    ax_b.axvline(0, color=GREY, ls="--", lw=1.2)
    categorical_y(ax_b, [LABEL[n] for n in rows])
    ax_b.set(xlim=(-0.05, 0.72), ylim=(-0.6, 3.6))
    ax_b.set_xlabel("Gain in regret removed\n(top-$B$ over random, $B$ = 256)")
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncols=4)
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
    handles = []
    for ax, (study, title) in zip(axes, [("existing", "Choosing among four models"),
                                         ("newcomer", "Screening a new model")]):
        ax.axhline(0, color="#555555", lw=1.1)
        ax.axhline(100, color="#555555", ls="--", lw=1.1)
        for i, name in enumerate(names):
            part = cases[cases.study.eq(study) & cases.landscape.eq(name)]
            share, se = gain_statistics(part, rng)
            for j, (label, color, marker) in enumerate(styles):
                points, _, _ = ax.errorbar(i + (j - 1) * 0.22, 100 * share[j], yerr=100 * se[j],
                                           fmt=marker, ms=8, color=color, elinewidth=1.9,
                                           capsize=4, capthick=1.6)
                if ax is axes[0] and i == 0:
                    points.set_label(label)
                    handles.append(points)
        ax.set_xticks(range(len(names)), [LABEL[n] for n in names])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_title(title, fontsize=16)
    axes[0].set_ylim(-55, 110)
    axes[0].set_yticks(range(-40, 101, 20))
    axes[0].set_ylabel("Available gain recovered (%)")
    fig.legend(handles=handles, loc="lower center", ncols=3, handlelength=1)
    fig.subplots_adjust(bottom=0.24)
    osty.panel_labels(axes)
    save(fig, "fig3_model_selection")


def probe_policies():
    table = pd.read_csv(DATA / "figA_probe_policies.csv")
    policies = {"top_b": ("Top-$B$", "#1F77B4", "o"), "local_neighborhood": ("Local neighborhood", "#FF7F0E", "s"),
                "ensemble_disagreement": ("Disagreement", "#2CA02C", "^"),
                "diversity_high_ranked": ("Diversity", "#9467BD", "D"), "random": ("Random", GREY, "o")}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), gridspec_kw={"wspace": 0.3})
    for policy, (label, color, marker) in policies.items():
        part = table[table.policy.eq(policy)]
        dashed = policy == "random"
        for ax, column in zip(axes, ("recall", "removal")):
            ax.fill_between(BUDGETS, part[f"{column}_low"], part[f"{column}_high"], color=color, alpha=0.1, lw=0)
            ax.plot(BUDGETS, part[f"{column}_mean"], marker=marker, color=color, ls="--" if dashed else "-",
                    markerfacecolor="white" if dashed else color, markeredgewidth=1 if dashed else 0,
                    lw=2.0, label=label)
    for ax in axes:
        budget_axis(ax)
        ax.set_ylim(FRACTION_LIMITS)
    axes[0].set_ylabel("Certification recall")
    axes[1].set_ylabel("Mean $L_B / G_{\\mathrm{verifier}}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncols=5, columnspacing=1.4)
    fig.subplots_adjust(bottom=0.27)
    osty.panel_labels(axes)
    save(fig, "figA_probe_policies")


def published_methods():
    recall = pd.read_csv(DATA / "figA_published_methods_recall.csv")
    regret = pd.read_csv(DATA / "figA_published_methods_regret.csv")
    methods = {"ranking": "Ranking", "conservative": "Conservative"}
    datasets = ["tf_bind_8", "trpb", "gb1"]
    rows = [(ds, method) for ds in datasets for method in methods]
    splits = regret.groupby(["landscape", "pipeline"]).seed.nunique().loc[rows]
    counts = recall.pivot(index=["landscape", "pipeline"], columns="budget", values="recall")
    counts = counts.loc[rows, [8, 32, 256]].mul(splits, axis=0)
    if not (splits.eq(5).all() and counts[256].eq(5).all() and
            counts.eq(counts.round()).all().all() and (np.diff(counts, axis=1) >= 0).all()):
        raise ValueError("Expected cumulative counts over five splits per model and dataset.")

    fig, ax = plt.subplots(figsize=(9.9, 4.15))
    y = np.array([5.8, 4.8, 3.4, 2.4, 1, 0])
    previous = np.zeros(len(rows))
    for budget, color, label in [(8, BLUE, "By test 8"), (32, PALE_BLUE, "Tests 9–32"),
                                 (256, ORANGE, "Tests 33–256")]:
        current = counts[budget].to_numpy()
        ax.barh(y, current - previous, left=previous, color=color, height=.72, label=label)
        previous = current
    ax.set(yticks=y, yticklabels=list(methods.values()) * len(datasets), xticks=range(6),
           xlim=(0, 5), ylim=(-.66, 6.46), xlabel="Number of splits")
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_locator(NullLocator())
    for ds, pos in zip(datasets, y[::2], strict=True):
        ax.text(-.241, pos - .5, LABEL[ds], transform=ax.get_yaxis_transform(),
                va="center", ha="right", fontsize=14, fontweight="bold")
    ax.legend(loc="lower center", ncols=3, bbox_to_anchor=(.5, 1.012), fontsize=14,
              handlelength=1.55, handletextpad=.52, columnspacing=1.6, borderaxespad=.25)
    save(fig, "figA_published_methods")


def scaling():
    rows = pd.read_csv(DATA / "figA_scaling_rank_measured.csv")
    ranks = rows.pivot(index=["dataset", "selection_size"], columns="model", values="median_R")
    if ranks.shape[1] != 4 or ranks.isna().any().any():
        raise ValueError("Expected a median for each of four models at every pool size.")

    fig, axes = plt.subplots(1, 3, figsize=(11.3, 4.25), sharey=True)
    for ax, ds in zip(axes, ["tf_bind_8", "trpb", "gb1"], strict=True):
        group = ranks.loc[ds]
        low, high = group.min(axis=1), group.max(axis=1)
        x = group.index.to_numpy() / 1000
        ax.set_xscale("log", base=4)
        ax.fill_between(x, low, high, color=PALE_BLUE, lw=0)
        ax.plot(x, high, color=BLUE, marker="o", label="Highest model median")
        ax.plot(x, low, color=BLUE, marker="s", mec=BLUE, mfc="white", mew=1.6, ls="--",
                label="Lowest model median")
        ax.set(ylim=(1.5, 6.5), yticks=range(2, 7), title=LABEL[ds], xlim=(.75, 220))
        ax.yaxis.set_minor_locator(FixedLocator([2.5, 3.5, 4.5, 5.5]))
        ax.set_xticks(x, [f"{n:.0f}" for n in x])
        # The final pool sizes vary by dataset. Subdivide only the shared intervals.
        ax.xaxis.set_minor_locator(FixedLocator([2, 8, 32]))
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("Median witness rank")
    axes[1].set_xlabel("Pool size (thousands of candidates)")
    fig.subplots_adjust(wspace=.11, top=.76, bottom=.21)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=2, fontsize=14)
    save(fig, "figA_scaling_rank")


if __name__ == "__main__":
    for make in (audit, repair, model_selection, probe_policies, published_methods, scaling):
        make()
