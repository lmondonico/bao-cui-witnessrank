"""Laboratory rankings and parity plots for the electrolyte study."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

from paper_updated.src import origin_style as osty

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
MODELS = {"attentivefp": ("AttentiveFP", "#7030A0"), "smited": ("SMI-TED-IC", "#C55A11"),
          "molsets": ("MolSets", "#BF8F00"), "molformer": ("MM-MoLFormer", "#C00000"),
          "geomix": ("GeoMix", "#2F5597"), "fgcn": ("F-GCN", "#00808C"),
          "xgboost": ("XGBoost", "#843C0C"), "perform": ("PerForm", "#548235")}
INCUMBENT, NEWCOMER = "smited", "perform"
TOP = 8
OTHER, SHORTLIST = "#D9D9D9", "#E1EAF4"
SHORT = {"PC:DEC 1:1": "1:1", "PC:DEC 3:1": "3:1", "PC:DEC 1:3": "1:3", "2-MeTHF": "2-Me\nTHF",
         "1,2-DMB": "1,2-\nDMB", "DEGDEE": "DEG\nDEE"}
PUBLISHED = ("geomix", "smited")


def parity():
    metrics = json.loads((DATA / "metrics.json").read_text())
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.6), sharex=True, sharey=True)
    lo, hi = -5.4, 2.0
    for ax, (key, (label, color)) in zip(axes.flat, MODELS.items()):
        pred = pd.read_csv(DATA / f"calisol_test_{key}.csv")
        y, p = pred.measured_log10_ic_ms_cm, pred.predicted_log10_ic_ms_cm
        ax.plot([lo, hi], [lo, hi], ls="--", color="0.4", lw=1.2, zorder=0)
        ax.plot(y, p, ls="none", marker="o", ms=2.5, color=color, alpha=0.5, markeredgewidth=0)
        r2 = metrics[key]["r2_fold_mean_prediction"]
        ax.text(0.05, 0.95, f"{label}\n$R^2$ = {r2:.3f}", transform=ax.transAxes, va="top", color=color)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal")
        ax.set_xticks([-4, -2, 0])
        ax.set_yticks([-4, -2, 0])
    for ax in axes[1]:
        ax.set_xlabel("Measured log$_{10}$ σ")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted log$_{10}$ σ")
    fig.subplots_adjust(wspace=0.08, hspace=0.12)
    osty.save(fig, FIG / "figs_calisol_parity", None, formats=("pdf", "png"))


def first_witness(measured):
    better = np.flatnonzero(measured > measured[0])
    return int(better[0]) if len(better) else None


def calibration_budget(table):
    ranks = []
    for key in MODELS:
        if key != NEWCOMER:
            order = table.sort_values(f"{key}_mean_ms_cm", ascending=False)
            witness = first_witness(order.measured_ms_cm.to_numpy())
            if witness is not None:
                ranks.append(witness + 1)
    if not ranks:
        raise ValueError("No finite witness ranks. Enlarge the calibration batch.")
    return int(np.ceil(np.mean(ranks)))


def ranking(ax, names, measured, color, budget):
    pick = measured[0]
    witness = first_witness(measured)
    shade = [OTHER] * len(measured)
    shade[0] = color
    if witness is not None:
        shade[witness] = "black"
    ax.axvspan(-0.6, budget - 0.5, color=SHORTLIST, lw=0, zorder=0)
    ax.bar(range(len(measured)), measured, 0.5, color=shade, edgecolor="black", lw=1.0)
    ax.axhline(pick, color=color, ls="--", lw=1.4, zorder=0.5)
    if witness is None:
        ax.text(-0.3, pick + 0.05 * TOP, r"$R = \infty$ (best first)", va="bottom", fontsize=13)
    else:
        ax.text(witness, measured[witness] + 0.04 * TOP, f"$R$ = {witness + 1}", ha="center", va="bottom",
                fontweight="bold", fontsize=13)
    ax.set_xticks(range(len(names)), [SHORT.get(n, n) for n in names], fontsize=12)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(ylim=(0, TOP), xlim=(-0.6, len(names) - 0.4))
    ax.set_yticks(range(0, TOP + 1, 2))


def legend(fig, budget, pair):
    # The first bar matches its panel title. Show the two models being compared.
    first = tuple(Patch(fc=MODELS[key][1]) for key in pair)
    handles = [first, Patch(fc="black"), Patch(fc=OTHER), Patch(fc=SHORTLIST, ec="none")]
    labels = ["First choice (model color)", "First witness", "Other formulations", f"Shortlist ($B$ = {budget})"]
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
               loc="lower center", bbox_to_anchor=(0.53, 0), ncols=len(handles),
               columnspacing=1.4, fontsize=13, handlelength=1.55)


def electrolytes():
    table = pd.read_csv(DATA / "summary.csv")
    budget = calibration_budget(table)
    fig, axes = plt.subplots(4, 2, figsize=(12.0, 11.0), gridspec_kw={"hspace": 0.62, "wspace": 0.06})
    roles = {INCUMBENT: " (incumbent)", NEWCOMER: " (new model)"}
    panels = [key for key in MODELS if key not in roles] + [INCUMBENT, NEWCOMER]
    for i, (ax, key) in enumerate(zip(axes.flat, panels)):
        label, color = MODELS[key]
        order = table.sort_values(f"{key}_mean_ms_cm", ascending=False)
        ranking(ax, order.formulation.tolist(), order.measured_ms_cm.to_numpy(), color, budget)
        ax.set_title(label + roles.get(key, ""), color=color, fontweight="bold", fontsize=14)
        if i % 2:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("σ (mS cm$^{-1}$)")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.1, top=0.96)
    legend(fig, budget, (INCUMBENT, NEWCOMER))
    osty.save(fig, FIG / "fig4_electrolytes", None, formats=("pdf", "png"))


def published():
    table = pd.read_csv(DATA / "published_weights.csv")
    budget = calibration_budget(pd.read_csv(DATA / "summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.9), gridspec_kw={"wspace": 0.08})
    for i, (ax, key) in enumerate(zip(axes, PUBLISHED, strict=True)):
        label, color = MODELS[key]
        order = table.sort_values(key, ascending=False)
        ranking(ax, order.solvent.tolist(), order.measured.to_numpy(), color, budget)
        ax.set_title(label, color=color, fontweight="bold", fontsize=14)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("σ (mS cm$^{-1}$)")
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.3, top=0.9)
    legend(fig, budget, PUBLISHED)
    osty.save(fig, FIG / "figs_published_weights", None, formats=("pdf", "png"))


if __name__ == "__main__":
    parity()
    electrolytes()
    published()
