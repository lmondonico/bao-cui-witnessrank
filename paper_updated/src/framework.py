"""Figure 1. One illustrative pool for search, model selection and witness rank."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from paper_updated.src import origin_style as osty


FIG = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE, BLACK = "#225B98", "#B14B0C", "#212121"


def gap(ax, x, low, high):
    ax.annotate("", xy=(x, high), xytext=(x, low),
                arrowprops=dict(arrowstyle="<->", color=BLACK, lw=1.5, shrinkA=0, shrinkB=0))


def framework():
    # Scores are illustrative. Both search procedures refer to these same seven candidates.
    x = np.arange(1, 8)
    score = np.array([.15, .50, .20, .72, .42, .95, .25])
    proxy = np.array([.85, .98, .38, .63, .30, .12, .06])
    tested = np.array([2, 3, 4])
    found = tested[score[tested].argmax()]
    optimum = score.argmax()
    order = np.argsort(-proxy)
    nomination = order[0]
    delta, budget = .10, 3
    ranked = score[order]
    threshold = ranked[0] + delta
    first = np.flatnonzero(ranked > threshold)[0]

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    fig.subplots_adjust(left=.075, right=.985, bottom=.32, top=.85, wspace=.13)
    titles = [r"Search error $G_{\rm hard}$", r"Selection regret $G_{\rm verifier}$", "Witness rank"]
    for ax, title in zip((a, b, c), titles, strict=True):
        ax.set_title(title, pad=10, fontsize=16)
        ax.set(xlim=(.5, 7.5), ylim=(0, 1.16), xticks=x, yticks=[0, .5, 1])
        ax.xaxis.set_minor_locator(NullLocator())
    a.set_ylabel("Score")
    for ax in (a, b):
        ax.plot(x, score, "-o", color=BLACK, lw=2, ms=5)
        ax.plot(x[optimum], score[optimum], "^", color=BLACK, ms=10)
        ax.text(x[optimum], 1.035, r"$x_{\rm true}$", ha="center", fontsize=14)
        ax.set_xlabel("Candidate")
    a.axvspan(2.5, 5.5, color="#E7EFF7", lw=0, zorder=0)
    a.plot(x[found], score[found], "s", color=BLUE, ms=9)
    a.text(3.85, .82, r"$x_{A,f}$", color=BLUE, ha="right")
    a.hlines([score[found], score[optimum]], [4, 5], [5, 6], ls=":", color=BLACK, lw=1.5)
    gap(a, 5, score[found], score[optimum])

    b.plot(x, proxy, "--", color=BLUE, lw=2)
    b.plot(x[nomination], ranked[0], "s", color=BLUE, ms=9)
    b.text(2, .27, r"$x_{\rm sel}$", color=BLUE, ha="center")
    b.hlines([ranked[0], score[optimum]], [2, 3.25], [3.25, 6], ls=":", color=BLACK, lw=1.5)
    gap(b, 3.25, ranked[0], score[optimum])

    c.axvspan(.5, budget + .5, color="#E7EFF7", lw=0)
    c.vlines(x, 0, ranked, color="#595959", lw=1.8)
    c.plot(x, ranked, "o", color=BLACK, ms=6)
    c.plot(1, ranked[0], "s", color=BLUE, ms=9)
    c.plot(first + 1, ranked[first], "D", color=ORANGE, ms=9)
    c.plot(ranked.argmax() + 1, ranked.max(), "^", color=BLACK, ms=10)
    c.text(ranked.argmax() + 1, 1.035, r"$x_{\rm true}$", ha="center")
    c.axhline(threshold, color=ORANGE, ls="--", lw=2)
    c.text(first + 1, ranked[first] + .12, rf"$R_\Delta={first+1}$", ha="center", color=ORANGE)
    c.set_xlabel("Predicted rank $r$")
    handles = [Line2D([], [], color=BLACK, marker="o", label="Measured score"),
               Line2D([], [], color=BLUE, ls="--", label="Predicted score"),
               Line2D([], [], color=ORANGE, ls="--", label="Improvement threshold")]
    fig.legend(handles=handles, loc="lower center", ncols=3, fontsize=14)
    osty.panel_labels([a, b, c])
    osty.save(fig, FIG / "fig1_framework", None, formats=("pdf", "png"))


if __name__ == "__main__":
    framework()
