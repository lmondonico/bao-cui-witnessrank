"""Check the printed tick scales and legend keys without writing figure files."""
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from paper_updated.src import decision_figures, electrolyte_figures, origin_style, paper_figures


class FigureStyle(unittest.TestCase):
    def render(self, draw):
        with patch.object(origin_style, "save") as save:
            draw()
        fig = save.call_args.args[0]
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        return fig

    def test_mirrored_ticks(self):
        for ax in self.render(paper_figures.probe_policies).axes:
            np.testing.assert_array_equal(ax.get_xticks(minor=True), [12, 24, 48, 96, 192])
            # AutoMinorLocator also returns positions beyond the visible limits.
            lo, hi = ax.get_ylim()
            visible = [y for y in ax.get_yticks(minor=True) if lo <= y <= hi]
            np.testing.assert_allclose(visible, [.1, .3, .5, .7, .9])
            for axis in (ax.xaxis, ax.yaxis):
                for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                    self.assertTrue(tick.tick1line.get_visible() and tick.tick2line.get_visible())
                    self.assertEqual(tick.get_tickdir(), "in")

    def test_discrete_scales(self):
        counts = self.render(paper_figures.published_methods).axes[0]
        self.assertEqual(len(counts.get_xticks(minor=True)), 0)
        self.assertEqual(len(counts.get_yticks(minor=True)), 0)
        for ax in self.render(decision_figures.replacements).axes:
            self.assertEqual(len(ax.get_yticks(minor=True)), 0)
        for ax in self.render(paper_figures.scaling).axes:
            self.assertTrue(max(ax.get_xticks(minor=True)) < max(ax.get_xticks()))
            np.testing.assert_array_equal(ax.get_yticks(minor=True), [2.5, 3.5, 4.5, 5.5])

    def test_marker_edges_in_plots_and_legends(self):
        for draw in (paper_figures.audit, paper_figures.probe_policies, paper_figures.repair,
                     paper_figures.model_selection, paper_figures.scaling, electrolyte_figures.parity):
            with self.subTest(figure=draw.__name__):
                fig = self.render(draw)
                lines = [line for ax in fig.axes for line in ax.lines]
                lines.extend(line for legend in fig.legends for line in legend.get_lines())
                markers = [line for line in lines if line.get_marker() in ("o", "s", "^", "D")]
                self.assertTrue(markers)
                for line in markers:
                    if line.get_markerfacecolor() == "white":
                        self.assertEqual(line.get_markeredgecolor(), line.get_color())
                        self.assertGreater(line.get_markeredgewidth(), 0)
                    else:
                        self.assertEqual(line.get_markeredgewidth(), 0)

    def test_electrolyte_legend_matches_compared_models(self):
        for draw in (electrolyte_figures.electrolytes, electrolyte_figures.published):
            fig = self.render(draw)
            samples = fig.legends[0].findobj(Rectangle)
            for ax, sample in zip(fig.axes[-2:], samples[:2], strict=True):
                self.assertEqual(sample.get_facecolor(), ax.containers[0][0].get_facecolor())
                self.assertEqual(len(ax.get_xticks(minor=True)), 0)
