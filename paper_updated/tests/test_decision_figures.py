"""Check the figures' decision counts and experimental scores against the saved runs."""
import unittest

import numpy as np
import pandas as pd

from paper_updated.src.decision_figures import DATA, comparison_counts
from paper_updated.src.electrolyte_figures import calibration_budget, first_witness
from paper_updated.src.paper_figures import gain_statistics, selection_cases


class DecisionFigures(unittest.TestCase):
    def test_held_out_comparisons(self):
        counts = comparison_counts()
        self.assertEqual(list(counts.columns), ["Better", "Equal", "Worse"])
        self.assertEqual(counts.loc["TrpB"].tolist(), [6, 2, 7])
        self.assertEqual(counts.loc["GB1"].tolist(), [3, 3, 9])
        self.assertEqual(counts.loc["TF-Bind-8"].tolist(), [5, 2, 8])
        self.assertEqual(counts.loc[["TrpB", "GB1", "TF-Bind-8"]].sum().tolist(), [14, 7, 24])
        self.assertEqual(counts.loc["Network ensemble"].tolist(), [42, 130, 46])
        self.assertEqual(counts.loc["TabICLv2"].tolist(), [195, 191, 52])

    def test_figure_8_uncertainty(self):
        cases = selection_cases(pd.read_csv(DATA / "model_selection.csv", keep_default_na=False))
        dna = cases[cases.landscape.eq("tf_bind_8") & cases.study.eq("existing")]
        self.assertEqual(len(dna), 15)
        share, se = gain_statistics(dna, np.random.default_rng(253))
        np.testing.assert_allclose([share[0], se[0]], [0.1801, 0.6265], atol=0.0001)
        gain = dna.protocol - dna.average
        gap = dna.best - dna.average
        leave_one_out = (gain.sum() - gain) / (gap.sum() - gap)
        np.testing.assert_allclose([gap.mean(), leave_one_out.min(), leave_one_out.max()],
                                   [0.02144, -0.3982, 0.7800], atol=0.0001)

    def test_tabicl_reuses_original_decisions(self):
        index = ["task", "seed"]
        new = pd.read_csv(DATA / "lcbench/tabicl.csv").set_index(index)
        old = pd.read_csv(DATA / "lcbench/splits.csv").set_index(index)
        audits = pd.read_csv(DATA / "lcbench/audits.csv", float_precision="round_trip")
        base = audits.pivot(index=index, columns="model", values="held_out_r2").drop(columns="Ensemble")
        self.assertEqual(len(new), 525)
        self.assertTrue(new.index.is_unique)
        pd.testing.assert_series_equal(new.budget, old.budget)
        pd.testing.assert_series_equal(new.incumbent, old.protocol, check_names=False)
        np.testing.assert_allclose(new.best_individual_r2, base.max(axis=1).reindex(new.index))
        self.assertTrue(new.higher.eq(new.held_out_r2 > new.best_individual_r2).all())
        self.assertAlmostEqual(new.held_out_r2.mean(), 0.780731, places=6)
        self.assertAlmostEqual(new.held_out_r2.min(), 0.008507, places=6)
        self.assertEqual(new.budget.count(), 491)
        delta = new.best - new.incumbent
        self.assertEqual((delta > 0).sum(), 216)
        self.assertEqual(new.loc[new.higher & delta.eq(0), "shared_best"].sum(), 166)
        changed = delta[new.switch.eq(True)]
        self.assertEqual(((changed > 0).sum(), (changed == 0).sum(), (changed < 0).sum()), (69, 69, 15))

    def test_network_switch_gains_by_task(self):
        old = pd.read_csv(DATA / "lcbench/splits.csv").dropna(subset=["budget"])
        new = pd.read_csv(DATA / "lcbench/tabicl.csv").dropna(subset=["budget"])
        for frame, gain, expected in [
            (old, old.ensemble - old.protocol, [-0.025, -0.134]),
            (new, new.best - new.incumbent, [0.100, 0.363]),
        ]:
            self.assertEqual(frame.task.nunique(), 35)
            screened = gain.where(frame.switch.eq(True), 0.0)
            means = [x.groupby(frame.task).mean().mean() for x in (screened, gain)]
            np.testing.assert_allclose(means, expected, rtol=0, atol=0.0005)

    def test_electrolyte_shortlists(self):
        data = pd.read_csv(DATA / "summary.csv")
        self.assertEqual(calibration_budget(data), 3)
        for name, scores, hit in [
            ("smited", [5.91, 3.04, 5.62], None),
            ("perform", [1.93, 5.91, 5.62], 1),
        ]:
            order = data.sort_values(f"{name}_mean_ms_cm", ascending=False)
            values = order.measured_ms_cm.to_numpy()
            np.testing.assert_allclose(values[:3], scores)
            self.assertEqual(first_witness(values), hit)


if __name__ == "__main__":
    unittest.main()
