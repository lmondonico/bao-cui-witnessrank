"""Check the figures' decision counts and experimental scores against the saved runs."""
import unittest

import numpy as np
import pandas as pd

from paper_updated.src.decision_figures import DATA, comparison_counts
from paper_updated.src.electrolyte_figures import calibration_budget, first_witness


class DecisionFigures(unittest.TestCase):
    def test_held_out_comparisons(self):
        counts = comparison_counts()
        self.assertEqual(list(counts.columns), ["Better", "Equal", "Worse"])
        self.assertEqual(counts.loc["TrpB"].tolist(), [6, 2, 7])
        self.assertEqual(counts.loc["GB1"].tolist(), [3, 3, 9])
        self.assertEqual(counts.loc["TF-Bind-8"].tolist(), [5, 2, 8])
        self.assertEqual(counts.drop(index="Neural networks").sum().tolist(), [14, 7, 24])
        self.assertEqual(counts.loc["Neural networks"].tolist(), [42, 130, 46])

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
