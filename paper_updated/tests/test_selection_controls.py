"""Check the retrospective comparisons using their saved split-level outcomes."""
import unittest

import numpy as np
import pandas as pd

from paper_updated.src.selection_controls import CONTROLS, OUT, selected_outcome


class SelectionControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = pd.read_csv(CONTROLS)

    def test_original_protocol(self):
        saved = pd.read_csv(OUT).query("newcomer.isna() and chosen")
        keys = ["landscape", "seed"]
        expected = saved.groupby(keys)[["batch_size", "budget", "deployed_best"]].mean()
        actual = self.results.set_index(keys).sort_index()
        self.assertEqual(len(actual), 45)
        pd.testing.assert_index_equal(actual.index, expected.index)
        np.testing.assert_allclose(actual[["batch_size", "budget", "protocol"]], expected)

    def test_shared_first_place(self):
        values = {"a": np.array([1, 2]), "b": np.array([3, 8]), "c": np.array([20, 30])}
        self.assertEqual(selected_outcome({"a": 1, "b": 1, "c": 0}, values, 2), 5)

    def test_ensemble_and_screen(self):
        g = self.results
        self.assertTrue((g.ensemble_held_out_r2 > g.best_single_held_out_r2).all())
        np.testing.assert_allclose(g.screen, np.where(g.switch, g.ensemble, g.protocol))
        improved = g.ensemble > g.protocol
        self.assertEqual((improved.sum(), (g.ensemble == g.protocol).sum()), (14, 7))
        self.assertEqual((g.switch.sum(), (g.switch & improved).sum()), (7, 5))


if __name__ == "__main__":
    unittest.main()
