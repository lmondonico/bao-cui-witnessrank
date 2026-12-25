"""Check the retrospective comparisons using their saved split-level outcomes."""
from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from paper_updated.src.selection_controls import CONTROLS, OUT, matched_outcomes, selected_outcome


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
        for row in self.results.itertuples():
            self.assertEqual(row.protocol, getattr(row, f"fixed_{row.budget}"))

    def test_equal_cost(self):
        for _, group in self.results.groupby("landscape"):
            n = len(group)
            total = group.budget.sum()
            low, extra = divmod(total, n)
            values = group[[f"fixed_{low}", f"fixed_{low+1}"]].to_numpy()
            allocations = []
            for indices in combinations(range(n), extra):
                fourth = np.zeros(n, dtype=int)
                fourth[list(indices)] = 1
                self.assertEqual(low * n + fourth.sum(), total)
                allocations.append(values[np.arange(n), fourth])
            np.testing.assert_allclose(np.mean(allocations, axis=0), group.even)
            reassigned = group[[f"fixed_{b}" for b in group.budget]].mean(axis=1)
            np.testing.assert_allclose(reassigned, group.shuffled)

    def test_fixed_integer_budget(self):
        rows = pd.DataFrame({"budget": [3, 3], "fixed_3": [0.4, 0.8]})
        got = matched_outcomes(rows)
        np.testing.assert_allclose(got.even, rows.fixed_3)
        np.testing.assert_allclose(got.shuffled, rows.fixed_3)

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
