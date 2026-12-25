"""Checks for the configuration benchmark."""
from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from paper_updated.src.lcbench.ordering import first_improvement, shared_best
from paper_updated.src.lcbench.data import OUTPUT
from paper_updated.src.lcbench.fit import partition
from paper_updated.src.lcbench.score import calibrate
from paper_updated.src.lcbench.report import predictor_tables, task_interval
from paper_updated.src.lcbench.records import successive_ranks


class ConfigurationTests(unittest.TestCase):
    def test_fixed_nomination_random_baseline(self):
        scores = np.array([5., 5., 3., 7., 8.])
        for b in range(1, len(scores) + 1):
            rank, chance = first_improvement(scores, 0.05, budget=b)
            self.assertEqual(rank, 4)
            hits = [any(x > scores[0] for x in rest) for rest in combinations(scores[1:], b - 1)]
            self.assertAlmostEqual(chance, np.mean(hits))
        rank, chance = first_improvement(-np.arange(16), 0.05)
        self.assertTrue(np.isnan(rank))
        self.assertEqual(chance, 0)

    def test_shared_best_requires_same_id_across_all_winners(self):
        scores = np.array([3, 8, 8, 1])
        first, second, third = np.array([[0, 1], [1, 2], [0, 2]])
        self.assertTrue(shared_best(scores, [first, second]))
        self.assertFalse(shared_best(scores, [first, second, third]))

    def test_second_improvement_uses_the_first_witness_as_reference(self):
        # The fourth value beats the nomination and the fifth ties the first witness.
        x = np.array([4., 4., 7., 5., 7., 8.])
        self.assertEqual(successive_ranks(x), (3, 6))
        self.assertEqual(successive_ranks(x[:-1]), (3, None))
        self.assertEqual(successive_ranks(x[:2]), (None, None))
        self.assertEqual(successive_ranks(np.arange(3)), (2, 3))

    def test_published_predictor_comparison(self):
        splits, audits, new = [pd.read_csv(OUTPUT / name, float_precision="round_trip")
                               for name in ("splits.csv", "audits.csv", "tabicl.csv")]
        r2, outcomes, decisions = predictor_tables(splits, audits, new.iloc[::-1])
        self.assertEqual(r2.shape, (525, 6))
        self.assertEqual(outcomes.loc["TabICLv2"].tolist(), [438, 195, 191, 52])
        self.assertEqual(outcomes.loc["Ensemble"].tolist(), [218, 42, 130, 46])
        self.assertEqual(decisions["TabICLv2"].round(3).tolist(), [216, 153, 69, 69, 15, .100, .363])
        self.assertEqual(decisions["Ensemble"].round(3).tolist(), [97, 27, 6, 16, 5, -.025, -.134])
        with self.assertRaisesRegex(ValueError, "different splits"):
            predictor_tables(splits, audits, new.iloc[1:])
        with self.assertRaisesRegex(ValueError, "shortlist length"):
            predictor_tables(splits, audits, new.assign(budget=new.budget + 1))

    def test_partitions(self):
        groups = partition(168868, 20270813, 2000)
        self.assertEqual([len(g) for g in groups], [512, 256, 616, 616])
        np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(2000))

    def test_expansion_then_abstention(self):
        order = np.tile(np.arange(10), (5,1))
        y = np.array([3, 2, 1, 0, 4, 4, 4, 4, 5, 5])
        batch, _, b, width = calibrate(y, order)
        self.assertEqual((len(batch), b, width), (8, 5, 8))
        batch, _, b, width = calibrate(-np.arange(10), order)
        self.assertEqual((len(batch), b, width), (10, None, 10))

    def test_ensemble_cannot_affect_model_selection(self):
        orders = np.tile(np.arange(12), (5, 1))
        orders[-1] = orders[-1, ::-1]
        batch, _, budget, width = calibrate(np.arange(12), orders)
        np.testing.assert_array_equal(batch, [0, 1, 2, 3])
        self.assertEqual((budget, width), (2, 4))
    def test_task_weighting(self):
        intervals = task_interval(pd.Series([1., 1., 1.]))
        np.testing.assert_allclose(intervals, [1., 1., 1.])

    def test_calibration_eligibility(self):
        s = pd.read_csv(OUTPUT / "splits.csv")
        self.assertEqual(len(s), 525)
        self.assertEqual(s.task.nunique(), 35)
        self.assertTrue((s.groupby("task").seed.nunique() == 15).all())
        self.assertTrue((s.budget.isna() == ~s.decision).all())
        self.assertEqual(s.decision.sum(), 491)
        self.assertEqual(s.batch_size.sum(), 27895)
        self.assertEqual(s.loc[~s.decision, "batch_size"].sum(), 20944)
        self.assertEqual((s.width == 4).sum(), 474)


if __name__ == "__main__":
    unittest.main()
