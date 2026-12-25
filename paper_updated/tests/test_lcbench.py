"""Checks for the configuration benchmark and the fixed-budget comparator."""
from itertools import combinations
import unittest

import numpy as np
import pandas as pd

from notes.exploratory.ordering import first_improvement, shared_best
from paper_updated.src.lcbench.data import OUTPUT
from paper_updated.src.lcbench.fit import partition
from paper_updated.src.lcbench.score import calibrate, budget_curve, accuracy_rule
from paper_updated.src.lcbench.report import analyze, task_interval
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

    def test_both_shortlists_use_the_assigned_length(self):
        comparison = np.array([[4, 0], [3, 5]])
        evaluation = np.array([[2, 10], [1, 8]])
        rows = budget_curve(comparison, evaluation, 2)
        self.assertEqual([r["outcome"] for r in rows], [2, 8])

    def test_ensemble_cannot_affect_model_selection(self):
        orders = np.tile(np.arange(12), (5, 1))
        orders[-1] = orders[-1, ::-1]
        batch, _, budget, width = calibrate(np.arange(12), orders)
        np.testing.assert_array_equal(batch, [0, 1, 2, 3])
        self.assertEqual((budget, width), (2, 4))
        labels = np.array([2., 5.])
        p = np.column_stack([labels+1, labels+2, labels-2, labels+3, labels])
        value = accuracy_rule(labels, p, np.arange(2), np.arange(4))
        self.assertEqual(value, 0)

    def test_task_weighting(self):
        intervals = task_interval(pd.Series([1., 1., 1.]))
        np.testing.assert_allclose(intervals, [1., 1., 1.])

    def test_all_costs_and_matched_outcomes(self):
        s = pd.read_csv(OUTPUT / "splits.csv")
        self.assertEqual(len(s), 525)
        self.assertEqual(s.task.nunique(), 35)
        self.assertTrue((s.groupby("task").seed.nunique() == 15).all())
        self.assertTrue((s.budget.isna() == ~s.decision).all())
        curves = pd.read_csv(OUTPUT / "curves.csv")
        tasks = analyze(s)
        for name, g in s[s.decision].groupby("task"):
            scores = curves[curves.task==name].pivot(index="seed", columns="b", values="outcome")
            n = len(g)
            low, extra = divmod(int(g.budget.sum()), n)
            u = scores.loc[g.seed,low].to_numpy()
            v = scores.loc[g.seed,low+1].to_numpy() if extra else u
            masks = list(combinations(range(n), extra))
            totals = np.full(len(masks), u.sum())
            if extra:
                totals += (v-u)[np.array(masks)].sum(axis=1)
            self.assertAlmostEqual(totals.mean()/n, tasks.at[name, "even"])
            np.testing.assert_allclose(g.even, u + (v-u)*extra/n)
            self.assertEqual(tasks.at[name, "tests"], n*low + extra)
            self.assertEqual(tasks.at[name, "calibration_count"], s[s.task == name].batch_size.sum())
            for row in g.itertuples():
                self.assertAlmostEqual(row.protocol, scores.loc[row.seed, int(row.budget)])
                self.assertAlmostEqual(row.shuffled, scores.loc[row.seed,g.budget.astype(int)].mean())
                self.assertAlmostEqual(row.screen, row.ensemble if row.switch else row.protocol)


if __name__ == "__main__":
    unittest.main()
