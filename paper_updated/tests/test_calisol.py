"""Regression checks on the frozen electrolyte inputs and the two score scales."""
import unittest

import pandas as pd
from sklearn.metrics import r2_score

from paper_updated.src.calisol import CALISOL, DATA, FOLDS, INPUTS, PREDICTIONS, load_benchmark, split


class ElectrolyteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load_benchmark()

    def test_shared_test_and_disjoint_validation(self):
        checked = set()
        test_ids = self.frame.index[self.frame.validation_fold == 0]
        for fold in FOLDS:
            train, val, test = split(self.frame, fold)
            self.assertSetEqual(set(test_ids), set(test.index))
            self.assertFalse(checked.intersection(val.index))
            self.assertFalse(set(train.index).intersection(val.index.union(test.index)))
            checked.update(val.index)
        self.assertSetEqual(checked, set(self.frame.index).difference(test_ids))

    def test_corrupt_split_rejected(self):
        frame = self.frame.copy()
        frame.loc[frame.validation_fold == 0, "order_1"] = 0
        with self.assertRaises(AssertionError):
            split(frame, 1)

    def test_feature_whitelist(self):
        self.assertSetEqual(set(INPUTS), {"Temperature", "Source_ratio_type", "Source_concentration_unit",
                                          "Solvent_1", "Solvent_2", "Solvent_3", "Solvent_4", "Salt_1"})

    def test_original_panel_and_perform_score(self):
        _, _, test = split(self.frame, 1)
        benchmark = pd.read_csv(CALISOL / "test_predictions.csv")
        lab = pd.read_csv(DATA / "predictions.csv")
        models = {"attentivefp", "fgcn", "geomix", "molformer", "molsets", "perform", "smited", "xgboost"}
        self.assertSetEqual(set(benchmark.model), models)
        self.assertSetEqual(set(lab.model), models)
        self.assertEqual(len(benchmark), 8 * 1028)
        self.assertEqual(len(lab), 8 * 5 * 9)

        rows = benchmark[benchmark.model == "perform"].set_index("row_id").loc[test.index]
        self.assertAlmostEqual(r2_score(test.Target, rows[PREDICTIONS].mean(axis=1)), 0.986013, places=6)
        means = lab[lab.model == "perform"].groupby("formulation").predicted_ms_cm.mean()
        self.assertEqual(means.idxmax(), "1,2-DMB")


if __name__ == "__main__":
    unittest.main()
