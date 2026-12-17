"""Small manufactured panels with known values. No GPU or model download."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from report import cross, report


def panel(name, states, dbs, groups=None, seeds=(17,)):
    records = []
    for state, successes in states.items():
        for seed in ([0] if state == "G0" else seeds):
            counts = successes[seed] if isinstance(successes, dict) else successes
            for i, (db, success) in enumerate(zip(dbs, counts)):
                records.append([name, state, seed, "score", str(i), db, success, 10, 0, 0])
    if groups is not None:
        for i, (db, success) in enumerate(zip(dbs, groups)):
            records.append([name, "G0", 0, "group", str(i), db, success, 10, 0, 0])
    return pd.DataFrame(records, columns="model state seed stream qid db_id successes draws invalid_gold both_empty".split())


class ReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.df = panel("base", {
            "G0": [2, 3, 6, 7, 1, 1], "A0": [3, 5, 8, 9, 2, 2],
            "GE": [3, 4, 7, 8, 2, 2], "AE": [3, 5, 8, 9, 2, 2],
            "GH": [3, 4, 7, 8, 2, 2], "AH": [5, 7, 10, 10, 4, 5],
        }, ["A", "A", "A", "B", "B", "B"], [0, 2, 4, 6, 8, 10])

    def write(self, df, name="experiment"):
        folder = self.root / name
        folder.mkdir(exist_ok=True)
        df.to_csv(folder / "evaluation.csv", index=False)
        return folder

    def test_directions_bins_and_paired_intervals(self):
        folder = self.write(self.df)
        report(folder, 200)
        metrics = pd.read_csv(folder / "metrics.csv").set_index(["seed", "metric"])
        # Scores vary across DBs but the E gain change is constant within every pair.
        for key in ("estimate", "ci95_lo", "ci95_hi", "equal_db"):
            self.assertAlmostEqual(metrics.loc[("mean", "delta_D_E"), key], -10)
            self.assertAlmostEqual(metrics.loc[("mean", "delta_M_H_minus_E"), key], 0)
        self.assertAlmostEqual(metrics.loc[("mean", "delta_D_H_minus_E"), "estimate"], 20)
        by_bin = pd.read_csv(folder / "by_difficulty.csv")
        base = by_bin.loc[(by_bin.seed == "mean") & (by_bin.metric == "M_0")].set_index("bin")
        self.assertEqual(base.loc["[.2,.4)", "questions"], 1)
        self.assertEqual(base.loc["[.8,1]", "questions"], 2)
        self.assertAlmostEqual(base.loc["[0,.2)", "estimate"], 20)
        self.assertAlmostEqual(base.loc["middle", "estimate"], (30+60+70)/3)
        direction = pd.read_csv(folder / "direction.csv")
        self.assertTrue(np.allclose(direction[["low", "middle", "high"]], 10))

    def test_shared_baseline_and_seed_spread(self):
        df = panel("base", {"G0": [0, 0, 10],
                   "A0": {17: [1, 1, 10], 29: [4, 4, 10]}}, ["X", "X", "Y"], seeds=(17, 29))
        folder = self.write(df)
        report(folder, 200)
        metrics = pd.read_csv(folder / "metrics.csv")
        self.assertEqual(set(metrics.loc[metrics.metric == "M_0", "seed"]), {"0", "mean"})
        gap = metrics[(metrics.seed == "mean") & (metrics.metric == "D_0")].iloc[0]
        self.assertAlmostEqual(gap.estimate, 50/3)
        self.assertAlmostEqual(gap.seed_range, 20)
        self.assertAlmostEqual(gap.equal_db, 12.5)
        details = pd.read_csv(folder / "by_database.csv")
        data = details[(details.seed == "mean") & (details.metric == "D_0")].set_index("db_id")
        self.assertAlmostEqual(data.loc["X", "db_only"], 25)
        self.assertAlmostEqual(data.loc["X", "omit_db"], 0)

    def test_reference_failure_excluded_globally_and_empty_bin_is_missing(self):
        self.df.loc[0, "invalid_gold"] = 1
        folder = self.write(self.df)
        report(folder, 20)
        self.assertTrue((pd.read_csv(folder / "metrics.csv").questions == 5).all())
        groups = pd.read_csv(folder / "by_difficulty.csv")
        low = groups[groups.bin == "[0,.2)"]
        self.assertTrue(len(low) > 0 and low.estimate.isna().all())
        self.assertTrue(groups[groups.bin == "middle_minus_low"].estimate.isna().all())

    def test_cross_uses_whole_system_choice_and_paired_replicates(self):
        dbs = ["X", "Y"]
        before = self.write(panel("a", {"G0": [0, 1], "A0": [10, 0]}, dbs), "a")
        after = self.write(panel("b", {"G0": [0, 10], "A0": [8, 8]}, dbs), "b")
        cross([before, after], self.root, 200)
        metrics = pd.read_csv(self.root / "cross_generation.csv")
        x = metrics[(metrics.seed == "mean") & (metrics.metric == "retrain_extra")].iloc[0]
        # max(50,50) on both databases. On a one-DB draw the better system scores 100.
        self.assertAlmostEqual(x.estimate, 30)
        self.assertAlmostEqual(x.ci95_lo, -20)
        self.assertAlmostEqual(x.ci95_hi, 30)

    def test_malformed_pairings_raise(self):
        for frame in [self.df.iloc[1:], self.df[self.df.stream == "score"],
                      self.df[self.df.state != "AE"], pd.concat([self.df, self.df.iloc[:1]])]:
            with self.assertRaises(ValueError):
                report(self.write(frame), 10)
        altered = self.df.copy()
        altered.loc[0, "draws"] = 9
        with self.assertRaisesRegex(ValueError, "draw counts"):
            report(self.write(altered), 10)
        wrong = self.df.assign(model="other", db_id="wrong_db")
        with self.assertRaisesRegex(ValueError, "differ"):
            cross([self.write(self.df), self.write(wrong, "wrong")], self.root, 10)


if __name__ == "__main__":
    unittest.main()
