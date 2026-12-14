"""Verify the shipped results using only the standard library."""

import csv
import statistics
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from summarize import group


def read_table(name):
    with (ROOT / "results" / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


class PairedTrials(unittest.TestCase):
    def test_reference_metrics(self):
        methods = group(read_table("trials.csv"))
        totals = {"feedback": 10, "no_recheck": 6, "matched": 10, "fixed": 0, "long": 1}
        self.assertEqual(len(methods), len(totals))
        for method, expected in totals.items():
            rows = methods["both", method]
            self.assertEqual(sorted(rows), list(range(506100, 506110)))
            self.assertEqual(sum(row["success"] == "True" for row in rows.values()), expected)
        for method, share in (("feedback", 0.83462), ("matched", 0.14642)):
            rows = methods["both", method].values()
            self.assertAlmostEqual(statistics.mean(float(r["receiver_share"]) for r in rows), share)
            self.assertAlmostEqual(statistics.mean(float(r["wait_s"]) for r in rows), 2.73)

    def test_paired_comparison_rejects_duplicate_or_changed_scenes(self):
        rows = read_table("trials.csv")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            group(rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "Different scene"):
            group([dict(rows[0], force="0.0"), *rows[1:]])
        with self.assertRaisesRegex(ValueError, "Different seed"):
            group(rows[1:])

    def test_examples_are_separate_from_the_ten_orders(self):
        cases = group(read_table("cases.csv"))
        success = cases["late", "feedback"][506100]
        self.assertEqual(success["pull_back"], "True")
        self.assertEqual(success["success"], "True")
        for key in [("late", "single_check"), ("spill", "feedback")]:
            case = cases[key][506100]
            self.assertEqual(case["success"], "False")
            self.assertAlmostEqual(float(case["grams"]), 90, delta=0.1)
        self.assertEqual(cases["jam", "feedback"][506109]["wait_s"], "")
        self.assertEqual(cases["jam", "matched"][506109]["wait_s"], "2.73")


if __name__ == "__main__":
    unittest.main()
