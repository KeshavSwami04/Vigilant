import sys
import unittest
from pathlib import Path

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))

import test_ensemble  # noqa: F401 (ensures river stub if river is not installed)
from models.ensemble import LABELS  # noqa: E402
from models.metrics import MetricsTracker  # noqa: E402


def _all_zero():
    return {l: 0 for l in LABELS}


def _all_one():
    return {l: 1 for l in LABELS}


class TestRollingMetrics(unittest.TestCase):
    def test_invalid_window_size_raises(self):
        with self.assertRaises(ValueError):
            MetricsTracker(window_size=0)

    def test_zero_denominator_safety(self):
        tracker = MetricsTracker(window_size=10)
        self.assertEqual(tracker.accuracy(), 0.0)
        self.assertEqual(tracker.rolling_accuracy(), 0.0)
        self.assertEqual(tracker.macro_f1(), 0.0)
        self.assertEqual(tracker.rolling_macro_f1(), 0.0)

        # All true-negatives: TP=0, FP=0, FN=0 -> F1 must safely be 0.0
        tracker.update(_all_zero(), _all_zero())
        self.assertEqual(tracker.accuracy(), 1.0)
        self.assertEqual(tracker.rolling_accuracy(), 1.0)
        self.assertEqual(tracker.macro_f1(), 0.0)
        self.assertEqual(tracker.rolling_macro_f1(), 0.0)

    def test_partial_window_metrics(self):
        tracker = MetricsTracker(window_size=10)
        # 2 perfect positive samples, 1 all-wrong sample
        tracker.update(_all_one(), _all_one())
        tracker.update(_all_one(), _all_one())
        tracker.update(_all_one(), _all_zero())

        # Per label: TP=2, FP=0, FN=1 -> precision=1.0, recall=2/3 -> F1 = 0.8
        self.assertAlmostEqual(tracker.rolling_accuracy(), 2 / 3, places=6)
        self.assertAlmostEqual(tracker.rolling_macro_f1(), 0.8, places=6)
        self.assertAlmostEqual(tracker.accuracy(), 2 / 3, places=6)
        self.assertAlmostEqual(tracker.macro_f1(), 0.8, places=6)

    def test_eviction_and_cumulative_isolation(self):
        tracker = MetricsTracker(window_size=4)
        # Fill window with 4 perfect predictions
        for _ in range(4):
            tracker.update(_all_one(), _all_one())
        self.assertEqual(tracker.rolling_accuracy(), 1.0)
        self.assertEqual(tracker.rolling_macro_f1(), 1.0)

        # Push 4 completely wrong predictions -> old 4 must be evicted
        for _ in range(4):
            tracker.update(_all_one(), _all_zero())

        self.assertEqual(tracker.rolling_accuracy(), 0.0)
        self.assertEqual(tracker.rolling_macro_f1(), 0.0)

        # Cumulative metrics must still reflect all 8 samples (4 right, 4 wrong)
        summary = tracker.summary()
        self.assertEqual(summary["samples"], 8)
        self.assertAlmostEqual(summary["accuracy"], 0.5, places=4)
        # Per label cumulative: TP=4, FP=0, FN=4 -> precision=1, recall=0.5 -> F1 = 2/3
        self.assertAlmostEqual(summary["macro_f1"], 2 / 3, places=4)

    def test_history_records_rolling_metrics_when_performance_deteriorates(self):
        tracker = MetricsTracker(window_size=500)
        for _ in range(500):
            tracker.update(_all_one(), _all_one())
        for _ in range(500):
            tracker.update(_all_one(), _all_zero())

        self.assertEqual(tracker.history_n, [500, 1000])
        self.assertEqual(tracker.history_acc, [1.0, 0.0])
        self.assertEqual(tracker.history_f1, [1.0, 0.0])
        # Cumulative accuracy remains 0.5
        self.assertAlmostEqual(tracker.accuracy(), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
