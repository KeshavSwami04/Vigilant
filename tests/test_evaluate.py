import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))

import test_ensemble  # noqa: F401 (ensures river stub if river is not installed)
import test_kafka_config_consumer  # noqa: F401 (ensures confluent_kafka stub if needed)
import evaluate  # noqa: E402
from models.ensemble import LABELS  # noqa: E402


def _write_synthetic_csv(path: Path, n_rows: int = 100) -> None:
    fieldnames = ["id", "comment_text", *LABELS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(n_rows):
            row = {
                "id": str(i),
                "comment_text": f"synthetic comment {i}",
                "toxic": int(i % 4 == 0),
                "severe_toxic": int(i % 10 == 0),
                "obscene": int(i % 5 == 0),
                "threat": int(i % 20 == 0),
                "insult": int(i % 6 == 0),
                "identity_hate": int(i % 12 == 0),
            }
            writer.writerow(row)


class TestEvaluate(unittest.TestCase):
    def test_iterative_stratified_split_is_deterministic_and_disjoint(self):
        rng = np.random.default_rng(7)
        y_mat = (rng.random((120, len(LABELS))) < 0.15).astype(int)

        f1 = evaluate._iterative_stratified_split(y_mat, (0.70, 0.15, 0.15), seed=42)
        f2 = evaluate._iterative_stratified_split(y_mat, (0.70, 0.15, 0.15), seed=42)

        self.assertEqual(f1, f2)
        train_idx, val_idx, test_idx = f1
        self.assertEqual(len(train_idx) + len(val_idx) + len(test_idx), 120)
        self.assertEqual(len(set(train_idx) & set(val_idx)), 0)
        self.assertEqual(len(set(train_idx) & set(test_idx)), 0)
        self.assertEqual(len(set(val_idx) & set(test_idx)), 0)

    def test_training_only_subsampling_preserves_val_test_and_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "synthetic.csv"
            _write_synthetic_csv(csv_path, n_rows=200)

            tr_full, val_full, te_full, _ = evaluate.load_and_split_dataset(
                csv_path, seed=42, max_train_rows=None
            )
            tr_sub, val_sub, te_sub, meta = evaluate.load_and_split_dataset(
                csv_path, seed=42, max_train_rows=50
            )

            self.assertEqual(len(tr_full), 140)
            self.assertEqual(len(tr_sub), 50)
            self.assertEqual(len(val_sub), len(val_full))
            self.assertEqual(len(te_sub), len(te_full))
            self.assertEqual(val_sub, val_full)
            self.assertEqual(te_sub, te_full)

            # All 6 labels retain positive support in val and test
            for label in LABELS:
                self.assertGreater(meta["splits"]["val"]["positives"][label], 0)
                self.assertGreater(meta["splits"]["test"]["positives"][label], 0)

    def test_compute_multilabel_metrics_and_average_precision(self):
        y_true = [
            {"toxic": 1, "severe_toxic": 0, "obscene": 1, "threat": 0, "insult": 0, "identity_hate": 0},
            {"toxic": 1, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0},
            {"toxic": 0, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0},
        ]
        y_prob = [
            {"toxic": 0.9, "severe_toxic": 0.1, "obscene": 0.8, "threat": 0.0, "insult": 0.2, "identity_hate": 0.1},
            {"toxic": 0.6, "severe_toxic": 0.1, "obscene": 0.2, "threat": 0.0, "insult": 0.1, "identity_hate": 0.1},
            {"toxic": 0.2, "severe_toxic": 0.1, "obscene": 0.1, "threat": 0.0, "insult": 0.1, "identity_hate": 0.1},
        ]

        m = evaluate.compute_multilabel_metrics(y_true, y_prob, threshold=0.5)
        self.assertEqual(m["samples"], 3)
        self.assertEqual(m["exact_match_ratio"], 1.0)
        self.assertEqual(m["hamming_loss"], 0.0)
        self.assertEqual(m["micro_f1"], 1.0)
        self.assertEqual(m["macro_f1_supported"], 1.0)
        self.assertAlmostEqual(m["macro_f1"], 2 / 6, places=4)
        self.assertEqual(
            m["unsupported_labels"],
            ["severe_toxic", "threat", "insult", "identity_hate"],
        )
        self.assertEqual(m["per_label"]["toxic"]["ap"], 1.0)
        self.assertEqual(m["per_label"]["obscene"]["ap"], 1.0)
        self.assertIsNone(m["per_label"]["threat"]["ap"])
        self.assertEqual(m["macro_ap"], 1.0)


if __name__ == "__main__":
    unittest.main()
