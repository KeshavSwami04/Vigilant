import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))

import test_ensemble  # noqa: F401 (ensures river stub if river is not installed)
import cli  # noqa: E402
from models.ensemble import LABELS  # noqa: E402


class TestCli(unittest.TestCase):
    def test_predict_calls_predict_proba_one_only_once(self):
        class _CountingEnsemble:
            threshold = 0.5
            proba_calls = 0
            predict_one_calls = 0

            def predict_proba_one(self, x):
                self.proba_calls += 1
                return {l: (0.8 if l == "toxic" else 0.1) for l in LABELS}

            def predict_one(self, x):
                self.predict_one_calls += 1
                raise AssertionError("CLI should not call predict_one() separately")

        class _StubEmbedder:
            def transform(self, text):
                return {"tok": 1.0}

        ens = _CountingEnsemble()
        buf = io.StringIO()
        with redirect_stdout(buf):
            cli.predict(ens, _StubEmbedder(), "test sentence")

        self.assertEqual(ens.proba_calls, 1)
        self.assertEqual(ens.predict_one_calls, 0)
        self.assertIn("Flagged: toxic", buf.getvalue())

    def test_threshold_validation_rejects_out_of_range(self):
        for bad in ("-0.1", "1.5", "not-a-number"):
            with patch.object(sys, "argv", ["cli.py", "--threshold", bad]):
                with self.assertRaises(SystemExit) as ctx:
                    with patch("sys.stderr", new=io.StringIO()):
                        cli.main()
                self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
