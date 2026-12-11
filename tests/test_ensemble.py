import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))


class _StubModel:
    """Picklable deterministic stub for river classifiers when river is not installed."""

    def __init__(self, base_prob: float = 0.2, fail_learn: bool = False, fail_pred: bool = False):
        self.base_prob = base_prob
        self.fail_learn = fail_learn
        self.fail_pred = fail_pred
        self.seen = 0

    def learn_one(self, x, y):
        if self.fail_learn:
            raise ValueError("synthetic learn failure")
        self.seen += 1

    def predict_proba_one(self, x):
        if self.fail_pred:
            raise RuntimeError("synthetic predict failure")
        p = min(0.95, self.base_prob + 0.05 * self.seen + 0.01 * len(x))
        return {0: 1.0 - p, 1: p}


def _install_river_stub_if_needed():
    if "river" in sys.modules:
        return None
    try:
        import river  # noqa: F401
        return None
    except ImportError:
        pass

    river_mod = types.ModuleType("river")
    forest_mod = types.ModuleType("river.forest")
    linear_mod = types.ModuleType("river.linear_model")
    optim_mod = types.ModuleType("river.optim")
    tree_mod = types.ModuleType("river.tree")

    forest_mod.ARFClassifier = lambda **kwargs: _StubModel(base_prob=0.35)
    tree_mod.HoeffdingAdaptiveTreeClassifier = lambda **kwargs: _StubModel(base_prob=0.25)
    linear_mod.LogisticRegression = lambda **kwargs: _StubModel(base_prob=0.45)
    optim_mod.Adam = lambda **kwargs: object()

    river_mod.forest = forest_mod
    river_mod.linear_model = linear_mod
    river_mod.optim = optim_mod
    river_mod.tree = tree_mod

    installed = {
        "river": river_mod,
        "river.forest": forest_mod,
        "river.linear_model": linear_mod,
        "river.optim": optim_mod,
        "river.tree": tree_mod,
    }
    sys.modules.update(installed)
    return installed


_STUB_MODULES = _install_river_stub_if_needed()
from models.ensemble import LABELS, MultiLabelEnsemble  # noqa: E402


class TestMultiLabelEnsemble(unittest.TestCase):
    def test_serialization_round_trip_preserves_state_and_predictions(self):
        ens = MultiLabelEnsemble(threshold=0.37, max_neg_ratio=5)
        samples = [
            ({"bad": 1.0, "word": 1.0}, {"toxic": 1, "insult": 1}),
            ({"good": 1.0, "day": 1.0}, {"toxic": 0}),
            ({"awful": 2.0}, {"toxic": 1, "obscene": 1}),
        ]
        for x, y in samples:
            ens.learn_one(x, y)

        probe = {"bad": 1.0, "awful": 1.0}
        probas_before = ens.predict_proba_one(probe)
        preds_before = ens.predict_one(probe)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ensemble_bow.pkl"
            ens.save(path)

            loaded = MultiLabelEnsemble.from_file(path)
            self.assertEqual(loaded.threshold, 0.37)
            self.assertEqual(loaded.max_neg_ratio, 5)
            self.assertEqual(loaded._pos, ens._pos)
            self.assertEqual(loaded._neg, ens._neg)

            probas_after = loaded.predict_proba_one(probe)
            preds_after = loaded.predict_one(probe)
            self.assertEqual(probas_after, probas_before)
            self.assertEqual(preds_after, preds_before)

    def test_legacy_checkpoint_loads_with_defaults(self):
        ens = MultiLabelEnsemble(threshold=0.6)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pkl"
            with open(path, "wb") as f:
                pickle.dump(ens.models, f)

            with self.assertLogs("models.ensemble", level="WARNING"):
                loaded = MultiLabelEnsemble.from_file(path)

            self.assertEqual(loaded.threshold, 0.5)
            self.assertEqual(loaded._pos, {l: 0 for l in LABELS})
            self.assertEqual(loaded._neg, {l: 0 for l in LABELS})

    def test_learn_one_does_not_swallow_exceptions(self):
        ens = MultiLabelEnsemble()
        ens.models["toxic"]["lr"] = _StubModel(fail_learn=True)

        with self.assertLogs("models.ensemble", level="ERROR"):
            with self.assertRaises(ValueError):
                ens.learn_one({"word": 1.0}, {"toxic": 1})

    def test_predict_proba_raises_when_all_models_fail(self):
        ens = MultiLabelEnsemble()
        for name in list(ens.models["toxic"].keys()):
            ens.models["toxic"][name] = _StubModel(fail_pred=True)

        with self.assertLogs("models.ensemble", level="WARNING"):
            with self.assertRaises(RuntimeError):
                ens.predict_proba_one({"word": 1.0})

    def test_predict_proba_partial_failure_logs_and_averages_healthy_models(self):
        ens = MultiLabelEnsemble()
        ens.models["toxic"]["arf"] = _StubModel(base_prob=0.40)
        ens.models["toxic"]["hat"] = _StubModel(fail_pred=True)
        ens.models["toxic"]["lr"] = _StubModel(base_prob=0.60)

        with self.assertLogs("models.ensemble", level="WARNING"):
            probas = ens.predict_proba_one({"word": 1.0})

        # (0.41 + 0.61) / 2 = 0.51
        self.assertAlmostEqual(probas["toxic"], 0.51, places=6)


if __name__ == "__main__":
    unittest.main()
