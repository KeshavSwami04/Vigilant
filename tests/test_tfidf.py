import sys
import tempfile
import unittest
from pathlib import Path

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))

from embeddings.bow import BoWEmbedder
from embeddings.tfidf import TfidfEmbedder


class TestTfidfPersistence(unittest.TestCase):
    def test_transform_does_not_mutate_state(self):
        emb = TfidfEmbedder()
        x1 = emb.transform("hello world")
        self.assertEqual(emb.doc_count, 0)
        self.assertEqual(emb.df, {})

        x2 = emb.transform("hello world")
        self.assertEqual(x1, x2)
        self.assertEqual(emb.doc_count, 0)
        self.assertEqual(emb.df, {})

    def test_partial_fit_updates_subsequent_idf(self):
        emb = TfidfEmbedder()
        before = emb.transform("alpha beta")
        emb.partial_fit("alpha gamma")
        emb.partial_fit("alpha delta")
        after = emb.transform("alpha beta")

        self.assertEqual(emb.doc_count, 2)
        self.assertEqual(emb.df["alpha"], 2)
        self.assertNotIn("beta", emb.df)
        # alpha appears in all 2 docs -> idf=1.0; beta is unseen -> idf=log(3/1)+1 > 1.0
        self.assertAlmostEqual(after["alpha"], 0.5, places=6)
        self.assertGreater(after["beta"], before["beta"])

    def test_frozen_mode_does_not_mutate_idf(self):
        emb = TfidfEmbedder()
        emb.partial_fit("hello world")
        emb.partial_fit("hello there")

        self.assertEqual(emb.doc_count, 2)
        self.assertEqual(emb.df["hello"], 2)
        self.assertEqual(emb.df["world"], 1)

        emb.freeze()
        self.assertTrue(emb.frozen)

        # partial_fit and transform on unseen tokens must not change doc_count or df
        emb.partial_fit("brand new unseen tokens")
        feats_first = emb.transform("brand new unseen tokens")
        self.assertEqual(emb.doc_count, 2)
        self.assertNotIn("brand", emb.df)
        self.assertEqual(emb.df["hello"], 2)

        # Repeated inference produces identical features
        feats_second = emb.transform("brand new unseen tokens")
        self.assertEqual(feats_first, feats_second)

    def test_save_and_from_file_round_trip(self):
        emb = TfidfEmbedder()
        corpus = [
            "you are an idiot",
            "have a nice day",
            "idiot move by you",
        ]
        for doc in corpus:
            emb.partial_fit(doc)

        emb.freeze()
        expected = emb.transform("you are nice")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "embedder_tfidf.json"
            emb.save(path)

            loaded = TfidfEmbedder.from_file(path, frozen=True)
            self.assertTrue(loaded.frozen)
            self.assertEqual(loaded.doc_count, emb.doc_count)
            self.assertEqual(loaded.df, emb.df)

            actual = loaded.transform("you are nice")
            self.assertEqual(actual, expected)
            # Ensure loaded embedder remains frozen
            self.assertEqual(loaded.doc_count, emb.doc_count)

    def test_prequential_step_uses_pre_update_features_for_predict_and_learn(self):
        import test_kafka_config_consumer  # noqa: F401 (ensures confluent_kafka stub if needed)
        import test_ensemble  # noqa: F401 (ensures river stub if needed)
        import consumer as consumer_mod
        from models.metrics import MetricsTracker

        recorded = []

        class _RecordingEnsemble:
            def predict_one(self, x):
                recorded.append(("predict", dict(x)))
                return {l: 0 for l in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]}

            def learn_one(self, x, y):
                recorded.append(("learn", dict(x), dict(y)))

        emb = TfidfEmbedder()
        emb.partial_fit("baseline comment")
        expected_x = emb.transform("unique_token baseline")

        ens = _RecordingEnsemble()
        tracker = MetricsTracker(window_size=10)
        y_true = {"toxic": 1, "severe_toxic": 0, "obscene": 0, "threat": 0, "insult": 0, "identity_hate": 0}

        consumer_mod._prequential_step(emb, ens, tracker, "unique_token baseline", y_true)

        # 1. Prediction and training both used the pre-update feature vector
        self.assertEqual(recorded[0], ("predict", expected_x))
        self.assertEqual(recorded[1], ("learn", expected_x, y_true))
        # 2. TF-IDF state was updated after prediction for subsequent documents
        self.assertEqual(emb.doc_count, 2)
        self.assertEqual(emb.df["unique_token"], 1)
        # 3. BoW embedder without partial_fit also works cleanly
        bow = BoWEmbedder()
        consumer_mod._prequential_step(bow, ens, tracker, "hello world", y_true)
        self.assertEqual(tracker.n, 2)


if __name__ == "__main__":
    unittest.main()
