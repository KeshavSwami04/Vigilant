import sys
import tempfile
import unittest
from pathlib import Path

PRML_DIR = Path(__file__).resolve().parent.parent / "prml"
if str(PRML_DIR) not in sys.path:
    sys.path.insert(0, str(PRML_DIR))

from embeddings.tfidf import TfidfEmbedder


class TestTfidfPersistence(unittest.TestCase):
    def test_frozen_mode_does_not_mutate_idf(self):
        emb = TfidfEmbedder()
        emb.transform("hello world")
        emb.transform("hello there")

        self.assertEqual(emb.doc_count, 2)
        self.assertEqual(emb.df["hello"], 2)
        self.assertEqual(emb.df["world"], 1)

        emb.freeze()
        self.assertTrue(emb.frozen)

        # Inference on unseen tokens must not change doc_count or df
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
            emb.transform(doc)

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


if __name__ == "__main__":
    unittest.main()
