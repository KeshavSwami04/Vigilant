from __future__ import annotations

import json
import math
from pathlib import Path

from .base import BaseEmbedder


class TfidfEmbedder(BaseEmbedder):
    """Streaming TF-IDF: tracks DF counts and total docs seen so far."""

    def __init__(self, frozen: bool = False):
        self.doc_count: int = 0
        self.df: dict[str, int] = {}
        self.frozen: bool = frozen

    def freeze(self) -> "TfidfEmbedder":
        """Switch to frozen inference mode (IDF statistics are not mutated)."""
        self.frozen = True
        return self

    def unfreeze(self) -> "TfidfEmbedder":
        """Switch to online learning mode (IDF statistics update per document)."""
        self.frozen = False
        return self

    def partial_fit(self, text: str) -> "TfidfEmbedder":
        """Update document-frequency statistics for *text* unless frozen."""
        if self.frozen:
            return self
        tokens = self._tokenize(text)
        if not tokens:
            return self
        self.doc_count += 1
        for tok in set(tokens):
            self.df[tok] = self.df.get(tok, 0) + 1
        return self

    def update(self, text: str) -> "TfidfEmbedder":
        """Alias for :meth:`partial_fit`."""
        return self.partial_fit(text)

    def transform(self, text: str) -> dict[str, float]:
        """Compute TF-IDF features using current IDF state without mutating it."""
        tokens = self._tokenize(text)
        if not tokens:
            return {}

        tf: dict[str, float] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0
        doc_len = len(tokens)

        result: dict[str, float] = {}
        for tok, count in tf.items():
            idf = math.log((1 + self.doc_count) / (1 + self.df.get(tok, 0))) + 1
            result[tok] = (count / doc_len) * idf
        return result

    def save(self, path: str | Path) -> None:
        """Persist doc_count and document-frequency state to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "doc_count": self.doc_count,
            "df": self.df,
            "frozen": self.frozen,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f)

    def load(self, path: str | Path, frozen: bool | None = None) -> None:
        """Load doc_count and document-frequency state from JSON."""
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.doc_count = int(state["doc_count"])
        self.df = {str(k): int(v) for k, v in state["df"].items()}
        self.frozen = bool(state.get("frozen", True)) if frozen is None else frozen

    @classmethod
    def from_file(cls, path: str | Path, frozen: bool = True) -> "TfidfEmbedder":
        """Load a fitted TfidfEmbedder from disk (frozen by default for inference)."""
        emb = cls(frozen=frozen)
        emb.load(path, frozen=frozen)
        return emb
