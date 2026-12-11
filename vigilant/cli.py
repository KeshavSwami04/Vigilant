"""CLI inference — type a sentence, get toxicity predictions.
Usage:
    python cli.py                              # interactive mode (bow)
    python cli.py --embedding tfidf            # use TF-IDF embedder
    python cli.py --text "you are an idiot"    # single prediction, then exit
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import EMBEDDERS
from models.ensemble import MultiLabelEnsemble, LABELS

MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models"


def load_ensemble(embedding_name: str) -> MultiLabelEnsemble:
    model_path = MODEL_DIR / f"ensemble_{embedding_name}.pkl"
    if not model_path.exists():
        print(f"Error: No saved model found at {model_path}")
        print(f"Train first via: python consumer.py --embedding {embedding_name}")
        sys.exit(1)
    return MultiLabelEnsemble.from_file(model_path)


def load_embedder(embedding_name: str):
    emb_cls = EMBEDDERS[embedding_name]
    if hasattr(emb_cls, "from_file"):
        emb_path = MODEL_DIR / f"embedder_{embedding_name}.json"
        if not emb_path.exists():
            print(f"Error: No saved embedder state found at {emb_path}")
            print(f"Train first via: python consumer.py --embedding {embedding_name}")
            sys.exit(1)
        return emb_cls.from_file(emb_path, frozen=True)
    return emb_cls()


def _valid_threshold(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: '{value}'") from exc
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError(
            f"threshold must be between 0.0 and 1.0, got {parsed}"
        )
    return parsed


def predict(ensemble: MultiLabelEnsemble, embedder, text: str):
    x = embedder.transform(text)
    probas = ensemble.predict_proba_one(x)
    preds = {label: int(p >= ensemble.threshold) for label, p in probas.items()}

    print(f"\n  Input : {text}")
    print(f"  {'─'*50}")
    flagged = []
    for label in LABELS:
        marker = "██" if preds[label] == 1 else "  "
        print(f"  {marker} {label:20s}  pred={preds[label]}  prob={probas[label]:.3f}")
        if preds[label] == 1:
            flagged.append(label)

    if flagged:
        print(f"\n  ⚠  Flagged: {', '.join(flagged)}")
    else:
        print(f"\n  ✔  Not toxic")
    print()


def main():
    parser = argparse.ArgumentParser(description="CLI toxicity inference")
    parser.add_argument("--embedding", default="bow",
                        choices=list(EMBEDDERS.keys()),
                        help="Embedding type (default: bow)")
    parser.add_argument("--text", type=str, default=None,
                        help="Single sentence to classify (skips interactive mode)")
    parser.add_argument("--threshold", type=_valid_threshold, default=None,
                        help="Override saved probability threshold (0.0 to 1.0)")
    args = parser.parse_args()

    print(f"Loading ensemble for '{args.embedding}' …")
    ensemble = load_ensemble(args.embedding)
    if args.threshold is not None:
        ensemble.threshold = args.threshold
    embedder = load_embedder(args.embedding)

    if args.text:
        predict(ensemble, embedder, args.text)
        return

    print("Interactive mode — type a sentence and press Enter. Ctrl+C to quit.\n")
    try:
        while True:
            text = input(">>> ").strip()
            if not text:
                continue
            predict(ensemble, embedder, text)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
