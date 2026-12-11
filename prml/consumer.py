"""Kafka consumer — trains the ensemble on streamed data with prequential evaluation.

Usage:
    python consumer.py --embedding bow       # use bag-of-words
    python consumer.py --embedding tfidf     # use online TF-IDF
    python consumer.py --embedding all       # run ALL embeddings simultaneously
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from confluent_kafka import Consumer, KafkaError, KafkaException
from config import get_consumer_config

sys.path.insert(0, str(Path(__file__).resolve().parent))

from embeddings import EMBEDDERS
from models.ensemble import MultiLabelEnsemble, LABELS
from models.metrics import MetricsTracker, plot_embedding_comparison

logger = logging.getLogger(__name__)

TRAIN_TOPIC = "hate_detection_train"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR = Path(__file__).resolve().parent.parent / "saved_models"
THRESHOLD = 0.5
COMMIT_INTERVAL = 1000


def _consume_topic(
    topic: str,
    handler,
    group_id: str | None = None,
    auto_offset_reset: str | None = None,
    timeout_no_msg: int = 10,
    rebalance_timeout: int = 60,
):
    """Generic consume loop. Calls handler(row_dict) for each message.

    Waits up to *rebalance_timeout* seconds for initial partition assignment,
    then stops after *timeout_no_msg* seconds with no new messages.
    """
    conf = get_consumer_config(
        group_id=group_id,
        auto_offset_reset=auto_offset_reset,
    )
    consumer = Consumer(conf)

    assigned = False
    assign_time: float | None = None

    def _on_assign(_consumer, partitions):
        nonlocal assigned, assign_time
        assigned = True
        assign_time = time.time()
        logger.info("Assigned %d partition(s) on topic '%s'", len(partitions), topic)

    def _on_revoke(_consumer, partitions):
        nonlocal assigned
        assigned = False
        logger.info("Revoked %d partition(s) on topic '%s'", len(partitions), topic)

    consumer.subscribe([topic], on_assign=_on_assign, on_revoke=_on_revoke)

    start_time = time.time()
    last_msg_time: float | None = None
    count = 0

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            now = time.time()

            if msg is None:
                if not assigned:
                    if now - start_time > rebalance_timeout:
                        raise TimeoutError(
                            f"Timed out after {rebalance_timeout}s waiting for Kafka "
                            f"partition assignment on topic '{topic}'"
                        )
                    continue

                idle_since = last_msg_time if last_msg_time is not None else (assign_time or start_time)
                if now - idle_since > timeout_no_msg:
                    if count == 0:
                        logger.warning(
                            "No messages received on topic '%s' within %ds after partition assignment.",
                            topic,
                            timeout_no_msg,
                        )
                    print(f"  No messages for {timeout_no_msg}s — stopping.")
                    break
                continue

            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                logger.error("Kafka consumer error on topic '%s': %s", topic, msg.error())
                raise KafkaException(msg.error())

            last_msg_time = now
            try:
                row = json.loads(msg.value().decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                logger.error(
                    "Failed to decode message on topic '%s' partition=%s offset=%s: %s",
                    msg.topic(),
                    msg.partition(),
                    msg.offset(),
                    exc,
                )
                raise

            handler(row)
            count += 1

            if count % COMMIT_INTERVAL == 0:
                consumer.commit(asynchronous=False)
                print(f"  [{topic}] Consumed {count:,} messages …")

        if count > 0:
            consumer.commit(asynchronous=False)
    except KafkaException as exc:
        logger.error("Kafka error during consumption on '%s': %s", topic, exc, exc_info=True)
        raise
    finally:
        consumer.close()

    print(f"✔ [{topic}] Consumed {count:,} messages total.")
    return count


def _prequential_step(embedder, ensemble: MultiLabelEnsemble, tracker: MetricsTracker, text: str, y: dict[str, int]):
    """Execute one strict prequential (test-then-train) step:

    1. Transform text using embedder state available *before* this document.
    2. Predict with the current ensemble.
    3. Update evaluation metrics against true labels.
    4. Update stateful embedder statistics (e.g., TF-IDF DF) after prediction.
    5. Train the ensemble on the exact feature vector from step 1.
    """
    x = embedder.transform(text)
    y_pred = ensemble.predict_one(x)
    tracker.update(y, y_pred)
    if hasattr(embedder, "partial_fit"):
        embedder.partial_fit(text)
    ensemble.learn_one(x, y)


def _save_embedder(embedder, embedding_name: str):
    """Persist stateful embedders (e.g. TfidfEmbedder) in frozen inference mode."""
    if hasattr(embedder, "freeze"):
        embedder.freeze()
    if hasattr(embedder, "save"):
        embedder.save(MODEL_DIR / f"embedder_{embedding_name}.json")


def run_pipeline(
    embedding_name: str,
    threshold: float = THRESHOLD,
    group_id: str | None = None,
    auto_offset_reset: str | None = None,
):
    """Prequential train pipeline for one embedding type."""
    print(f"\n{'#'*60}")
    print(f"  Embedding: {embedding_name}")
    print(f"{'#'*60}")

    embedder = EMBEDDERS[embedding_name]()
    ensemble = MultiLabelEnsemble(threshold=threshold)
    tracker = MetricsTracker()

    print("\nTraining (prequential) …")
    train_count = 0

    def train_handler(row: dict):
        nonlocal train_count

        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}
        _prequential_step(embedder, ensemble, tracker, text, y)

        train_count += 1
        if train_count % 1000 == 0:
            print(f"    [{embedding_name}] {train_count:,} rows  "
                  f"(acc={tracker.accuracy():.4f}  macro-f1={tracker.macro_f1():.4f})")

    _consume_topic(
        TRAIN_TOPIC,
        train_handler,
        group_id=group_id,
        auto_offset_reset=auto_offset_reset,
    )

    tracker.print_summary(f"{embedding_name} — prequential")
    tag = f"{embedding_name}_train"
    tracker.plot_rolling(OUTPUT_DIR, tag)
    tracker.plot_per_label_f1(OUTPUT_DIR, tag)
    tracker.save_json(OUTPUT_DIR, tag)

    _save_embedder(embedder, embedding_name)
    ensemble.save(MODEL_DIR / f"ensemble_{embedding_name}.pkl")

    return tracker


def run_all_pipelines(
    skip: list[str] | None = None,
    threshold: float = THRESHOLD,
    group_id: str | None = None,
    auto_offset_reset: str | None = None,
):
    """Train ALL embeddings in a single pass over the stream.

    Consumes the topic only once and feeds every embedding/ensemble
    simultaneously.
    """
    skip = set(skip or [])
    active = {k: v for k, v in EMBEDDERS.items() if k not in skip}

    if skip:
        print(f"\nSkipping: {', '.join(skip)}")

    print(f"\n{'#'*60}")
    print(f"  Running embeddings: {', '.join(active.keys())}")
    print(f"{'#'*60}")

    pipelines: dict[str, dict] = {}
    for name, EmbCls in active.items():
        pipelines[name] = {
            "embedder": EmbCls(),
            "ensemble": MultiLabelEnsemble(threshold=threshold),
            "tracker": MetricsTracker(),
        }

    print("\nTraining (prequential, all embeddings) …")

    _all_count = 0

    def train_handler_all(row: dict):
        nonlocal _all_count
        text = row.get("comment_text", "")
        y = {l: int(row.get(l, 0)) for l in LABELS}

        for name, p in pipelines.items():
            _prequential_step(p["embedder"], p["ensemble"], p["tracker"], text, y)

        _all_count += 1
        if _all_count % 1000 == 0:
            stats = "  |  ".join(
                f"{n}: acc={p['tracker'].accuracy():.4f} f1={p['tracker'].macro_f1():.4f}"
                for n, p in pipelines.items()
            )
            print(f"    {_all_count:,} rows  {stats}")

    _consume_topic(
        TRAIN_TOPIC,
        train_handler_all,
        group_id=group_id,
        auto_offset_reset=auto_offset_reset,
    )

    all_trackers: dict[str, MetricsTracker] = {}
    for name, p in pipelines.items():
        p["tracker"].print_summary(f"{name} — prequential")
        tag = f"{name}_train"
        p["tracker"].plot_rolling(OUTPUT_DIR, tag)
        p["tracker"].plot_per_label_f1(OUTPUT_DIR, tag)
        p["tracker"].save_json(OUTPUT_DIR, tag)
        _save_embedder(p["embedder"], name)
        p["ensemble"].save(MODEL_DIR / f"ensemble_{name}.pkl")
        all_trackers[name] = p["tracker"]

    plot_embedding_comparison(all_trackers, OUTPUT_DIR)
    print("\n✔ All embeddings trained and evaluated.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Consume Kafka stream, train ensemble (prequential)")
    parser.add_argument("--embedding", default="bow",
                        choices=list(EMBEDDERS.keys()) + ["all"],
                        help="Which embedding to use (default: bow)")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Probability threshold for positive prediction (default: 0.5)")
    parser.add_argument("--skip", nargs="+", default=[],
                        choices=list(EMBEDDERS.keys()),
                        help="Embeddings to skip when using --embedding all (e.g. --skip distilbert e5)")
    parser.add_argument("--group-id", type=str, default=None,
                        help="Override Kafka consumer group.id from config.ini")
    parser.add_argument("--offset-reset", choices=["earliest", "latest"], default=None,
                        help="Explicit Kafka auto.offset.reset behavior")
    args = parser.parse_args()

    if args.embedding == "all":
        run_all_pipelines(
            skip=args.skip,
            threshold=args.threshold,
            group_id=args.group_id,
            auto_offset_reset=args.offset_reset,
        )
    else:
        run_pipeline(
            args.embedding,
            threshold=args.threshold,
            group_id=args.group_id,
            auto_offset_reset=args.offset_reset,
        )