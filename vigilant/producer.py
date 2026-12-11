import csv
import json
import logging
import sys
from pathlib import Path

from confluent_kafka import Producer
from config import get_producer_config

logger = logging.getLogger(__name__)

import os

BASE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BASE_DIR.parent
DATASET_DIR = BASE_DIR / "dataset"


def resolve_train_csv() -> Path:
    """Resolve the training CSV path without moving or copying dataset files."""
    env_path = os.getenv("VIGILANT_TRAIN_CSV")
    if env_path:
        return Path(env_path)
    candidates = [
        REPO_ROOT / "train.csv" / "train.csv",
        REPO_ROOT / "train.csv",
        DATASET_DIR / "train.csv",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


TRAIN_CSV = resolve_train_csv()

TRAIN_TOPIC = "hate_detection_train"


def produce_csv(csv_path: Path, topic: str, labels_path: Path | None = None):
    """Stream rows from *csv_path* to Kafka *topic*.

    For test data, if *labels_path* is given the labels are merged into
    each message so the consumer can evaluate.
    """
    conf = get_producer_config()
    producer = Producer(conf)
    failed_deliveries = 0

    def acked(err, msg):
        nonlocal failed_deliveries
        if err is not None:
            failed_deliveries += 1
            logger.error(
                "Failed to deliver message (topic=%s, key=%s): %s",
                msg.topic() if msg else topic,
                msg.key() if msg else None,
                err,
            )

    labels_map: dict[str, dict] = {}
    if labels_path:
        with open(labels_path, newline="", encoding="utf-8") as lf:
            for row in csv.DictReader(lf):
                if row.get("toxic") == "-1":
                    continue
                labels_map[row["id"]] = row

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        count = 0
        for i, row in enumerate(reader):
            if labels_path:
                lid = row.get("id", "")
                if lid not in labels_map:
                    continue
                row.update(labels_map[lid])

            payload = json.dumps(row).encode("utf-8")
            key = row.get("id", str(i))
            try:
                producer.produce(topic, key=key, value=payload, callback=acked)
            except BufferError:
                producer.poll(0.5)
                producer.produce(topic, key=key, value=payload, callback=acked)
            producer.poll(0)
            count += 1

            if count % 10_000 == 0:
                producer.flush()
                print(f"  [{topic}] Produced {count:,} messages …")

    remaining = producer.flush(timeout=30.0)
    if remaining > 0:
        raise RuntimeError(
            f"{remaining} message(s) were not flushed to topic '{topic}' before timeout"
        )
    if failed_deliveries > 0:
        raise RuntimeError(
            f"Kafka delivery failed for {failed_deliveries} message(s) on topic '{topic}'"
        )
    print(f"✔ [{topic}] Done — {count:,} messages produced from {csv_path.name}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    print("\n→ Streaming training data …")
    produce_csv(TRAIN_CSV, TRAIN_TOPIC)