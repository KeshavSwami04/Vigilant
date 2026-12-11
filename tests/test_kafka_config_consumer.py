import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

VIGILANT_DIR = Path(__file__).resolve().parent.parent / "vigilant"
if str(VIGILANT_DIR) not in sys.path:
    sys.path.insert(0, str(VIGILANT_DIR))


def _install_confluent_kafka_stub_if_needed():
    if "confluent_kafka" in sys.modules:
        return
    try:
        import confluent_kafka  # noqa: F401
        return
    except ImportError:
        pass

    ck_mod = types.ModuleType("confluent_kafka")

    class KafkaError:
        _PARTITION_EOF = -191

    class KafkaException(Exception):
        pass

    class DummyClient:
        def __init__(self, conf):
            self.conf = conf

    ck_mod.Consumer = DummyClient
    ck_mod.Producer = DummyClient
    ck_mod.KafkaError = KafkaError
    ck_mod.KafkaException = KafkaException
    sys.modules["confluent_kafka"] = ck_mod


_install_confluent_kafka_stub_if_needed()

import config  # noqa: E402
import consumer as consumer_mod  # noqa: E402


class _FakeMsg:
    def __init__(self, payload: bytes | None, err=None):
        self._payload = payload
        self._err = err

    def error(self):
        return self._err

    def value(self):
        return self._payload

    def topic(self):
        return "hate_detection_train"

    def partition(self):
        return 0

    def offset(self):
        return 0


class _FakeConsumer:
    def __init__(self, conf, messages, assign_after_polls: int = 0):
        self.conf = conf
        self._messages = list(messages)
        self._assign_after_polls = assign_after_polls
        self._polls = 0
        self._on_assign = None
        self.committed = 0
        self.closed = False

    def subscribe(self, topics, on_assign=None, on_revoke=None):
        self._on_assign = on_assign

    def poll(self, timeout=1.0):
        self._polls += 1
        if self._on_assign and self._polls == self._assign_after_polls + 1:
            self._on_assign(self, ["p0"])
        if self._messages:
            return self._messages.pop(0)
        return None

    def commit(self, asynchronous=False):
        self.committed += 1

    def close(self):
        self.closed = True


class TestKafkaConfigAndConsumer(unittest.TestCase):
    def _write_ini(self, tmp_dir: str, group_id: str = "my_group", offset_reset: str = "earliest") -> str:
        ini_path = Path(tmp_dir) / "config.ini"
        ini_path.write_text(
            f"[default]\nbootstrap.servers=localhost:9092\n\n"
            f"[consumer]\ngroup.id={group_id}\nauto.offset.reset={offset_reset}\n",
            encoding="utf-8",
        )
        return str(ini_path)

    def test_consumer_config_respects_configured_group_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            ini = self._write_ini(tmp, group_id="vigilant_prod_group", offset_reset="latest")
            with patch.dict(os.environ, {"KAFKA_CONFIG_PATH": ini}):
                conf1 = config.get_consumer_config()
                conf2 = config.get_consumer_config()
            self.assertEqual(conf1["group.id"], "vigilant_prod_group")
            self.assertEqual(conf2["group.id"], "vigilant_prod_group")
            self.assertEqual(conf1["auto.offset.reset"], "latest")

    def test_consumer_config_rejects_empty_group_id_and_invalid_offset_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            ini = self._write_ini(tmp, group_id="")
            with patch.dict(os.environ, {"KAFKA_CONFIG_PATH": ini}):
                with self.assertRaises(ValueError):
                    config.get_consumer_config()
                with self.assertRaises(ValueError):
                    config.get_consumer_config(group_id="ok", auto_offset_reset="invalid")

    def test_consume_topic_waits_for_slow_rebalance_before_idle_timeout(self):
        payload = json.dumps({"comment_text": "hello", "toxic": 0}).encode("utf-8")
        # 2 None polls before assignment, then 1 message, then idle
        fake = _FakeConsumer({}, [None, None, _FakeMsg(payload)], assign_after_polls=2)
        seen = []

        with tempfile.TemporaryDirectory() as tmp:
            ini = self._write_ini(tmp, group_id="stable_group")
            with patch.dict(os.environ, {"KAFKA_CONFIG_PATH": ini}), \
                 patch.object(consumer_mod, "Consumer", return_value=fake), \
                 patch.object(consumer_mod.time, "time", side_effect=[0, 0.2, 0.4, 0.6, 0.8, 5.0]):
                count = consumer_mod._consume_topic(
                    "hate_detection_train",
                    seen.append,
                    timeout_no_msg=1,
                    rebalance_timeout=10,
                )

        self.assertEqual(count, 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(fake.committed, 1)
        self.assertTrue(fake.closed)

    def test_consume_topic_raises_timeout_if_rebalance_never_assigns(self):
        fake = _FakeConsumer({}, [None, None], assign_after_polls=999)

        with tempfile.TemporaryDirectory() as tmp:
            ini = self._write_ini(tmp, group_id="stable_group")
            with patch.dict(os.environ, {"KAFKA_CONFIG_PATH": ini}), \
                 patch.object(consumer_mod, "Consumer", return_value=fake), \
                 patch.object(consumer_mod.time, "time", side_effect=[0.0, 1.0, 12.0]):
                with self.assertRaises(TimeoutError):
                    consumer_mod._consume_topic(
                        "hate_detection_train",
                        lambda r: None,
                        timeout_no_msg=1,
                        rebalance_timeout=10,
                    )
        self.assertTrue(fake.closed)

    def test_consume_topic_raises_on_corrupt_json(self):
        fake = _FakeConsumer({}, [_FakeMsg(b"{not-valid-json")], assign_after_polls=0)

        with tempfile.TemporaryDirectory() as tmp:
            ini = self._write_ini(tmp, group_id="stable_group")
            with patch.dict(os.environ, {"KAFKA_CONFIG_PATH": ini}), \
                 patch.object(consumer_mod, "Consumer", return_value=fake):
                with self.assertLogs("consumer", level="ERROR"):
                    with self.assertRaises(json.JSONDecodeError):
                        consumer_mod._consume_topic("hate_detection_train", lambda r: None)
        self.assertTrue(fake.closed)


if __name__ == "__main__":
    unittest.main()
