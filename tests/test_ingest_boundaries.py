import json
import tempfile
import unittest
from pathlib import Path
from featureforge.store import connect, ingest, insert_event, validate


def event(**changes):
    return dict(event_id="a", user_id="u", event_time="2025-01-01T00:00:00+00:00",
                amount=10, merchant_category="retail", device_id="d", **changes)


class BoundaryTests(unittest.TestCase):
    def test_overflow_is_quarantined_and_batch_continues(self):
        rows = [event(), event(), event()]
        rows[0]["amount"] = 10**400
        rows[1]["event_time"] = "0001-01-01T00:00:00+01:00"
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "input.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with connect(Path(root) / "db") as connection:
                self.assertEqual(ingest(connection, source),
                                 dict(accepted=1, duplicates=0, quarantined=2))

    def test_collision_compares_the_winning_payload(self):
        with tempfile.TemporaryDirectory() as root:
            with connect(Path(root) / "db") as connection:
                connection.execute("""CREATE TEMP TRIGGER competitor BEFORE INSERT ON events
                    WHEN NEW.amount = 20 BEGIN
                    INSERT INTO events VALUES
                    (NEW.event_id,NEW.user_id,NEW.event_time,10,NEW.merchant_category,
                     NEW.device_id,NEW.label,NEW.ingested_at);
                    END""")
                payload = event()
                payload["amount"] = 20
                with self.assertRaisesRegex(ValueError, "different data"):
                    insert_event(connection, validate(payload))
                self.assertFalse(insert_event(connection, validate(event())))

    def test_earliest_supported_timestamp_can_be_featurized(self):
        from featureforge.features import compute
        payload = event()
        payload["event_time"] = "0001-01-01T00:00:00+00:00"
        payload = validate(payload)
        with tempfile.TemporaryDirectory() as root:
            with connect(Path(root) / "db") as connection:
                insert_event(connection, payload)
                features = compute(connection, payload)
                self.assertEqual(features["count_24h"], 0)
                self.assertEqual(features["amount_24h"], 0)
