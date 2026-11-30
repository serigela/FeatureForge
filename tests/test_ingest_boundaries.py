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
