import json
import tempfile
import unittest
from pathlib import Path
from featureforge.store import connect, insert_event, validate
from featureforge.features import compute, FEATURE_NAMES
from featureforge.online import persist, parity_report


class ParityValidationTests(unittest.TestCase):
    def test_corrupted_features_are_reported(self):
        event = validate(dict(event_id="a", user_id="u", amount=10,
                              event_time="2025-01-01T00:00:00+00:00",
                              merchant_category="retail", device_id="d"))
        with tempfile.TemporaryDirectory() as root:
            with connect(Path(root) / "events.db") as connection:
                insert_event(connection, event)
                features = compute(connection, event)
                persist(connection, event, features)
                for value in (float("nan"), float("inf"), None, "bad", True):
                    with self.subTest(value=value):
                        corrupted = {**features, FEATURE_NAMES[0]: value}
                        connection.execute("UPDATE online_features SET features_json=?",
                                           (json.dumps(corrupted),))
                        result = parity_report(connection)
                        self.assertEqual(result["mismatch_count"], 1)
                        self.assertEqual(result["mismatches"][0]["invalid_features"],
                                         [FEATURE_NAMES[0]])
