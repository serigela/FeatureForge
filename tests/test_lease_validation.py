import tempfile
import unittest
from pathlib import Path
from featureforge.store import connect
from featureforge.broker import claim, publish
from test_ingest_boundaries import event


class LeaseTests(unittest.TestCase):
    def test_invalid_lease_does_not_claim_or_start_transaction(self):
        with tempfile.TemporaryDirectory() as root:
            with connect(Path(root) / "db") as connection:
                publish(connection, event(), now=0)
                connection.commit()
                for duration in (0, -1, float("nan"), float("inf")):
                    with self.subTest(duration=duration):
                        with self.assertRaises(ValueError):
                            claim(connection, now=1, lease_seconds=duration)
                        self.assertFalse(connection.in_transaction)
                with self.assertRaises(ValueError):
                    claim(connection, now=float("nan"))
                self.assertEqual(claim(connection, now=1)["attempts"], 1)
