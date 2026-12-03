import unittest
from engine import InterpolatedMarkovEngine

NORMAL_LOGS = """
GET /api/v1/users/profile HTTP/1.1 200 OK.
POST /api/v1/auth/login HTTP/1.1 200 OK.
GET /api/v1/orders/history HTTP/1.1 200 OK.
GET /api/v1/products/catalog HTTP/1.1 200 OK.
PUT /api/v1/users/settings HTTP/1.1 200 OK.
"""

MIXED_BATCH = """
GET /api/v1/orders/catalog HTTP/1.1 200 OK.
GET /api/v1/users/history HTTP/1.1 200 OK.
GET /api/v1/users/../../etc/passwd?id=1%20OR%201=1 HTTP/1.1 500 ERR.
POST /api/v1/auth/login HTTP/1.1 200 OK.
"""


class TestLogAnomalyScorer(unittest.TestCase):
    def test_flags_injection_payload(self):
        eng = InterpolatedMarkovEngine(max_order=3, bpe_merges=60)
        eng.train(NORMAL_LOGS)
        report = eng.score_lines(MIXED_BATCH, z_threshold=1.2)
        flagged = [r for r in report["results"] if r["is_anomaly"]]
        self.assertEqual(len(flagged), 1)
        self.assertIn("etc/passwd", flagged[0]["text"])


if __name__ == "__main__":
    unittest.main()
