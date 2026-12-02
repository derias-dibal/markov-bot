import os
import unittest
from bpe import BPETokenizer
from engine import InterpolatedMarkovEngine
from store import TransitionStore


class TestV3Pipeline(unittest.TestCase):
    def test_bpe_roundtrip(self):
        tok = BPETokenizer(num_merges=40)
        sample = "Stochastic processes and probability distributions model uncertainty."
        tok.train(sample)
        encoded = tok.encode(sample)
        decoded = tok.decode(encoded)
        self.assertEqual(decoded, sample)

    def test_sqlite_checkpoint_roundtrip(self):
        db_file = "test_temp.db"
        if os.path.exists(db_file):
            os.remove(db_file)
        store = TransitionStore(db_file)
        eng = InterpolatedMarkovEngine(max_order=3, bpe_merges=30)
        eng.train("Linear algebra maps vector spaces into projections.")
        store.save_model("unit_test_model", eng)

        snap = store.load_model("unit_test_model")
        restored = InterpolatedMarkovEngine()
        restored.load_from_snapshot(snap)
        frames = list(restored.stream_generate(seed="Linear", max_tokens=10))
        self.assertTrue(len(frames) > 1)
        os.remove(db_file)


if __name__ == "__main__":
    unittest.main()
