import unittest
from app import DATASETS
from engine import InterpolatedMarkovEngine


class TestMarkovBot(unittest.TestCase):
    def test_training_and_generation(self):
        bot = InterpolatedMarkovEngine(max_order=2, bpe_merges=60)
        bot.train(DATASETS["math_cs"])
        self.assertGreater(bot.stats()["unique_states"], 0)
        output, entropy = bot.generate(seed="Probability", max_words=20)
        self.assertTrue(output.startswith("Probability"))
        self.assertGreater(len(output.split()), 1)
        self.assertGreaterEqual(entropy, 0.0)


if __name__ == "__main__":
    unittest.main()
