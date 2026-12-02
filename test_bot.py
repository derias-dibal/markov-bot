import unittest
from app import StochasticLanguageEngine, DATASETS

class TestStochasticEngine(unittest.TestCase):
    def test_generation_and_entropy(self):
        engine = StochasticLanguageEngine(order=2, temperature=1.0, top_k=5)
        engine.train(DATASETS["math_cs"])
        text, entropy = engine.generate(seed="Probability", max_words=25)
        self.assertTrue(text.startswith("Probability"))
        self.assertGreaterEqual(entropy, 0.0)
        self.assertGreater(engine.stats()["unique_states"], 10)

if __name__ == "__main__":
    unittest.main()
