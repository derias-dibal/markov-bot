import random
import unittest
from engine import InterpolatedMarkovEngine

TRAIN_CORPUS = """
Mathematics is the music of reason and the foundation of rigorous thought.
Probability is the very guide of life, governing uncertainty across every stochastic process.
Linear algebra is the mathematics of data, mapping high-dimensional vector spaces into projections.
Information theory quantifies surprise through Shannon entropy and bounds lossless compression.
Every algorithm is a finite sequence of rigorous instructions designed to transform input states.
"""

IN_DOMAIN_TEST = "Probability is the foundation of rigorous thought and Shannon entropy."
OUT_OF_DOMAIN_TEST = "Bananas and pineapples grow quickly in tropical coastal orchards."


class TestInterpolatedEngine(unittest.TestCase):
    def test_unseen_seed_backoff(self):
        random.seed(42)
        engine = InterpolatedMarkovEngine(max_order=3, temperature=0.9, top_k=5)
        engine.train(TRAIN_CORPUS)
        text, entropy = engine.generate(seed="Quantum topological", max_words=30)
        self.assertTrue(text.startswith("Quantum topological"))
        self.assertGreater(len(text.split()), 3)
        self.assertGreater(entropy, 0.0)

    def test_perplexity_discrimination(self):
        engine = InterpolatedMarkovEngine(max_order=3)
        engine.train(TRAIN_CORPUS)
        in_metrics = engine.evaluate_perplexity(IN_DOMAIN_TEST)
        out_metrics = engine.evaluate_perplexity(OUT_OF_DOMAIN_TEST)
        self.assertLess(in_metrics["perplexity"], out_metrics["perplexity"])


if __name__ == "__main__":
    unittest.main()
