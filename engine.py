import math
import random
import re
from collections import Counter, defaultdict


class InterpolatedMarkovEngine:
    def __init__(self, max_order=3, temperature=1.0, top_k=10, lambdas=None):
        self.max_order = max(1, min(max_order, 5))
        self.temperature = temperature
        self.top_k = top_k
        self.transitions = {m: defaultdict(Counter) for m in range(1, self.max_order + 1)}
        self.unigrams = Counter()
        self.starts = []
        self.vocab = set()
        self.lambdas = lambdas or self._default_lambdas(self.max_order)

    def _default_lambdas(self, order):
        floor_weight = 0.02
        remaining = 1.0 - floor_weight
        raw = [2 ** m for m in range(1, order + 1)]
        total = sum(raw)
        weights = {m: remaining * (raw[m - 1] / total) for m in range(1, order + 1)}
        weights[0] = floor_weight
        return weights

    def _tokenize_sentences(self, text):
        raw_sentences = re.split(r'[.!?]+', text)
        tokenized = []
        for s in raw_sentences:
            words = [w.strip() for w in s.strip().split() if w.strip()]
            if words:
                tokenized.append(words + ["<END>"])
        return tokenized

    def train(self, text):
        self.transitions = {m: defaultdict(Counter) for m in range(1, self.max_order + 1)}
        self.unigrams.clear()
        self.starts.clear()
        self.vocab.clear()
        self.lambdas = self._default_lambdas(self.max_order)

        sentences = self._tokenize_sentences(text)
        for tokens in sentences:
            if len(tokens) > self.max_order:
                self.starts.append(tuple(tokens[:self.max_order]))

            for i, token in enumerate(tokens):
                self.unigrams[token] += 1
                self.vocab.add(token)
                for m in range(1, self.max_order + 1):
                    if i >= m:
                        context = tuple(tokens[i - m:i])
                        self.transitions[m][context][token] += 1

    def get_interpolated_distribution(self, context_tokens):
        vocab_size = max(1, len(self.vocab))
        uniform_prob = self.lambdas[0] / vocab_size
        total_unigrams = max(1, sum(self.unigrams.values()))

        candidates = set(w for w, _ in self.unigrams.most_common(self.top_k * 2))
        for m in range(1, self.max_order + 1):
            if len(context_tokens) >= m:
                sub_ctx = tuple(context_tokens[-m:])
                candidates.update(self.transitions[m].get(sub_ctx, {}).keys())

        dist = {}
        for word in candidates:
            prob = uniform_prob
            for m in range(1, self.max_order + 1):
                lam = self.lambdas[m]
                if len(context_tokens) >= m:
                    sub_ctx = tuple(context_tokens[-m:])
                    ctx_counts = self.transitions[m].get(sub_ctx)
                    if ctx_counts:
                        ctx_total = sum(ctx_counts.values())
                        prob += lam * (ctx_counts[word] / ctx_total)
                        continue
                prob += lam * (self.unigrams[word] / total_unigrams)
            dist[word] = prob

        norm = sum(dist.values())
        return {w: p / norm for w, p in dist.items()}

    def token_probability(self, word, context_tokens):
        vocab_size = max(1, len(self.vocab) + 1)
        prob = self.lambdas[0] / vocab_size
        total_unigrams = max(1, sum(self.unigrams.values()))

        for m in range(1, self.max_order + 1):
            lam = self.lambdas[m]
            if len(context_tokens) >= m:
                sub_ctx = tuple(context_tokens[-m:])
                ctx_counts = self.transitions[m].get(sub_ctx)
                if ctx_counts:
                    ctx_total = sum(ctx_counts.values())
                    prob += lam * (ctx_counts.get(word, 0) / ctx_total)
                    continue
            prob += lam * (self.unigrams.get(word, 0) / total_unigrams)

        return max(prob, 1e-12)

    def evaluate_perplexity(self, test_text):
        sentences = self._tokenize_sentences(test_text)
        total_log2_prob = 0.0
        token_count = 0

        for tokens in sentences:
            for i, target_word in enumerate(tokens):
                context = tokens[max(0, i - self.max_order):i]
                p = self.token_probability(target_word, context)
                total_log2_prob += math.log2(p)
                token_count += 1

        if token_count == 0:
            return {"perplexity": float("inf"), "cross_entropy": float("inf"), "tokens": 0}

        cross_entropy = -total_log2_prob / token_count
        perplexity = math.pow(2.0, cross_entropy)
        return {
            "perplexity": round(perplexity, 2),
            "cross_entropy": round(cross_entropy, 3),
            "tokens": token_count,
        }

    def generate(self, seed="", max_words=40):
        if not self.vocab:
            return "Model untrained. Provide a training corpus first.", 0.0

        seed_words = [w.strip() for w in seed.strip().split() if w.strip()]
        if seed_words:
            output = list(seed_words)
        elif self.starts:
            output = list(random.choice(self.starts))
        else:
            output = [random.choice(list(self.vocab - {"<END>"}))]

        entropies = []
        temp = max(0.1, min(self.temperature, 2.5))

        for _ in range(max_words):
            context = output[-self.max_order:]
            dist = self.get_interpolated_distribution(context)
            top_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:self.top_k]
            words, base_probs = zip(*top_items)
            scaled = [math.pow(p, 1.0 / temp) for p in base_probs]
            total = sum(scaled)
            probs = [s / total for s in scaled]

            step_entropy = -sum(p * math.log2(p) for p in probs if p > 0)
            entropies.append(step_entropy)

            next_word = random.choices(words, weights=probs, k=1)[0]
            if next_word == "<END>":
                break
            output.append(next_word)

        avg_entropy = round(sum(entropies) / len(entropies), 3) if entropies else 0.0
        sentence = " ".join(output)
        if not sentence.endswith("."):
            sentence += "."
        return sentence, avg_entropy

    def stats(self):
        branching = sum(1 for v in self.transitions[self.max_order].values() if len(v) > 1)
        return {
            "order": self.max_order,
            "unique_states": len(self.transitions[self.max_order]),
            "branching_states": branching,
            "total_transitions": sum(sum(v.values()) for v in self.transitions[self.max_order].values()),
        }
