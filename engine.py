import math
import random
import re
from collections import Counter, defaultdict
from bpe import BPETokenizer


class InterpolatedMarkovEngine:
    def __init__(self, max_order=3, temperature=1.0, top_k=8, bpe_merges=120):
        self.max_order = max(1, min(max_order, 5))
        self.temperature = temperature
        self.top_k = top_k
        self.tokenizer = BPETokenizer(num_merges=bpe_merges)
        self.transitions = {m: defaultdict(Counter) for m in range(1, self.max_order + 1)}
        self.unigrams = Counter()
        self.starts = []
        self.lambdas = self._default_lambdas(self.max_order)

    def _default_lambdas(self, order):
        floor_weight = 0.02
        remaining = 1.0 - floor_weight
        raw = [2 ** m for m in range(1, order + 1)]
        total = sum(raw)
        weights = {m: remaining * (raw[m - 1] / total) for m in range(1, order + 1)}
        weights[0] = floor_weight
        return weights

    def _tokenize_sentences(self, text):
        raw_sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        tokenized = []
        for s in raw_sentences:
            s = s.strip()
            if not s:
                continue
            subwords = self.tokenizer.encode(s)
            if subwords:
                tokenized.append(subwords + ["<END>"])
        return tokenized

    def train(self, text, bpe_merges=None):
        self.tokenizer.train(text, num_merges=bpe_merges)
        self.transitions = {m: defaultdict(Counter) for m in range(1, self.max_order + 1)}
        self.unigrams.clear()
        self.starts.clear()
        self.lambdas = self._default_lambdas(self.max_order)

        sentences = self._tokenize_sentences(text)
        for tokens in sentences:
            if len(tokens) > self.max_order:
                self.starts.append(tuple(tokens[:self.max_order]))

            for i, token in enumerate(tokens):
                self.unigrams[token] += 1
                for m in range(1, self.max_order + 1):
                    if i >= m:
                        context = tuple(tokens[i - m:i])
                        self.transitions[m][context][token] += 1

    def load_from_snapshot(self, snap):
        self.max_order = snap["max_order"]
        self.tokenizer = BPETokenizer.from_dict(snap["bpe"])
        self.unigrams = snap["unigrams"]
        self.starts = snap["starts"]
        self.transitions = snap["transitions"]
        self.lambdas = self._default_lambdas(self.max_order)

    def get_interpolated_distribution(self, context_tokens):
        vocab_size = max(1, len(self.tokenizer.vocab) + 1)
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
        vocab_size = max(1, len(self.tokenizer.vocab) + 1)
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

    def stream_generate(self, seed="", max_tokens=55):
        """
        Generator yielding step-by-step telemetry dicts for SSE streaming and live graph rendering.
        """
        if not self.unigrams:
            yield {"done": True, "text": "Model untrained.", "entropy": 0.0}
            return

        seed_tokens = self.tokenizer.encode(seed.strip()) if seed.strip() else []
        if seed_tokens:
            output = list(seed_tokens)
        elif self.starts:
            output = list(random.choice(self.starts))
        else:
            output = [random.choice([t for t in self.unigrams if t != "<END>"])]

        yield {
            "done": False,
            "step": 0,
            "token": self.tokenizer.decode(output),
            "raw_token": "".join(output),
            "text": self.tokenizer.decode(output),
            "entropy": 0.0,
            "context": [t.replace("Ġ", " ") for t in output[-self.max_order:]],
            "candidates": [],
        }

        entropies = []
        temp = max(0.1, min(self.temperature, 2.5))

        for step in range(1, max_tokens + 1):
            context = output[-self.max_order:]
            dist = self.get_interpolated_distribution(context)

            top_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:self.top_k]
            words, base_probs = zip(*top_items)
            scaled = [math.pow(p, 1.0 / temp) for p in base_probs]
            total = sum(scaled)
            probs = [s / total for s in scaled]

            step_entropy = -sum(p * math.log2(p) for p in probs if p > 0)
            entropies.append(step_entropy)

            next_tok = random.choices(words, weights=probs, k=1)[0]
            candidates_payload = [
                {
                    "token": w.replace("Ġ", "·") if w != "<END>" else "<END>",
                    "prob": round(p, 4),
                    "chosen": (w == next_tok),
                }
                for w, p in list(zip(words, probs))[:6]
            ]

            if next_tok == "<END>":
                avg_h = round(sum(entropies) / len(entropies), 3) if entropies else 0.0
                yield {
                    "done": True,
                    "step": step,
                    "token": "",
                    "raw_token": "<END>",
                    "text": self.tokenizer.decode(output),
                    "entropy": round(step_entropy, 3),
                    "avg_entropy": avg_h,
                    "context": [t.replace("Ġ", "·") for t in context],
                    "candidates": candidates_payload,
                }
                return

            output.append(next_tok)
            avg_h = round(sum(entropies) / len(entropies), 3)
            yield {
                "done": False,
                "step": step,
                "token": next_tok.replace("Ġ", " "),
                "raw_token": next_tok,
                "text": self.tokenizer.decode(output),
                "entropy": round(step_entropy, 3),
                "avg_entropy": avg_h,
                "context": [t.replace("Ġ", "·") for t in context],
                "candidates": candidates_payload,
            }

        avg_h = round(sum(entropies) / len(entropies), 3) if entropies else 0.0
        yield {
            "done": True,
            "step": max_tokens,
            "token": "",
            "raw_token": "<MAX>",
            "text": self.tokenizer.decode(output),
            "entropy": avg_h,
            "avg_entropy": avg_h,
            "context": [t.replace("Ġ", "·") for t in output[-self.max_order:]],
            "candidates": [],
        }

    def stats(self):
        branching = sum(1 for v in self.transitions[self.max_order].values() if len(v) > 1)
        return {
            "order": self.max_order,
            "bpe_vocab": len(self.tokenizer.vocab),
            "bpe_merges": len(self.tokenizer.merges),
            "unique_states": len(self.transitions[self.max_order]),
            "branching_states": branching,
        }

    def score_lines(self, text, z_threshold=1.5):
        """
        Score each non-empty line independently by perplexity and flag statistical
        outliers exceeding mean + z_threshold * std_dev.
        """
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return {"mean_pp": 0.0, "std_pp": 0.0, "threshold_pp": 0.0, "results": []}

        scored = []
        for idx, line in enumerate(lines, start=1):
            metrics = self.evaluate_perplexity(line)
            scored.append({
                "line_num": idx,
                "text": line,
                "perplexity": metrics["perplexity"],
                "cross_entropy": metrics["cross_entropy"],
                "tokens": metrics["tokens"],
            })

        pps = [item["perplexity"] for item in scored if math.isfinite(item["perplexity"])]
        mean_pp = sum(pps) / len(pps) if pps else 0.0
        variance = sum((x - mean_pp) ** 2 for x in pps) / len(pps) if pps else 0.0
        std_pp = math.sqrt(variance)
        threshold_pp = mean_pp + z_threshold * std_pp

        for item in scored:
            pp = item["perplexity"]
            z_score = ((pp - mean_pp) / std_pp) if std_pp > 1e-9 else 0.0
            item["z_score"] = round(z_score, 2)
            item["is_anomaly"] = bool(pp > threshold_pp and pp > mean_pp * 1.25)

        return {
            "mean_pp": round(mean_pp, 2),
            "std_pp": round(std_pp, 2),
            "threshold_pp": round(threshold_pp, 2),
            "results": scored,
        }

    def generate(self, seed="", max_words=40):
        final_text = ""
        avg_entropy = 0.0
        for frame in self.stream_generate(seed=seed, max_tokens=max_words):
            final_text = frame.get("text", final_text)
            avg_entropy = frame.get("avg_entropy", frame.get("entropy", avg_entropy))
        return final_text, avg_entropy
