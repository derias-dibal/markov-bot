import re
from collections import Counter


class BPETokenizer:
    """
    Pure-Python Byte-Pair Encoding (BPE) subword tokenizer.
    Uses 'Ġ' to mark word-initial boundaries for lossless decoding.
    """

    def __init__(self, num_merges=120):
        self.num_merges = num_merges
        self.merges = []          # Ordered list of (tok_a, tok_b) tuples
        self.merge_ranks = {}     # {(tok_a, tok_b): rank}
        self.vocab = set()

    def _pretokenize(self, text):
        # Split into words/punctuation while preserving leading-space markers
        chunks = re.findall(r'\s*\S+', text)
        words = []
        for idx, chunk in enumerate(chunks):
            cleaned = chunk.lstrip()
            prefix = "Ġ" if (idx > 0 or chunk.startswith(" ")) else ""
            chars = list(prefix + cleaned)
            if chars:
                words.append(tuple(chars))
        return words

    def train(self, text, num_merges=None):
        if num_merges is not None:
            self.num_merges = num_merges
        self.merges.clear()
        self.merge_ranks.clear()
        self.vocab.clear()

        word_freqs = Counter(self._pretokenize(text))
        for word in word_freqs:
            self.vocab.update(word)

        for rank in range(self.num_merges):
            pair_counts = Counter()
            for word, freq in word_freqs.items():
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

            if not pair_counts:
                break

            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            merged_token = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            self.merge_ranks[best_pair] = rank
            self.vocab.add(merged_token)

            # Apply merge across corpus word types
            new_word_freqs = {}
            a, b = best_pair
            for word, freq in word_freqs.items():
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(merged_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word_freqs[tuple(new_word)] = freq
            word_freqs = new_word_freqs

    def _encode_word(self, word_tuple):
        tokens = list(word_tuple)
        while len(tokens) > 1:
            pairs = [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]
            ranked = [(self.merge_ranks[p], p) for p in pairs if p in self.merge_ranks]
            if not ranked:
                break
            _, best_pair = min(ranked)
            a, b = best_pair
            merged = a + b
            new_tokens = []
            i = 0
            while i < len(tokens):
                if i < len(tokens) - 1 and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        return tokens

    def encode(self, text):
        tokens = []
        for word_tuple in self._pretokenize(text):
            tokens.extend(self._encode_word(word_tuple))
        return tokens

    def decode(self, tokens):
        raw = "".join(t for t in tokens if t != "<END>")
        return raw.replace("Ġ", " ").strip()

    def to_dict(self):
        return {
            "num_merges": self.num_merges,
            "merges": [list(p) for p in self.merges],
            "vocab": sorted(self.vocab),
        }

    @classmethod
    def from_dict(cls, data):
        tok = cls(num_merges=data.get("num_merges", 120))
        tok.merges = [tuple(p) for p in data.get("merges", [])]
        tok.merge_ranks = {pair: idx for idx, pair in enumerate(tok.merges)}
        tok.vocab = set(data.get("vocab", []))
        return tok
