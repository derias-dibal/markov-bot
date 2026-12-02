import json
import math
import random
import re
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

DATASETS = {
    "math_cs": """
Mathematics is the music of reason and the foundation of rigorous thought.
Computer science is no more about computers than astronomy is about telescopes.
In mathematics you do not understand things, you just get used to them through proof and abstraction.
Simplicity is prerequisite for reliability, and premature optimization is the root of all evil in software engineering.
Probability is the very guide of life, governing uncertainty across every stochastic process.
Every algorithm is a finite sequence of rigorous instructions designed to transform input states into deterministic outputs.
Data structures and algorithms are the backbone of scalable distributed systems and high-frequency engines.
A good proof makes us wiser, whereas a clever hack merely postpones technical debt.
Linear algebra is the mathematics of data, mapping high-dimensional vector spaces into interpretable projections.
Information theory quantifies surprise through Shannon entropy and bounds the limits of lossless compression.
""",
    "quant_finance": """
Risk comes from not knowing what you are doing when pricing derivatives under stochastic volatility.
In quantitative finance, arbitrage opportunities vanish as fast as latency allows execution engines to clear the order book.
Brownian motion models continuous-time random walks, forming the backbone of Black-Scholes option pricing.
Mean reversion strategies bet that extreme price deviations eventually decay back toward historical equilibrium.
Portfolio optimization balances expected return against covariance risk along the efficient frontier.
Market microstructure reveals how bid-ask spreads, liquidity depth, and order flow drive short-term price discovery.
Fat tails and volatility clustering prove that asset returns rarely follow a clean Gaussian distribution.
Backtesting without accounting for slippage and transaction costs creates an illusion of alpha.
""",
    "ai_systems": """
Neural networks approximate complex nonlinear functions by composing differentiable matrix transformations.
Gradient descent navigates high-dimensional loss landscapes using local first-order curvature estimates.
Attention mechanisms allow sequence models to dynamically weight contextual dependencies across arbitrary distances.
Reinforcement learning balances exploration of unknown states against exploitation of known reward trajectories.
Overfitting occurs when a model memorizes training noise rather than learning generalizable representations.
Distributed training partitions massive tensor graphs across parallel compute nodes using asynchronous gradient synchronization.
"""
}

class StochasticLanguageEngine:
    def __init__(self, order=2, temperature=1.0, top_k=5):
        self.order = order
        self.temperature = temperature
        self.top_k = top_k
        self.transitions = defaultdict(Counter)
        self.starts = []

    def train(self, text):
        self.transitions.clear()
        self.starts.clear()
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip().split()) > self.order]
        for sentence in sentences:
            words = sentence.split()
            self.starts.append(tuple(words[:self.order]))
            for i in range(len(words) - self.order):
                state = tuple(words[i:i + self.order])
                next_word = words[i + self.order]
                self.transitions[state][next_word] += 1
            end_state = tuple(words[-self.order:])
            self.transitions[end_state]["<END>"] += 1

    def _sample_next(self, counter):
        items = counter.most_common(self.top_k)
        words, counts = zip(*items)
        # Apply temperature scaling to log-counts: P(w_i) proportional to count_i^(1/T)
        temp = max(0.1, min(self.temperature, 2.5))
        weights = [math.pow(c, 1.0 / temp) for c in counts]
        total = sum(weights)
        probs = [w / total for w in weights]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        chosen = random.choices(words, weights=probs, k=1)[0]
        return chosen, entropy

    def generate(self, seed="", max_words=40):
        if not self.starts:
            return "Corpus too short for selected order. Add more text!", 0.0

        seed_words = seed.strip().split()
        current = None
        if len(seed_words) >= self.order:
            candidate = tuple(seed_words[-self.order:])
            if candidate in self.transitions:
                current = candidate
        elif len(seed_words) > 0:
            matches = [s for s in self.starts if s[0].lower() == seed_words[0].lower()]
            if matches:
                current = random.choice(matches)

        if current is None:
            current = random.choice(self.starts)

        output = list(current)
        entropies = []

        for _ in range(max_words - self.order):
            counter = self.transitions.get(current)
            if not counter:
                break
            next_word, step_entropy = self._sample_next(counter)
            entropies.append(step_entropy)
            if next_word == "<END>":
                break
            output.append(next_word)
            current = tuple(output[-self.order:])

        avg_entropy = round(sum(entropies) / len(entropies), 3) if entropies else 0.0
        text = " ".join(output)
        if not text.endswith("."):
            text += "."
        return text, avg_entropy

    def stats(self):
        branching = sum(1 for v in self.transitions.values() if len(v) > 1)
        return {
            "order": self.order,
            "unique_states": len(self.transitions),
            "branching_states": branching,
            "total_transitions": sum(sum(v.values()) for v in self.transitions.values())
        }

engine = StochasticLanguageEngine()
engine.train(DATASETS["math_cs"])

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>MarkovBot — Stochastic Language Engine</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 780px; margin: 36px auto; padding: 0 20px; background: #0f172a; color: #f8fafc; }
    h1 { color: #38bdf8; margin-bottom: 4px; }
    p.sub { color: #94a3b8; margin-top: 0; }
    textarea { width: 100%; height: 150px; background: #1e293b; color: #f8fafc; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 14px; box-sizing: border-box; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 14px 0; }
    .control { background: #1e293b; padding: 10px 12px; border-radius: 8px; border: 1px solid #334155; font-size: 13px; }
    .control label { display: block; color: #94a3b8; margin-bottom: 6px; font-weight: 600; }
    select, input[type="text"], input[type="range"] { width: 100%; background: #0f172a; color: #f8fafc; border: 1px solid #334155; padding: 6px; border-radius: 5px; box-sizing: border-box; }
    button { background: #38bdf8; color: #0f172a; border: none; padding: 12px 20px; border-radius: 8px; font-weight: 700; cursor: pointer; font-size: 15px; width: 100%; }
    button:hover { background: #7dd3fc; }
    .output { background: #1e293b; border-left: 4px solid #38bdf8; padding: 18px; border-radius: 8px; margin-top: 20px; font-size: 17px; line-height: 1.6; }
    .meta { font-size: 12px; color: #94a3b8; margin-top: 10px; font-family: monospace; }
  </style>
</head>
<body>
  <h1>MarkovBot v2</h1>
  <p class="sub">Temperature-Scaled N-Gram & Entropy Language Engine</p>

  <div class="grid">
    <div class="control">
      <label>Preset Dataset</label>
      <select id="preset" onchange="loadPreset()">
        <option value="math_cs">Math & Computer Science</option>
        <option value="quant_finance">Quantitative Finance</option>
        <option value="ai_systems">AI & Neural Systems</option>
        <option value="all">Combined Corpus (All)</option>
      </select>
    </div>
    <div class="control">
      <label>Markov Order (k)</label>
      <select id="order">
        <option value="1">1 (High Chaos)</option>
        <option value="2" selected>2 (Balanced)</option>
        <option value="3">3 (Structured)</option>
      </select>
    </div>
    <div class="control">
      <label>Temperature (&tau;): <span id="tempVal">1.0</span></label>
      <input type="range" id="temp" min="0.2" max="2.0" step="0.1" value="1.0" oninput="document.getElementById('tempVal').innerText=this.value">
    </div>
    <div class="control">
      <label>Top-K Filter</label>
      <select id="topk">
        <option value="2">Top-2</option>
        <option value="5" selected>Top-5</option>
        <option value="10">Top-10</option>
      </select>
    </div>
  </div>

  <textarea id="corpus">""" + DATASETS["math_cs"].strip() + """</textarea>

  <div class="grid">
    <div class="control" style="grid-column: span 2;">
      <label>Seed Prompt (Optional starting word/phrase)</label>
      <input type="text" id="seed" placeholder="e.g., Probability, Linear, Risk, Neural...">
    </div>
    <div class="control" style="display:flex; align-items:flex-end;">
      <button onclick="generate()">Train & Generate</button>
    </div>
  </div>

  <div class="output" id="result">Select a dataset or tweak Temperature (&tau;) and Order (k), then click Train & Generate.</div>
  <div class="meta" id="stats"></div>

  <script>
    const PRESETS = """ + json.dumps(DATASETS) + """;
    function loadPreset() {
      const val = document.getElementById('preset').value;
      if (val === 'all') {
        document.getElementById('corpus').value = Object.values(PRESETS).join('\\n').trim();
      } else {
        document.getElementById('corpus').value = PRESETS[val].trim();
      }
    }
    async function generate() {
      const payload = new URLSearchParams({
        corpus: document.getElementById('corpus').value,
        order: document.getElementById('order').value,
        temp: document.getElementById('temp').value,
        topk: document.getElementById('topk').value,
        seed: document.getElementById('seed').value
      });
      const res = await fetch('/api/generate', {
        method: 'POST',
        headers: {'Content-Type': 'application/x-www-form-urlencoded'},
        body: payload
      });
      const data = await res.json();
      document.getElementById('result').innerText = data.text;
      document.getElementById('stats').innerText =
        `States |S| = ${data.stats.unique_states} | Branching Nodes = ${data.stats.branching_states} | Avg Shannon Entropy H = ${data.entropy} bits`;
    }
  </script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path == "/api/generate":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            params = parse_qs(body)
            corpus = params.get("corpus", [DATASETS["math_cs"]])[0]
            order = int(params.get("order", [2])[0])
            temp = float(params.get("temp", [1.0])[0])
            topk = int(params.get("topk", [5])[0])
            seed = params.get("seed", [""])[0]

            engine.order = max(1, min(order, 4))
            engine.temperature = temp
            engine.top_k = topk
            engine.train(corpus)
            text, entropy = engine.generate(seed=seed)

            payload = json.dumps({"text": text, "entropy": entropy, "stats": engine.stats()})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload.encode("utf-8"))

if __name__ == "__main__":
    server = HTTPServer(("0.0.0.0", 8080), Handler)
    print("MarkovBot v2 running on http://0.0.0.0:8080")
    server.serve_forever()
