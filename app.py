import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from engine import InterpolatedMarkovEngine
from store import TransitionStore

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

DEFAULT_EVAL = "Probability is the foundation of rigorous thought and Shannon entropy."

store = TransitionStore("markov_models.db")
engine = InterpolatedMarkovEngine(max_order=3, temperature=0.9, top_k=8, bpe_merges=120)

existing = store.load_model("math_cs_default")
if existing:
    engine.load_from_snapshot(existing)
else:
    engine.train(DATASETS["math_cs"], bpe_merges=120)
    store.save_model("math_cs_default", engine)

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>MarkovBot v3.1 — File Ingestion, BPE & Live Telemetry</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 980px; margin: 28px auto; padding: 0 20px; background: #0f172a; color: #f8fafc; }
    h1 { color: #38bdf8; margin-bottom: 4px; }
    p.sub { color: #94a3b8; margin-top: 0; }
    .layout { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 18px; margin-top: 16px; }
    @media (max-width: 820px) { .layout { grid-template-columns: 1fr; } }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .sec-row { display: flex; justify-content: space-between; align-items: center; margin: 12px 0 6px; }
    label.sec { color: #cbd5e1; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }
    .file-btn { background: #0f172a; color: #38bdf8; border: 1px dashed #38bdf8; padding: 4px 10px; border-radius: 5px; font-size: 11px; font-weight: 600; cursor: pointer; }
    .file-btn:hover { background: #0c4a6e; }
    input[type="file"] { display: none; }
    textarea { width: 100%; height: 115px; background: #0f172a; color: #f8fafc; border: 1px solid #334155; border-radius: 6px; padding: 10px; font-size: 13px; box-sizing: border-box; }
    textarea.eval { height: 54px; }
    .grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin: 10px 0; }
    .control label { display: block; color: #94a3b8; font-size: 12px; margin-bottom: 4px; font-weight: 600; }
    select, input[type="text"], input[type="range"], input[type="number"] { width: 100%; background: #0f172a; color: #f8fafc; border: 1px solid #334155; padding: 6px 8px; border-radius: 5px; box-sizing: border-box; font-size: 13px; }
    .btn-row { display: flex; gap: 10px; margin-top: 12px; }
    button { background: #38bdf8; color: #0f172a; border: none; padding: 10px 14px; border-radius: 6px; font-weight: 700; cursor: pointer; font-size: 14px; flex: 1; }
    button.secondary { background: #334155; color: #f8fafc; }
    button:hover { opacity: 0.92; }
    .stream-box { background: #0f172a; border-left: 4px solid #38bdf8; padding: 14px; border-radius: 6px; min-height: 76px; font-size: 16px; line-height: 1.6; margin-top: 12px; }
    .cursor { display: inline-block; width: 8px; height: 16px; background: #38bdf8; animation: blink 0.8s infinite; vertical-align: middle; margin-left: 2px; }
    @keyframes blink { 50% { opacity: 0; } }
    .meta { font-size: 12px; color: #94a3b8; margin-top: 10px; font-family: monospace; line-height: 1.5; }
    svg { width: 100%; height: 320px; background: #0f172a; border-radius: 8px; border: 1px solid #334155; }
    .bar-bg { background: #0f172a; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 6px; }
    .bar-fill { background: linear-gradient(90deg, #38bdf8, #a855f7); height: 100%; width: 0%; transition: width 0.15s ease; }
  </style>
</head>
<body>
  <h1>MarkovBot v3.1</h1>
  <p class="sub">Local File Ingestion (.txt/.log) · BPE Subwords · Persistent SQLite · Live SSE Graph</p>

  <div class="layout">
    <div class="card">
      <div class="grid">
        <div class="control">
          <label>Preset Corpus</label>
          <select id="preset" onchange="loadPreset()">
            <option value="math_cs">Math & Computer Science</option>
            <option value="quant_finance">Quantitative Finance</option>
            <option value="ai_systems">AI & Neural Systems</option>
            <option value="all">Combined Corpus (All)</option>
          </select>
        </div>
        <div class="control">
          <label>SQLite Checkpoint Name</label>
          <input type="text" id="modelName" value="math_cs_default">
        </div>
        <div class="control">
          <label>Max Order (k)</label>
          <select id="order">
            <option value="2">2 (Bigram Backoff)</option>
            <option value="3" selected>3 (Trigram Backoff)</option>
            <option value="4">4 (4-Gram Backoff)</option>
          </select>
        </div>
        <div class="control">
          <label>BPE Subword Merges</label>
          <input type="number" id="merges" value="120" min="20" max="500">
        </div>
        <div class="control">
          <label>Temperature (&tau;): <span id="tempVal">0.9</span></label>
          <input type="range" id="temp" min="0.2" max="2.0" step="0.1" value="0.9" oninput="document.getElementById('tempVal').innerText=this.value">
        </div>
        <div class="control">
          <label>Top-K Candidates</label>
          <select id="topk">
            <option value="4">Top-4</option>
            <option value="8" selected>Top-8</option>
            <option value="12">Top-12</option>
          </select>
        </div>
      </div>

      <div class="sec-row">
        <label class="sec">Training Corpus</label>
        <label class="file-btn" for="trainFile">+ Upload .txt / .log File</label>
        <input type="file" id="trainFile" accept=".txt,.log,.md,.csv,.json" onchange="handleFileUpload(this, 'corpus', true)">
      </div>
      <textarea id="corpus">""" + DATASETS["math_cs"].strip() + """</textarea>

      <div class="sec-row">
        <label class="sec">Held-Out Validation Text (Perplexity)</label>
        <label class="file-btn" for="evalFile">+ Upload Validation File</label>
        <input type="file" id="evalFile" accept=".txt,.log,.md,.csv,.json" onchange="handleFileUpload(this, 'evalCorpus', false)">
      </div>
      <textarea id="evalCorpus" class="eval">""" + DEFAULT_EVAL + """</textarea>

      <div class="btn-row">
        <button class="secondary" onclick="trainAndSave()">1. Train & Save to SQLite</button>
        <button class="secondary" onclick="loadCheckpoint()">Load SQLite Model</button>
      </div>

      <div class="sec-row">
        <label class="sec">Seed Prompt</label>
      </div>
      <input type="text" id="seed" placeholder="e.g., Probability, GET /api/v1/, Risk...">

      <div class="btn-row">
        <button onclick="startStream()">2. Stream Generation (SSE)</button>
      </div>

      <div class="stream-box" id="streamOut">Upload a .txt/.log file or use a preset, save to SQLite, then click Stream Generation.</div>
      <div class="meta" id="statsMeta"></div>
    </div>

    <div class="card">
      <label class="sec" style="display:block; margin-bottom:10px;">Live Transition Probability Graph</label>
      <svg id="graphSvg" viewBox="0 0 420 320">
        <text x="210" y="160" fill="#64748b" font-size="13" text-anchor="middle">Start SSE stream to visualize P(next | context)</text>
      </svg>
      <div class="meta" id="stepEntropy">Step Shannon Entropy H: 0.000 bits</div>
      <div class="bar-bg"><div class="bar-fill" id="entropyBar"></div></div>
      <div class="meta" id="sqliteList" style="margin-top:14px;"></div>
    </div>
  </div>

  <script>
    const PRESETS = """ + json.dumps(DATASETS) + """;
    let activeSource = null;

    function loadPreset() {
      const val = document.getElementById('preset').value;
      document.getElementById('corpus').value = (val === 'all')
        ? Object.values(PRESETS).join('\\n').trim()
        : PRESETS[val].trim();
      document.getElementById('modelName').value = val + "_bpe";
    }

    function handleFileUpload(input, targetTextareaId, updateModelName) {
      const file = input.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (e) => {
        const content = e.target.result;
        document.getElementById(targetTextareaId).value = content;
        if (updateModelName) {
          const cleanName = file.name.replace(/\.[^/.]+$/, "").replace(/[^a-zA-Z0-9_-]/g, "_").toLowerCase();
          document.getElementById('modelName').value = cleanName || "uploaded_corpus";
        }
        const sizeKB = (file.size / 1024).toFixed(1);
        document.getElementById('statsMeta').innerText =
          `Loaded file "${file.name}" (${sizeKB} KB) into ${targetTextareaId}. Click "1. Train & Save to SQLite" to compile.`;
      };
      reader.readAsText(file);
    }

    async function trainAndSave() {
      const btn = event.target;
      const origLabel = btn.innerText;
      btn.innerText = "Training BPE & Indexing...";
      btn.disabled = true;

      try {
        const payload = {
          name: document.getElementById('modelName').value,
          corpus: document.getElementById('corpus').value,
          eval_corpus: document.getElementById('evalCorpus').value,
          order: parseInt(document.getElementById('order').value, 10),
          merges: parseInt(document.getElementById('merges').value, 10)
        };
        const res = await fetch('/api/train', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        document.getElementById('statsMeta').innerText =
          `Saved [${data.name}] (${data.train_ms} ms) | BPE Vocab = ${data.stats.bpe_vocab} | States |S| = ${data.stats.unique_states} | Perplexity PP = ${data.eval.perplexity}`;
        renderSavedModels(data.saved_models);
      } finally {
        btn.innerText = origLabel;
        btn.disabled = false;
      }
    }

    async function loadCheckpoint() {
      const name = document.getElementById('modelName').value;
      const res = await fetch('/api/load?name=' + encodeURIComponent(name));
      const data = await res.json();
      if (data.error) {
        document.getElementById('statsMeta').innerText = data.error;
        return;
      }
      document.getElementById('statsMeta').innerText =
        `Loaded [${data.name}] from SQLite | BPE Vocab = ${data.stats.bpe_vocab} | States |S| = ${data.stats.unique_states}`;
      renderSavedModels(data.saved_models);
    }

    function renderSavedModels(models) {
      if (!models) return;
      const names = models.map(m => `${m.name} (k=${m.max_order})`).join(', ');
      document.getElementById('sqliteList').innerText = `Persisted SQLite Checkpoints: ${names}`;
    }

    function renderGraph(contextTokens, candidates) {
      const svg = document.getElementById('graphSvg');
      if (!candidates || candidates.length === 0) return;

      const ctxLabel = contextTokens.join(' ');
      let html = '';

      html += `<rect x="14" y="132" width="128" height="56" rx="8" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>`;
      html += `<text x="78" y="156" fill="#94a3b8" font-size="10" text-anchor="middle">CONTEXT STATE</text>`;
      html += `<text x="78" y="174" fill="#f8fafc" font-size="12" font-weight="bold" text-anchor="middle">${escapeHtml(ctxLabel.slice(-16))}</text>`;

      const spacing = 280 / candidates.length;
      candidates.forEach((cand, idx) => {
        const y = 26 + idx * spacing + spacing / 2;
        const strokeColor = cand.chosen ? '#38bdf8' : '#475569';
        const strokeWidth = Math.max(1.5, cand.prob * 8);
        const boxFill = cand.chosen ? '#0c4a6e' : '#1e293b';

        html += `<path d="M 142 160 C 200 160, 210 ${y}, 266 ${y}" fill="none" stroke="${strokeColor}" stroke-width="${strokeWidth}"/>`;
        html += `<text x="206" y="${y - 5}" fill="${cand.chosen ? '#7dd3fc' : '#94a3b8'}" font-size="11" font-family="monospace" text-anchor="middle">${(cand.prob * 100).toFixed(1)}%</text>`;
        html += `<rect x="266" y="${y - 16}" width="140" height="32" rx="6" fill="${boxFill}" stroke="${strokeColor}" stroke-width="1.5"/>`;
        html += `<text x="336" y="${y + 4}" fill="#f8fafc" font-size="12" font-weight="${cand.chosen ? 'bold' : 'normal'}" text-anchor="middle">${escapeHtml(cand.token)}</text>`;
      });

      svg.innerHTML = html;
    }

    function escapeHtml(s) {
      return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }

    function startStream() {
      if (activeSource) activeSource.close();
      const params = new URLSearchParams({
        seed: document.getElementById('seed').value,
        temp: document.getElementById('temp').value,
        topk: document.getElementById('topk').value
      });

      const outBox = document.getElementById('streamOut');
      outBox.innerHTML = '<span class="cursor"></span>';

      activeSource = new EventSource('/api/stream?' + params.toString());
      activeSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        outBox.innerHTML = escapeHtml(data.text) + (data.done ? '' : '<span class="cursor"></span>');

        if (data.candidates && data.candidates.length > 0) {
          renderGraph(data.context, data.candidates);
        }
        document.getElementById('stepEntropy').innerText =
          `Step Entropy H = ${data.entropy.toFixed(3)} bits` + (data.avg_entropy ? ` | Avg H = ${data.avg_entropy} bits` : '');
        document.getElementById('entropyBar').style.width = Math.min(100, (data.entropy / 3.0) * 100) + '%';

        if (data.done) {
          activeSource.close();
        }
      };
      activeSource.onerror = () => {
        if (activeSource) activeSource.close();
      };
    }
  </script>
</body>
</html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_json(self, payload, status=200):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        elif parsed.path == "/api/load":
            qs = parse_qs(parsed.query)
            name = qs.get("name", ["math_cs_default"])[0]
            snap = store.load_model(name)
            if not snap:
                self._send_json({"error": f"Checkpoint '{name}' not found in SQLite."}, status=404)
                return
            engine.load_from_snapshot(snap)
            self._send_json({
                "name": name,
                "stats": engine.stats(),
                "saved_models": store.list_models()
            })

        elif parsed.path == "/api/stream":
            qs = parse_qs(parsed.query)
            seed = qs.get("seed", [""])[0]
            engine.temperature = float(qs.get("temp", [0.9])[0])
            engine.top_k = int(qs.get("topk", [8])[0])

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()

            try:
                for frame in engine.stream_generate(seed=seed, max_tokens=55):
                    msg = f"data: {json.dumps(frame)}\n\n".encode("utf-8")
                    self.wfile.write(msg)
                    self.wfile.flush()
                    time.sleep(0.09)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_POST(self):
        if self.path == "/api/train":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode("utf-8")
            content_type = self.headers.get("Content-Type", "")

            if "application/json" in content_type:
                data = json.loads(body)
                name = str(data.get("name", "custom_model")).strip() or "custom_model"
                corpus = str(data.get("corpus", DATASETS["math_cs"]))
                eval_corpus = str(data.get("eval_corpus", DEFAULT_EVAL))
                order = int(data.get("order", 3))
                merges = int(data.get("merges", 120))
            else:
                params = parse_qs(body)
                name = params.get("name", ["custom_model"])[0].strip() or "custom_model"
                corpus = params.get("corpus", [DATASETS["math_cs"]])[0]
                eval_corpus = params.get("eval_corpus", [DEFAULT_EVAL])[0]
                order = int(params.get("order", [3])[0])
                merges = int(params.get("merges", [120])[0])

            t0 = time.perf_counter()
            engine.max_order = max(1, min(order, 5))
            engine.train(corpus, bpe_merges=merges)
            store.save_model(name, engine)
            eval_metrics = engine.evaluate_perplexity(eval_corpus)
            train_ms = round((time.perf_counter() - t0) * 1000, 1)

            self._send_json({
                "name": name,
                "train_ms": train_ms,
                "stats": engine.stats(),
                "eval": eval_metrics,
                "saved_models": store.list_models(),
            })


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    print("MarkovBot v3.1 (File Ingestion + BPE + SQLite + SSE Telemetry) running on http://0.0.0.0:8080")
    server.serve_forever()
