# MarkovBot v3.0 — Interpretable Statistical Language & Sequence Telemetry Engine

A zero-dependency Python implementation of a **Byte-Pair Encoded (BPE), linearly interpolated $k$-th order Markov language engine** with **SQLite checkpoint persistence**, **cross-entropy/perplexity evaluation**, and **real-time Server-Sent Events (SSE) transition graph telemetry**.

---

## Architecture & Modules

Built strictly on Python's standard library (`sqlite3`, `http.server`, `collections`, `math`, `re`, `json`) with zero external ML dependencies:

* **`bpe.py` — Custom Subword Tokenizer (`BPETokenizer`)**
  * Learns iterative character-pair merges directly from raw training text using `Ġ` boundary markers for lossless subword encoding and decoding.
  * Eliminates out-of-vocabulary (OOV) failures while compressing the state space $|S|$ compared to word-level n-gram models.
* **`engine.py` — Interpolated Stochastic Engine (`InterpolatedMarkovEngine`)**
  * Tracks conditional transition counts across all context lengths $m \in \{1, \dots, k\}$ simultaneously.
  * Computes a convex combination of multi-order maximum likelihood estimates plus a uniform Laplace smoothing floor ($\lambda_0 / |V|$) to handle unseen contexts gracefully.
  * Exposes a Python generator (`stream_generate`) yielding per-step probability distributions and Shannon entropy ($H$).
* **`store.py` — Persistent Transition Store (`TransitionStore`)**
  * Thread-safe SQLite storage (`markov_models.db`) configured with Write-Ahead Logging (`PRAGMA journal_mode=WAL`) and composite indexes on `(model_name, order_m, context)`.
  * Decouples offline training from online inference via versioned model checkpoints.
* **`app.py` — Multi-Threaded Web UI & SSE Telemetry Server**
  * Uses `ThreadingHTTPServer` to stream generated subword tokens over HTTP `text/event-stream` (`/api/stream`).
  * Renders a live SVG directed transition graph displaying context states, candidate edges, probability weights, and step-by-step Shannon entropy.

---

## Mathematical Formulation

### 1. Linearly Interpolated Backoff Distribution
For a target token $w$ following context $s = (w_{n-k+1}, \dots, w_n)$:

$$P_{\text{interp}}(w \mid s) = \sum_{m=1}^{k} \lambda_m P_{\text{MLE}}(w \mid w_{n-m+1 \dots n}) + \lambda_0 \frac{1}{|V|}, \quad \sum_{m=0}^{k} \lambda_m = 1$$

### 2. Temperature-Scaled Top-$k$ Sampling
Candidate tokens are truncated to the top-$k$ most probable continuations and reshaped via temperature $\tau \in [0.1, 2.5]$:

$$P_{\tau}(w_i \mid s) = \frac{P_{\text{interp}}(w_i \mid s)^{1/\tau}}{\sum_{j=1}^{k} P_{\text{interp}}(w_j \mid s)^{1/\tau}}$$

### 3. Information-Theoretic Telemetry
* **Step Shannon Entropy (bits):** $H(X_n \mid s) = -\sum_{i=1}^{k} P_{\tau}(w_i \mid s) \log_2 P_{\tau}(w_i \mid s)$
* **Held-Out Perplexity:** $PP(W) = 2^{-\frac{1}{N} \sum_{i=1}^{N} \log_2 P_{\text{interp}}(w_i \mid s_i)}$

---

## Real-World Use Cases

1. **Log & API Anomaly Detection:** Train a checkpoint on normal server logs or HTTP request paths; anomalous payloads or injection attempts trigger sharp spikes in held-out Perplexity ($PP$).
2. **Offline / Edge Predictive Autocomplete:** Deploy compact SQLite checkpoints on resource-constrained devices for sub-millisecond next-token prediction without GPU hardware.
3. **Bioinformatics Motif & Sequence Analysis:** Discover recurring sub-sequences in DNA/protein chains via BPE merges and compare species-specific perplexity scores.
4. **Protocol & Parser Fuzzing:** Sample high-temperature ($\tau > 1.2$) sequences from structured API/JSON grammars to generate edge-case test inputs.

---

## Quickstart & Testing

### Run the Web Application
```bash
python3 app.py
