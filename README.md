# MarkovBot v2 — Temperature-Scaled Stochastic Language Engine

A zero-dependency Python web application implementing a $k$-th order Markov Chain with Softmax Temperature ($\tau$) scaling, Top-$k$ truncation, seed-word conditioning, and real-time Shannon Entropy ($H$) telemetry.

## Mathematical Model
- **Transition Distribution:** $P(X_{n+1} = w \mid s) \propto \text{count}(s, w)^{1/\tau}$ over the top-$k$ most frequent continuations.
- **Step Entropy:** $H = -\sum_{i} p_i \log_2(p_i)$ measured in bits per token transition.

## Usage
1. Start the server: `python3 app.py`
2. Open `http://localhost:8080` in your browser.
3. Run unit tests: `python3 test_bot.py`
