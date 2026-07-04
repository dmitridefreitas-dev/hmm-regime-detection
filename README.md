# hmm-regime-detection

[![CI](https://github.com/dmitridefreitas-dev/hmm-regime-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/dmitridefreitas-dev/hmm-regime-detection/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Gaussian hidden Markov model for **market regime detection** (bull/bear inference on return series), with the full estimation stack implemented **from scratch on NumPy** — no `hmmlearn`, no black boxes:

- **Forward–backward** recursions in log space (numerically stable for long series)
- **Baum–Welch** expectation–maximization for parameter estimation
- **Viterbi** decoding for the most likely regime path
- Posterior (smoothed) regime probabilities

This is the reference implementation behind the interactive tool at **[dmitridefreitas.com/lab/regimes](https://dmitridefreitas.com/lab/regimes)**, which runs the same algorithm live on SPY.

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
from hmm_regimes import GaussianHMM

returns = np.diff(np.log(prices))          # daily log returns

model = GaussianHMM(n_states=2, seed=0).fit(returns).sorted_by_mean()

regimes = model.predict(returns)           # Viterbi path: 0 = bear-like, 1 = bull-like
probs   = model.predict_proba(returns)     # smoothed P(regime | all data)

print("means:", model.means_)              # per-regime mean daily return
print("vols :", np.sqrt(model.vars_))      # per-regime daily volatility
print("A    :", model.transmat_)           # regime persistence
```

## The model

Observations \(x_t\) (daily returns) are emitted by a latent Markov chain \(s_t \in \{1..K\}\):

```
P(s_t = j | s_{t-1} = i) = A_ij          x_t | s_t = k  ~  N(mu_k, sigma_k^2)
```

Baum–Welch alternates the E-step (state posteriors via forward–backward) with closed-form M-step updates of \((\pi, A, \mu, \sigma^2)\), and is guaranteed to never decrease the likelihood — a property the test suite asserts directly.

Typical two-state fit on equity returns recovers the familiar structure: a **high-volatility, negative-drift** regime and a **low-volatility, positive-drift** regime, with sticky transitions (daily persistence ≈ 0.97–0.99).

## Tests

`pytest` — the suite simulates from known parameters and verifies:

| Test | Property |
| --- | --- |
| monotone log-likelihood | EM correctness |
| mean / vol / transition recovery | estimation accuracy on 6,000 obs |
| Viterbi accuracy > 93% | decoding quality |
| posteriors sum to 1 | numerical stability in log space |

## References

- Rabiner (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*
- Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle*

## License

MIT © Dmitri De Freitas
