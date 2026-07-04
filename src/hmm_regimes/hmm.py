"""Gaussian hidden Markov model for market regime detection.

Implements the full estimation stack from scratch on top of NumPy:

- log-space forward/backward recursions (scaling-free, numerically stable)
- Baum-Welch expectation-maximization for parameter estimation
- Viterbi decoding for the most likely state path
- posterior (smoothed) regime probabilities

The reference use case is two-state bull/bear regime inference on daily
equity returns, mirroring the interactive tool at
https://dmitridefreitas.com/lab/regimes.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GaussianHMM"]


def _logsumexp(a: np.ndarray, axis: int | None = None) -> np.ndarray:
    """Numerically stable log(sum(exp(a)))."""
    amax = np.max(a, axis=axis, keepdims=True)
    amax = np.where(np.isfinite(amax), amax, 0.0)
    out = np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True)) + amax
    if axis is None:
        return out.reshape(())
    return np.squeeze(out, axis=axis)


class GaussianHMM:
    """Hidden Markov model with univariate Gaussian emissions.

    Parameters
    ----------
    n_states:
        Number of hidden states (regimes).
    n_iter:
        Maximum Baum-Welch iterations.
    tol:
        Convergence threshold on the per-observation log-likelihood
        improvement between iterations.
    seed:
        Seed for the parameter initialisation.
    """

    def __init__(self, n_states: int = 2, n_iter: int = 200,
                 tol: float = 1e-6, seed: int | None = 0) -> None:
        if n_states < 2:
            raise ValueError("n_states must be >= 2")
        self.n_states = n_states
        self.n_iter = n_iter
        self.tol = tol
        self.seed = seed

        # Parameters (set by fit)
        self.startprob_: np.ndarray | None = None   # (K,)
        self.transmat_: np.ndarray | None = None    # (K, K)
        self.means_: np.ndarray | None = None       # (K,)
        self.vars_: np.ndarray | None = None        # (K,)
        self.loglik_history_: list[float] = []

    # ------------------------------------------------------------------
    # Emission model
    # ------------------------------------------------------------------
    def _log_emission(self, x: np.ndarray) -> np.ndarray:
        """Log N(x | mu_k, sigma_k^2) for every observation/state pair.

        Returns an array of shape (T, K).
        """
        var = np.maximum(self.vars_, 1e-12)
        return (
            -0.5 * np.log(2.0 * np.pi * var)[None, :]
            - 0.5 * (x[:, None] - self.means_[None, :]) ** 2 / var[None, :]
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------
    def _forward(self, log_b: np.ndarray) -> np.ndarray:
        """Log-space forward recursion. Returns log alpha, shape (T, K)."""
        T, K = log_b.shape
        log_alpha = np.empty((T, K))
        log_alpha[0] = np.log(self.startprob_) + log_b[0]
        log_A = np.log(self.transmat_)
        for t in range(1, T):
            log_alpha[t] = log_b[t] + _logsumexp(
                log_alpha[t - 1][:, None] + log_A, axis=0
            )
        return log_alpha

    def _backward(self, log_b: np.ndarray) -> np.ndarray:
        """Log-space backward recursion. Returns log beta, shape (T, K)."""
        T, K = log_b.shape
        log_beta = np.zeros((T, K))
        log_A = np.log(self.transmat_)
        for t in range(T - 2, -1, -1):
            log_beta[t] = _logsumexp(
                log_A + (log_b[t + 1] + log_beta[t + 1])[None, :], axis=1
            )
        return log_beta

    def score(self, x: np.ndarray) -> float:
        """Log-likelihood of an observation sequence under the fitted model."""
        x = np.asarray(x, dtype=float).ravel()
        log_alpha = self._forward(self._log_emission(x))
        return float(_logsumexp(log_alpha[-1]))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Posterior (smoothed) state probabilities, shape (T, K)."""
        x = np.asarray(x, dtype=float).ravel()
        log_b = self._log_emission(x)
        log_alpha = self._forward(log_b)
        log_beta = self._backward(log_b)
        log_gamma = log_alpha + log_beta
        log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
        return np.exp(log_gamma)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Most likely state path (Viterbi decoding), shape (T,)."""
        x = np.asarray(x, dtype=float).ravel()
        log_b = self._log_emission(x)
        T, K = log_b.shape
        log_A = np.log(self.transmat_)

        delta = np.log(self.startprob_) + log_b[0]
        psi = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            trans = delta[:, None] + log_A
            psi[t] = np.argmax(trans, axis=0)
            delta = np.max(trans, axis=0) + log_b[t]

        states = np.empty(T, dtype=int)
        states[-1] = int(np.argmax(delta))
        for t in range(T - 2, -1, -1):
            states[t] = psi[t + 1][states[t + 1]]
        return states

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
    def _init_params(self, x: np.ndarray) -> None:
        rng = np.random.default_rng(self.seed)
        K = self.n_states
        # Spread initial means across the quantiles of the data so that
        # states start distinct; jitter breaks ties between runs.
        qs = np.quantile(x, np.linspace(0.15, 0.85, K))
        self.means_ = qs + rng.normal(scale=x.std() * 0.05 + 1e-12, size=K)
        self.vars_ = np.full(K, x.var() + 1e-12)
        self.startprob_ = np.full(K, 1.0 / K)
        # Sticky transitions: regimes persist.
        self.transmat_ = np.full((K, K), 0.1 / max(K - 1, 1))
        np.fill_diagonal(self.transmat_, 0.9)

    def fit(self, x: np.ndarray) -> "GaussianHMM":
        """Estimate parameters with Baum-Welch EM."""
        x = np.asarray(x, dtype=float).ravel()
        if x.size < 10 * self.n_states:
            raise ValueError("observation sequence too short to fit")
        self._init_params(x)
        self.loglik_history_ = []

        prev_ll = -np.inf
        T = x.size
        for _ in range(self.n_iter):
            # E-step -----------------------------------------------------
            log_b = self._log_emission(x)
            log_alpha = self._forward(log_b)
            log_beta = self._backward(log_b)
            ll = float(_logsumexp(log_alpha[-1]))
            self.loglik_history_.append(ll)

            log_gamma = log_alpha + log_beta
            log_gamma -= _logsumexp(log_gamma, axis=1)[:, None]
            gamma = np.exp(log_gamma)                       # (T, K)

            log_A = np.log(self.transmat_)
            # xi[t, i, j] over t = 0..T-2
            log_xi = (
                log_alpha[:-1, :, None]
                + log_A[None, :, :]
                + (log_b[1:] + log_beta[1:])[:, None, :]
            )
            log_xi -= _logsumexp(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
            xi = np.exp(log_xi)                              # (T-1, K, K)

            # M-step -----------------------------------------------------
            self.startprob_ = gamma[0] / gamma[0].sum()
            denom = gamma[:-1].sum(axis=0)[:, None]
            self.transmat_ = xi.sum(axis=0) / np.maximum(denom, 1e-300)
            self.transmat_ /= self.transmat_.sum(axis=1, keepdims=True)

            w = gamma.sum(axis=0)
            self.means_ = (gamma * x[:, None]).sum(axis=0) / np.maximum(w, 1e-300)
            self.vars_ = (gamma * (x[:, None] - self.means_[None, :]) ** 2).sum(
                axis=0
            ) / np.maximum(w, 1e-300)
            self.vars_ = np.maximum(self.vars_, 1e-10)

            if ll - prev_ll < self.tol * T and np.isfinite(prev_ll):
                break
            prev_ll = ll
        return self

    # ------------------------------------------------------------------
    def sorted_by_mean(self) -> "GaussianHMM":
        """Return a copy with states relabelled in increasing mean order.

        Convenient for regime interpretation: state 0 = lowest-mean
        (bear-like), last state = highest-mean (bull-like).
        """
        order = np.argsort(self.means_)
        out = GaussianHMM(self.n_states, self.n_iter, self.tol, self.seed)
        out.means_ = self.means_[order]
        out.vars_ = self.vars_[order]
        out.startprob_ = self.startprob_[order]
        out.transmat_ = self.transmat_[np.ix_(order, order)]
        out.loglik_history_ = list(self.loglik_history_)
        return out
