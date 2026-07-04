"""Correctness tests for the from-scratch Gaussian HMM.

The gold standard for an EM implementation: simulate from known
parameters, refit, and demand (a) monotone log-likelihood, (b) parameter
recovery, and (c) accurate state decoding.
"""

import numpy as np
import pytest

from hmm_regimes import GaussianHMM

TRUE_MEANS = np.array([-0.0012, 0.0008])
TRUE_STDS = np.array([0.022, 0.008])
TRUE_A = np.array([[0.97, 0.03],
                   [0.01, 0.99]])


def simulate(T: int, seed: int = 7):
    """Simulate a sticky 2-state Gaussian HMM (bear/bull-like)."""
    rng = np.random.default_rng(seed)
    states = np.empty(T, dtype=int)
    states[0] = 1
    for t in range(1, T):
        states[t] = rng.choice(2, p=TRUE_A[states[t - 1]])
    x = rng.normal(TRUE_MEANS[states], TRUE_STDS[states])
    return x, states


@pytest.fixture(scope="module")
def fitted():
    x, states = simulate(6000)
    model = GaussianHMM(n_states=2, seed=0).fit(x).sorted_by_mean()
    return x, states, model


def test_loglik_monotone_increasing(fitted):
    """EM must never decrease the likelihood (up to numerical noise)."""
    _, _, model = fitted
    ll = np.array(model.loglik_history_)
    assert ll.size >= 2
    assert np.all(np.diff(ll) > -1e-6)


def test_parameter_recovery_means_and_vols(fitted):
    _, _, model = fitted
    # State 0 is the low-mean (bear) state after sorted_by_mean().
    assert model.means_[0] == pytest.approx(TRUE_MEANS[0], abs=3e-4)
    assert model.means_[1] == pytest.approx(TRUE_MEANS[1], abs=3e-4)
    assert np.sqrt(model.vars_[0]) == pytest.approx(TRUE_STDS[0], rel=0.10)
    assert np.sqrt(model.vars_[1]) == pytest.approx(TRUE_STDS[1], rel=0.10)


def test_parameter_recovery_transitions(fitted):
    _, _, model = fitted
    assert model.transmat_[0, 0] == pytest.approx(TRUE_A[0, 0], abs=0.03)
    assert model.transmat_[1, 1] == pytest.approx(TRUE_A[1, 1], abs=0.01)


def test_viterbi_decoding_accuracy(fitted):
    x, states, model = fitted
    decoded = model.predict(x)
    accuracy = np.mean(decoded == states)
    assert accuracy > 0.93


def test_posteriors_are_probabilities(fitted):
    x, _, model = fitted
    gamma = model.predict_proba(x)
    assert gamma.shape == (x.size, 2)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0, atol=1e-9)
    assert np.all(gamma >= 0.0)


def test_score_matches_history_final_value(fitted):
    x, _, model = fitted
    assert model.score(x) == pytest.approx(model.loglik_history_[-1], rel=1e-6)


def test_three_state_fit_runs():
    x, _ = simulate(3000, seed=11)
    model = GaussianHMM(n_states=3, seed=1).fit(x)
    assert model.transmat_.shape == (3, 3)
    np.testing.assert_allclose(model.transmat_.sum(axis=1), 1.0, atol=1e-9)


def test_rejects_degenerate_inputs():
    with pytest.raises(ValueError):
        GaussianHMM(n_states=1)
    with pytest.raises(ValueError):
        GaussianHMM(n_states=2).fit(np.zeros(5))
