"""Tests for the Crank-Nicolson and explicit finite-difference solvers."""

import warnings

import numpy as np
import pytest

from src.analytical import black_scholes_call, black_scholes_put
from src.finite_difference import crank_nicolson_bs, explicit_fd_bs

S_MAX, K, T, R, SIGMA = 200.0, 100.0, 1.0, 0.05, 0.20


def _idx(S_grid, s):
    return int(np.argmin(np.abs(S_grid - s)))


def test_crank_nicolson_matches_analytical_call():
    S, t, V = crank_nicolson_bs(S_MAX, K, T, R, SIGMA, n_S=200, n_t=200, option_type="call")
    for s in (80.0, 100.0, 120.0):
        fd = V[_idx(S, s), 0]
        exact = black_scholes_call(s, K, T, R, SIGMA)
        assert fd == pytest.approx(exact, abs=2e-2)


def test_crank_nicolson_matches_analytical_put():
    S, t, V = crank_nicolson_bs(S_MAX, K, T, R, SIGMA, n_S=200, n_t=200, option_type="put")
    for s in (80.0, 100.0, 120.0):
        fd = V[_idx(S, s), 0]
        exact = black_scholes_put(s, K, T, R, SIGMA)
        assert fd == pytest.approx(exact, abs=3e-2)


def test_crank_nicolson_terminal_condition_is_payoff():
    S, t, V = crank_nicolson_bs(S_MAX, K, T, R, SIGMA, n_S=100, n_t=100)
    np.testing.assert_allclose(V[:, -1], np.maximum(S - K, 0), atol=1e-9)


def test_explicit_scheme_auto_stabilizes_and_warns():
    # The shipped defaults used to violate the von Neumann bound and diverge.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        S, t, V = explicit_fd_bs(S_MAX, K, T, R, SIGMA, n_S=200, n_t=1000)
    assert any("stability" in str(w.message).lower() for w in caught)
    assert np.isfinite(V).all()
    assert V[_idx(S, 100.0), 0] == pytest.approx(black_scholes_call(100.0, K, T, R, SIGMA), abs=5e-2)


def test_explicit_and_crank_nicolson_agree():
    S1, _, V1 = crank_nicolson_bs(S_MAX, K, T, R, SIGMA, n_S=100, n_t=400)
    S2, _, V2 = explicit_fd_bs(S_MAX, K, T, R, SIGMA, n_S=100, n_t=4000)
    assert V1[_idx(S1, 100.0), 0] == pytest.approx(V2[_idx(S2, 100.0), 0], abs=5e-2)
