"""Tests for the closed-form Black-Scholes pricing and Greeks.

These pin the analytical engine against textbook values; it is the ground truth
the neural solvers are scored against, so it must be exactly right.
"""

import numpy as np
import pytest

from src.analytical import black_scholes_call, black_scholes_put, greeks

# Canonical reference parameters (the most-quoted Black-Scholes example).
K, R, SIGMA, T = 100.0, 0.05, 0.20, 1.0


def test_atm_call_matches_textbook_value():
    # The standard S=K=100, r=5%, sigma=20%, T=1 call is 10.4506.
    assert black_scholes_call(100.0, K, T, R, SIGMA) == pytest.approx(10.4506, abs=1e-3)


def test_atm_put_matches_textbook_value():
    assert black_scholes_put(100.0, K, T, R, SIGMA) == pytest.approx(5.5735, abs=1e-3)


def test_put_call_parity():
    S = np.array([60.0, 80.0, 100.0, 120.0, 150.0])
    call = black_scholes_call(S, K, T, R, SIGMA)
    put = black_scholes_put(S, K, T, R, SIGMA)
    parity = S - K * np.exp(-R * T)
    np.testing.assert_allclose(call - put, parity, atol=1e-9)


def test_payoff_at_maturity():
    S = np.array([80.0, 100.0, 130.0])
    np.testing.assert_allclose(black_scholes_call(S, K, 0.0, R, SIGMA), np.maximum(S - K, 0))
    np.testing.assert_allclose(black_scholes_put(S, K, 0.0, R, SIGMA), np.maximum(K - S, 0))


def test_call_is_monotone_increasing_in_spot():
    S = np.linspace(10, 200, 50)
    c = black_scholes_call(S, K, T, R, SIGMA)
    assert np.all(np.diff(c) > 0)


def test_prices_are_bounded():
    # 0 <= C <= S and intrinsic <= C
    S = np.linspace(1, 250, 60)
    c = black_scholes_call(S, K, T, R, SIGMA)
    assert np.all(c >= np.maximum(S - K, 0) - 1e-9)
    assert np.all(c <= S + 1e-9)


def test_greeks_signs_and_values_call():
    g = greeks(100.0, K, T, R, SIGMA, "call")
    assert g["delta"] == pytest.approx(0.6368, abs=1e-3)
    assert 0.0 < g["delta"] < 1.0
    assert g["gamma"] > 0.0
    assert g["vega"] > 0.0          # long option is long vol
    assert g["theta"] < 0.0         # call decays with time
    assert g["rho"] > 0.0           # call gains with rates


def test_greeks_put_call_relationships():
    gc = greeks(100.0, K, T, R, SIGMA, "call")
    gp = greeks(100.0, K, T, R, SIGMA, "put")
    # Delta_call - Delta_put = 1; gamma and vega are identical.
    assert gc["delta"] - gp["delta"] == pytest.approx(1.0, abs=1e-9)
    assert gc["gamma"] == pytest.approx(gp["gamma"], abs=1e-12)
    assert gc["vega"] == pytest.approx(gp["vega"], abs=1e-12)


def test_delta_matches_finite_difference():
    h = 1e-3
    up = black_scholes_call(100.0 + h, K, T, R, SIGMA)
    dn = black_scholes_call(100.0 - h, K, T, R, SIGMA)
    fd_delta = (up - dn) / (2 * h)
    assert greeks(100.0, K, T, R, SIGMA, "call")["delta"] == pytest.approx(fd_delta, abs=1e-4)
