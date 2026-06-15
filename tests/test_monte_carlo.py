"""Tests for the Monte-Carlo reference pricers."""

import numpy as np
import pytest

from src.analytical import black_scholes_call
from src.monte_carlo import basket_option_mc, basket_option_mc_grid, european_option_mc


def test_european_mc_matches_analytical_within_ci():
    exact = black_scholes_call(100.0, 100.0, 1.0, 0.05, 0.2)
    res = european_option_mc(100.0, 100.0, 1.0, 0.05, 0.2, n_paths=200_000, seed=42)
    # Within ~4 standard errors of the analytical price.
    assert abs(res.price - exact) < 4 * res.std_error
    assert res.std_error > 0


def test_basket_price_decreases_with_correlation_for_fixed_vols():
    # Lower correlation -> more diversification -> lower basket variance, but the
    # basket call value is INCREASING in correlation (more co-movement => fatter
    # upside tail). Check monotonicity in rho.
    prices = []
    for rho in (-0.5, 0.0, 0.5, 0.9):
        r = basket_option_mc(100, 100, 100, 1.0, 0.05, 0.2, 0.3, rho,
                             n_paths=120_000, seed=7)
        prices.append(r.price)
    assert np.all(np.diff(prices) > 0)


def test_basket_grid_respects_option_type():
    t_values = np.array([0.0, 0.5])
    _, _, _, V_call = basket_option_mc_grid(
        (80, 120), (80, 120), t_values, K=100, T=1.0, r=0.05,
        sigma1=0.2, sigma2=0.2, rho=0.3, n_S1=3, n_S2=3, n_paths=20_000,
        option_type="call", seed=1,
    )
    _, _, _, V_put = basket_option_mc_grid(
        (80, 120), (80, 120), t_values, K=100, T=1.0, r=0.05,
        sigma1=0.2, sigma2=0.2, rho=0.3, n_S1=3, n_S2=3, n_paths=20_000,
        option_type="put", seed=1,
    )
    # Calls and puts must differ (the bug was puts silently priced as calls).
    assert not np.allclose(V_call, V_put)
    assert np.all(V_call >= -1e-9) and np.all(V_put >= -1e-9)


def test_european_mc_is_reproducible_with_seed():
    a = european_option_mc(100, 100, 1.0, 0.05, 0.2, n_paths=10_000, seed=123).price
    b = european_option_mc(100, 100, 1.0, 0.05, 0.2, n_paths=10_000, seed=123).price
    assert a == b
