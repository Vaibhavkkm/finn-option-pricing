"""Tests for the Heston semi-analytical pricer and Monte-Carlo simulator."""

import numpy as np
import pytest

from src.heston_analytical import (
    heston_call_price,
    heston_call_price_vectorized,
    heston_monte_carlo,
)

PARAMS = dict(kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7)


def test_price_is_positive_and_increasing_in_spot():
    prices = [heston_call_price(S, 100, 1.0, 0.05, 0.04, **PARAMS)
              for S in (80, 90, 100, 110, 120)]
    assert all(p > 0 for p in prices)
    assert np.all(np.diff(prices) > 0)


def test_vectorized_matches_scalar_and_broadcasts():
    S = np.array([90.0, 100.0, 110.0])
    vec = heston_call_price_vectorized(S, 100, 1.0, 0.05, np.array([0.04]), **PARAMS)
    scalar = np.array([heston_call_price(s, 100, 1.0, 0.05, 0.04, **PARAMS) for s in S])
    np.testing.assert_allclose(vec, scalar, atol=1e-8)


def test_vectorized_raises_on_incompatible_shapes():
    with pytest.raises(ValueError):
        heston_call_price_vectorized(
            np.array([90.0, 100.0]), 100, np.array([1.0, 0.5, 0.25]),
            0.05, np.array([0.04, 0.05]), **PARAMS,
        )


def test_monte_carlo_does_not_disturb_global_rng():
    np.random.seed(2024)
    expected = np.random.random()
    np.random.seed(2024)
    heston_monte_carlo(100, 100, 1.0, 0.05, 0.04, **PARAMS, n_paths=2000, n_steps=10)
    after = np.random.random()
    assert expected == after


@pytest.mark.slow
def test_semi_analytical_agrees_with_monte_carlo():
    exact = heston_call_price(100, 100, 1.0, 0.05, 0.04, **PARAMS)
    price, se = heston_monte_carlo(100, 100, 1.0, 0.05, 0.04, **PARAMS,
                                   n_paths=200_000, n_steps=200, seed=1)
    assert abs(price - exact) < 5 * se + 0.05
