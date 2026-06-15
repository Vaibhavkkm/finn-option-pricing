"""
Tests for the American option PSOR pricer (src/american.py).

Each test validates against a closed-form limit or an existing reference rather
than merely asserting that the code runs:

* the American put dominates the European put pointwise (early-exercise right
  can only add value);
* with no dividends the American call equals the European call to ~1e-2
  (Merton's no-early-exercise result, 1973);
* a pinned literature benchmark, S=K=100, T=1, r=0.05, sigma=0.2, for which the
  American put is approximately 6.09;
* the early-exercise premium (American minus European put) is non-negative;
* the extracted free boundary sits below the strike for the put.
"""

import numpy as np
import pytest

from src.american import (
    american_call_psor,
    american_put_psor,
    early_exercise_boundary,
)
from src.analytical import black_scholes_call, black_scholes_put
from src.utils import set_seed

# Fast, deterministic grid shared by most tests. S_max = 3K keeps the upper
# Dirichlet boundary well outside the region of interest.
K = 100.0
T = 1.0
R = 0.05
SIGMA = 0.2
# dS = S_MAX / N_S = 1.0 so that S = K = 100 lands exactly on a grid node,
# which is required for the pinned benchmark to be read off cleanly.
S_MAX = 300.0
N_S = 300
N_T = 200


@pytest.fixture(autouse=True)
def _seed():
    """Deterministic execution; the solver itself is RNG-free but this pins
    NumPy's global state for safety."""
    set_seed(0)


def _index_at(S: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(S - target)))


def test_american_put_dominates_european_put():
    """American put >= European put at every grid node (within roundoff)."""
    S, V0 = american_put_psor(S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T)
    euro = black_scholes_put(S, K, T, R, SIGMA)
    # Allow only floating-point noise below the European value.
    assert np.all(V0 - euro >= -1e-6)


def test_no_dividend_american_call_equals_european_call():
    """Merton (1973): without dividends the American call has no early-exercise
    premium, so it must coincide with the European call."""
    S, V0 = american_call_psor(S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T)
    euro = black_scholes_call(S, K, T, R, SIGMA)
    # Compare over a band that excludes the truncated far-field boundary.
    region = (S >= 20.0) & (S <= 200.0)
    max_abs = np.max(np.abs(V0[region] - euro[region]))
    assert max_abs < 1e-2


def test_pinned_put_benchmark():
    """Pinned benchmark: ATM American put with S=K=100, T=1, r=0.05, sigma=0.2
    is approximately 6.09."""
    S, V0 = american_put_psor(S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T)
    price = V0[_index_at(S, 100.0)]
    assert abs(price - 6.09) < 0.1


def test_early_exercise_premium_nonnegative():
    """The early-exercise premium (American minus European put) is >= 0 and is
    strictly positive in the at/in-the-money region for r > 0."""
    S, V0 = american_put_psor(S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T)
    euro = black_scholes_put(S, K, T, R, SIGMA)
    premium = V0 - euro
    assert np.all(premium >= -1e-6)
    # In the money the put gains measurable value from early exercise.
    itm = _index_at(S, 80.0)
    assert premium[itm] > 1e-3


def test_early_exercise_boundary_below_strike():
    """For the put the free boundary S*(t) lies at or below the strike, and rises
    toward K as maturity approaches."""
    S, t, V = american_put_psor(
        S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T, return_grid=True
    )
    boundary = early_exercise_boundary(S, t, V, K, option_type="put")
    finite = boundary[np.isfinite(boundary)]
    assert finite.size > 0
    assert np.all(finite <= K + 1e-9)
    # Boundary at t=0 should be strictly inside the money (well below K).
    assert boundary[0] < K
    # Closer to maturity the exercise boundary is higher than far from maturity.
    assert boundary[-2] >= boundary[0] - 1e-9


def test_return_grid_shapes_and_t0_slice():
    """The grid return path has consistent shapes and V[:, 0] is the t=0 price."""
    S, t, V = american_put_psor(
        S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T, return_grid=True
    )
    assert S.shape == (N_S + 1,)
    assert t.shape == (N_T + 1,)
    assert V.shape == (N_S + 1, N_T + 1)
    _, V0 = american_put_psor(S_MAX, K, T, R, SIGMA, n_S=N_S, n_t=N_T)
    np.testing.assert_allclose(V[:, 0], V0)
    # Terminal slice equals the payoff.
    np.testing.assert_allclose(V[:, -1], np.maximum(K - S, 0.0))
