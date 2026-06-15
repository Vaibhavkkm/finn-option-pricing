"""
Tests for the Fourier-transform pricing benchmarks (`src.fourier_pricing`).

Each engine is validated against an independent closed-form or semi-analytical
reference already in the repository:

* COS Black-Scholes  vs  `src.analytical.black_scholes_call`   (~1e-3)
* Carr-Madan FFT     vs  `src.analytical.black_scholes_call`   (~1e-2)
* COS Heston         vs  `src.heston_analytical.heston_call_price` (~1e-2)

All tests are CPU-only, deterministic (no RNG is used, but a fixed seed is set
for good measure) and run in well under a second with the modest grid sizes
chosen here.
"""

import numpy as np
import pytest

from src.analytical import black_scholes_call
from src.fourier_pricing import (
    carr_madan_bs_call,
    cos_bs_call,
    cos_heston_call,
)
from src.heston_analytical import heston_call_price
from src.utils import set_seed

set_seed(0)

# Black-Scholes reference market.
_BS = dict(S=100.0, T=1.0, r=0.05, sigma=0.2)

# Standard Heston parameter set used throughout the quant literature.
_HESTON = dict(
    S=100.0, K=100.0, tau=1.0, r=0.05,
    v=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7,
)


@pytest.mark.parametrize("K", [70.0, 85.0, 100.0, 115.0, 130.0])
def test_cos_bs_matches_analytical(K: float) -> None:
    """COS Black-Scholes reproduces the closed-form price to ~1e-3."""
    ref = float(black_scholes_call(_BS["S"], K, _BS["T"], _BS["r"], _BS["sigma"]))
    cos = cos_bs_call(_BS["S"], K, _BS["T"], _BS["r"], _BS["sigma"], N=256, L=10.0)
    assert abs(cos - ref) < 1e-3


@pytest.mark.parametrize(
    "S, K, T, r, sigma",
    [
        (100.0, 90.0, 0.5, 0.03, 0.30),
        (100.0, 110.0, 2.0, 0.03, 0.15),
        (100.0, 100.0, 0.25, 0.01, 0.40),
        (120.0, 100.0, 1.0, 0.05, 0.20),
    ],
)
def test_cos_bs_various_regimes(S, K, T, r, sigma) -> None:
    """COS stays accurate across moneyness, maturity and volatility regimes."""
    ref = float(black_scholes_call(S, K, T, r, sigma))
    cos = cos_bs_call(S, K, T, r, sigma, N=256, L=10.0)
    assert abs(cos - ref) < 1e-3


@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_carr_madan_bs_matches_analytical(K: float) -> None:
    """Carr-Madan FFT reproduces the closed-form price to ~1e-2."""
    ref = float(black_scholes_call(_BS["S"], K, _BS["T"], _BS["r"], _BS["sigma"]))
    cm = carr_madan_bs_call(_BS["S"], K, _BS["T"], _BS["r"], _BS["sigma"])
    assert abs(cm - ref) < 1e-2


def test_carr_madan_and_cos_agree() -> None:
    """The two Fourier engines agree with each other (cross-check)."""
    cm = carr_madan_bs_call(100.0, 100.0, 1.0, 0.05, 0.2)
    cos = cos_bs_call(100.0, 100.0, 1.0, 0.05, 0.2)
    assert abs(cm - cos) < 1e-2


def test_cos_heston_matches_semianalytical() -> None:
    """COS Heston reproduces the semi-analytical price to ~1e-2 (standard params)."""
    ref = heston_call_price(
        _HESTON["S"], _HESTON["K"], _HESTON["tau"], _HESTON["r"],
        _HESTON["v"], _HESTON["kappa"], _HESTON["theta"],
        _HESTON["sigma"], _HESTON["rho"],
    )
    cos = cos_heston_call(
        _HESTON["S"], _HESTON["K"], _HESTON["tau"], _HESTON["r"],
        _HESTON["v"], _HESTON["kappa"], _HESTON["theta"],
        _HESTON["sigma"], _HESTON["rho"], N=192, L=12.0,
    )
    assert abs(cos - ref) < 1e-2


@pytest.mark.parametrize("K", [90.0, 100.0, 110.0])
def test_cos_heston_across_strikes(K: float) -> None:
    """COS Heston tracks the reference across in/at/out-of-the-money strikes."""
    ref = heston_call_price(
        _HESTON["S"], K, _HESTON["tau"], _HESTON["r"],
        _HESTON["v"], _HESTON["kappa"], _HESTON["theta"],
        _HESTON["sigma"], _HESTON["rho"],
    )
    cos = cos_heston_call(
        _HESTON["S"], K, _HESTON["tau"], _HESTON["r"],
        _HESTON["v"], _HESTON["kappa"], _HESTON["theta"],
        _HESTON["sigma"], _HESTON["rho"], N=192, L=12.0,
    )
    assert abs(cos - ref) < 1e-2


def test_expiry_returns_intrinsic_value() -> None:
    """At zero time to maturity every engine returns the intrinsic payoff."""
    assert cos_bs_call(100.0, 90.0, 0.0, 0.05, 0.2) == pytest.approx(10.0)
    assert carr_madan_bs_call(100.0, 90.0, 0.0, 0.05, 0.2) == pytest.approx(10.0)
    assert cos_heston_call(
        100.0, 90.0, 0.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.7
    ) == pytest.approx(10.0)


def test_carr_madan_strike_outside_grid_raises() -> None:
    """A strike outside the FFT log-strike grid raises a clear error."""
    with pytest.raises(ValueError):
        # A tiny FFT (small N, large eta) yields a narrow log-strike grid.
        carr_madan_bs_call(100.0, 1.0e6, 1.0, 0.05, 0.2, N=64, eta=1.0)


def test_cos_bs_put_call_parity() -> None:
    """COS call prices satisfy put-call parity via the analytical put."""
    from src.analytical import black_scholes_put

    S, K, T, r, sigma = 100.0, 105.0, 1.0, 0.05, 0.25
    call = cos_bs_call(S, K, T, r, sigma)
    put = float(black_scholes_put(S, K, T, r, sigma))
    # C - P = S - K e^{-rT}
    assert call - put == pytest.approx(S - K * np.exp(-r * T), abs=1e-3)
