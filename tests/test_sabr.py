"""
Tests for the SABR stochastic-volatility module (``src.sabr``).

Each test pins the Hagan et al. (2002) expansion to a closed-form limit or an
existing reference rather than merely asserting that the code runs:

* ATM continuity: the dedicated ``F = K`` branch matches the limit of the
  general formula as ``K -> F`` (no 0/0 blow-up).
* Lognormal limit: ``beta = 1, nu = 0`` collapses to a flat smile at ``alpha``.
* The smile is positive and finite across a wide strike range.
* Black-76 prices are positive, monotone-decreasing in the strike, and bounded
  below by the discounted intrinsic value; the ``nu = 0, beta = 1`` price also
  matches the Black-Scholes reference in :mod:`src.analytical`.

All tests are CPU-only and deterministic.
"""

import numpy as np
import pytest

from src.analytical import black_scholes_call
from src.sabr import sabr_call_price, sabr_implied_vol
from src.utils import set_seed

set_seed(0)

# A representative equity-style parameter set used by several tests.
F = 100.0
T = 1.0
R = 0.02
ALPHA = 0.20
BETA = 0.7
RHO = -0.30
NU = 0.40


def test_atm_vol_continuity():
    """ATM branch equals the K -> F limit (no removable-singularity blow-up)."""
    vol_atm = sabr_implied_vol(F, F, T, ALPHA, BETA, RHO, NU)
    vol_near = sabr_implied_vol(F, F * (1 + 1e-5), T, ALPHA, BETA, RHO, NU)

    assert np.isfinite(vol_atm)
    assert vol_atm > 0.0
    # The two should agree to well within the perturbation size.
    assert abs(vol_atm - vol_near) < 1e-4


def test_atm_continuity_both_sides():
    """Continuity holds approaching the money from above and below."""
    vol_atm = sabr_implied_vol(F, F, T, ALPHA, BETA, RHO, NU)
    vol_up = sabr_implied_vol(F, F * (1 + 1e-5), T, ALPHA, BETA, RHO, NU)
    vol_dn = sabr_implied_vol(F, F * (1 - 1e-5), T, ALPHA, BETA, RHO, NU)

    assert abs(vol_atm - vol_up) < 1e-4
    assert abs(vol_atm - vol_dn) < 1e-4
    # The smile should be locally smooth, so the one-sided slopes match in size.
    assert abs((vol_up - vol_atm) + (vol_atm - vol_dn)) < 1e-5


def test_lognormal_limit_beta1_nu0():
    """beta = 1, nu = 0 gives a flat lognormal smile equal to alpha."""
    strikes = np.array([70.0, 85.0, 100.0, 115.0, 130.0])

    # Exact degenerate case: nu = 0, rho = 0 -> the time-correction term in the
    # Hagan expansion is identically zero, so sigma_B == alpha everywhere.
    vols = sabr_implied_vol(F, strikes, T, ALPHA, 1.0, 0.0, 0.0)
    assert np.allclose(vols, ALPHA, atol=1e-12)

    # nu -> 0 with a nonzero rho: still essentially flat at alpha.
    vols_small_nu = sabr_implied_vol(F, strikes, T, ALPHA, 1.0, RHO, 1e-8)
    assert np.allclose(vols_small_nu, ALPHA, atol=1e-6)


def test_smile_positive_and_finite():
    """The implied-vol smile is strictly positive and finite across strikes."""
    strikes = np.linspace(60.0, 160.0, 51)
    vols = sabr_implied_vol(F, strikes, T, ALPHA, BETA, RHO, NU)

    assert vols.shape == strikes.shape
    assert np.all(np.isfinite(vols))
    assert np.all(vols > 0.0)
    # Sanity bounds: a plausible smile, not a runaway value.
    assert np.all(vols < 5.0)


def test_smile_curvature_nonzero():
    """A nonzero vol-of-vol produces genuine curvature (a real smile)."""
    strikes = np.array([80.0, 100.0, 120.0])
    vols = sabr_implied_vol(F, strikes, T, ALPHA, BETA, RHO, NU)
    # Wings sit above the trough -> the smile is not flat.
    assert vols[0] != pytest.approx(vols[1], abs=1e-4)
    assert vols[2] != pytest.approx(vols[1], abs=1e-4)


def test_scalar_and_array_consistency():
    """Scalar and vectorised calls agree, and scalar input returns a float."""
    strikes = np.array([90.0, 100.0, 110.0])
    vec = sabr_implied_vol(F, strikes, T, ALPHA, BETA, RHO, NU)
    for k, v in zip(strikes, vec):
        s = sabr_implied_vol(F, float(k), T, ALPHA, BETA, RHO, NU)
        assert isinstance(s, float)
        assert s == pytest.approx(v, rel=1e-12)


def test_prices_positive_and_monotone_decreasing():
    """Call prices are positive and strictly decreasing in the strike."""
    strikes = np.linspace(60.0, 160.0, 41)
    prices = sabr_call_price(F, strikes, T, R, ALPHA, BETA, RHO, NU)

    assert np.all(np.isfinite(prices))
    assert np.all(prices > 0.0)
    # Monotone decreasing: dC/dK < 0 for a call.
    assert np.all(np.diff(prices) < 0.0)


def test_prices_respect_intrinsic_bounds():
    """disc * max(F - K, 0) <= C <= disc * F (Black-76 no-arbitrage bounds)."""
    strikes = np.linspace(60.0, 160.0, 41)
    prices = sabr_call_price(F, strikes, T, R, ALPHA, BETA, RHO, NU)
    disc = np.exp(-R * T)

    intrinsic = disc * np.maximum(F - strikes, 0.0)
    # Lower bound: discounted intrinsic value (allow a hair of round-off).
    assert np.all(prices >= intrinsic - 1e-9)
    # Upper bound: a call is never worth more than the discounted forward.
    assert np.all(prices <= disc * F + 1e-9)


def test_price_matches_black76_lognormal_limit():
    """nu = 0, beta = 1 reduces SABR to Black-76 at vol = alpha.

    Black-76 on the forward equals Black-Scholes on a spot ``S = F * e^{-rT}``,
    so we validate against the existing :func:`black_scholes_call` reference.
    """
    strikes = np.array([85.0, 100.0, 115.0])
    sabr_prices = sabr_call_price(F, strikes, T, R, ALPHA, 1.0, 0.0, 0.0)

    spot = F * np.exp(-R * T)  # forward = spot * e^{rT}
    bs_prices = black_scholes_call(spot, strikes, T, R, ALPHA)

    assert np.allclose(sabr_prices, bs_prices, atol=1e-9)


def test_atm_lognormal_vol_backbone():
    """ATM lognormal vol tracks the CEV backbone alpha / F^(1-beta)."""
    # With nu = 0 and rho = 0 the time-correction term keeps only the
    # (1-beta)^2 piece, so the ATM vol is very close to alpha / F^(1-beta).
    vol_atm = sabr_implied_vol(F, F, T, ALPHA, BETA, 0.0, 0.0)
    backbone = ALPHA / F ** (1.0 - BETA)
    assert vol_atm == pytest.approx(backbone, rel=5e-3)


def test_input_validation():
    """Out-of-domain parameters raise informative ValueErrors."""
    with pytest.raises(ValueError):
        sabr_implied_vol(-1.0, 100.0, T, ALPHA, BETA, RHO, NU)
    with pytest.raises(ValueError):
        sabr_implied_vol(F, 100.0, 0.0, ALPHA, BETA, RHO, NU)
    with pytest.raises(ValueError):
        sabr_implied_vol(F, 100.0, T, 0.0, BETA, RHO, NU)
    with pytest.raises(ValueError):
        sabr_implied_vol(F, 100.0, T, ALPHA, BETA, 1.0, NU)  # rho not in (-1,1)
    with pytest.raises(ValueError):
        sabr_implied_vol(F, -5.0, T, ALPHA, BETA, RHO, NU)  # negative strike
