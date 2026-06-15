"""
Tests for the Dupire local volatility module.

The central validation is a closed-form round trip: a Black-Scholes call
surface generated with a single constant volatility sigma has, in the
continuum, a local volatility identically equal to sigma. The Dupire inversion
applied to that surface must therefore recover sigma in the well-posed interior
region, away from the deep wings and grid edges where the finite-difference
gamma term collapses and the inversion is ill-conditioned.
"""

import numpy as np
import pytest

from src.analytical import black_scholes_call
from src.local_volatility import build_bs_call_surface, dupire_local_vol
from src.utils import set_seed

# Shared market / grid configuration for the round-trip checks.
SPOT = 100.0
RATE = 0.03
SIGMA = 0.20
K_GRID = np.linspace(60.0, 160.0, 81)
T_GRID = np.linspace(0.1, 2.0, 40)


def _interior_window(mask: np.ndarray) -> np.ndarray:
    """
    Boolean mask selecting the well-posed, near-the-money interior region.

    Excludes a band of grid edges (where one-sided finite differences degrade)
    and the deep in/out-of-the-money strikes (where d^2C/dK^2 -> 0).
    """
    interior = np.zeros_like(mask, dtype=bool)
    interior[5:-5, 2:-2] = True
    near_money = (K_GRID[:, None] > 0.8 * SPOT) & (K_GRID[:, None] < 1.3 * SPOT)
    return mask & interior & near_money


def test_build_surface_matches_black_scholes():
    """The helper surface must equal the vectorized Black-Scholes prices."""
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, RATE, SIGMA)
    assert surface.shape == (K_GRID.size, T_GRID.size)

    # Spot-check a few (strike, maturity) cells against the analytical formula.
    for i in (10, 40, 70):
        for j in (3, 20, 35):
            expected = black_scholes_call(SPOT, K_GRID[i], T_GRID[j], RATE, SIGMA)
            assert surface[i, j] == pytest.approx(float(expected), rel=1e-12, abs=1e-12)


def test_dupire_round_trip_recovers_constant_sigma():
    """
    Round trip: invert a flat sigma=0.2 BS surface and recover sigma_loc ~ 0.2
    in the well-posed interior (within ~0.02), per Dupire (1994).
    """
    set_seed(0)  # deterministic, though the path here is purely numerical
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, RATE, SIGMA)
    local_vol, valid = dupire_local_vol(surface, SPOT, K_GRID, T_GRID, RATE)

    window = _interior_window(valid)
    assert window.sum() > 100  # the interior region must be non-trivial

    recovered = local_vol[window]
    assert np.all(np.isfinite(recovered))

    # Pointwise and aggregate accuracy in the interior.
    assert np.max(np.abs(recovered - SIGMA)) < 0.02
    assert recovered.mean() == pytest.approx(SIGMA, abs=5e-3)


def test_dupire_round_trip_other_sigma():
    """The recovery is not tuned to a single sigma; check a second value."""
    sigma2 = 0.35
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, RATE, sigma2)
    local_vol, valid = dupire_local_vol(surface, SPOT, K_GRID, T_GRID, RATE)

    window = _interior_window(valid)
    recovered = local_vol[window]
    assert recovered.size > 100
    assert np.max(np.abs(recovered - sigma2)) < 0.02


def test_output_finite_and_nonnegative_where_defined():
    """Every value flagged valid must be finite and non-negative."""
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, RATE, SIGMA)
    local_vol, valid = dupire_local_vol(surface, SPOT, K_GRID, T_GRID, RATE)

    # Wherever valid, the volatility is a real, finite, non-negative number.
    assert np.all(np.isfinite(local_vol[valid]))
    assert np.all(local_vol[valid] >= 0.0)

    # Wherever not valid, the output is NaN (undefined), never a bogus number.
    assert np.all(np.isnan(local_vol[~valid]))

    # The mask is exactly the finiteness pattern of the output.
    assert np.array_equal(valid, np.isfinite(local_vol))


def test_zero_rate_pure_diffusion():
    """With r = 0 the numerator reduces to dC/dT; recovery must still hold."""
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, 0.0, SIGMA)
    local_vol, valid = dupire_local_vol(surface, SPOT, K_GRID, T_GRID, 0.0)

    window = _interior_window(valid)
    recovered = local_vol[window]
    assert recovered.size > 100
    assert np.max(np.abs(recovered - SIGMA)) < 0.02


def test_denominator_guard_masks_ill_conditioned_region():
    """
    A near-constant surface (degenerate gamma) must not produce spurious
    finite values: the tiny-denominator guard should mask it out as NaN.
    """
    n_K, n_T = K_GRID.size, T_GRID.size
    # An affine-in-strike surface has d^2C/dK^2 == 0 everywhere, so the
    # denominator is identically zero and the inversion is undefined.
    flat = np.tile(np.linspace(40.0, 1.0, n_K)[:, None], (1, n_T))
    local_vol, valid = dupire_local_vol(flat, SPOT, K_GRID, T_GRID, RATE)

    assert not np.any(valid)
    assert np.all(np.isnan(local_vol))


def test_input_validation():
    """Shape mismatches between the surface and the grids are rejected."""
    surface = build_bs_call_surface(SPOT, K_GRID, T_GRID, RATE, SIGMA)

    with pytest.raises(ValueError):
        dupire_local_vol(surface, SPOT, K_GRID[:-1], T_GRID, RATE)
    with pytest.raises(ValueError):
        dupire_local_vol(surface, SPOT, K_GRID, T_GRID[:-1], RATE)
    with pytest.raises(ValueError):
        dupire_local_vol(surface[:, 0], SPOT, K_GRID, T_GRID, RATE)
