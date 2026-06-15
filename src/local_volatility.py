# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Dupire Local Volatility Module

Recovers the deterministic local volatility function sigma_loc(K, T) that is
consistent with an observed European call-price surface C(K, T). Under the
risk-neutral dynamics dS/S = r dt + sigma_loc(S, t) dW, Dupire (1994) showed
that the call surface satisfies a forward (Fokker-Planck-type) PDE in the strike
and maturity variables. Inverting that relation gives the local variance

    sigma_loc^2(K, T) = ( dC/dT + r K dC/dK ) / ( 0.5 K^2 d^2C/dK^2 ),

(zero dividend yield assumed). The denominator is proportional to the
risk-neutral probability density of the terminal spot at strike K, so it is
strictly positive for an arbitrage-free surface but collapses towards zero in
the deep in/out-of-the-money wings, where the finite-difference inversion
becomes ill-conditioned. This module evaluates the right-hand side by central
finite differences on a (K, T) grid and guards the denominator against tiny or
non-positive values.

References
----------
Dupire, B. (1994). Pricing with a Smile. Risk Magazine, 7(1), 18-20.
Gatheral, J. (2006). The Volatility Surface: A Practitioner's Guide. Wiley.
Andersen, L. and Brotherton-Ratcliffe, R. (1998). The Equity Option Volatility
    Smile: an Implicit Finite-Difference Approach. Journal of Computational
    Finance, 1(2), 5-37.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .analytical import black_scholes_call


def build_bs_call_surface(
    S: float,
    K_grid: np.ndarray,
    T_grid: np.ndarray,
    r: float,
    sigma: float,
) -> np.ndarray:
    """
    Build a Black-Scholes call-price surface for a single constant volatility.

    This is a convenience helper for testing the Dupire inversion: a flat
    (constant-sigma) Black-Scholes surface has, by construction, a local
    volatility identically equal to ``sigma`` everywhere it is well defined, so
    it provides an exact ground truth for the round-trip check.

    Parameters
    ----------
    S : float
        Current spot price.
    K_grid : numpy.ndarray
        One-dimensional array of strikes, length ``n_K``.
    T_grid : numpy.ndarray
        One-dimensional array of maturities (time to expiry), length ``n_T``.
        All entries should be strictly positive.
    r : float
        Continuously compounded risk-free rate.
    sigma : float
        Constant Black-Scholes volatility used to generate the surface.

    Returns
    -------
    numpy.ndarray
        Call-price surface of shape ``(n_K, n_T)`` where entry ``[i, j]`` is the
        Black-Scholes call price ``C(K_grid[i], T_grid[j])``.
    """
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)

    # Mesh with strikes along axis 0 and maturities along axis 1 so the returned
    # surface matches the (K, T) convention used by ``dupire_local_vol``.
    KK, TT = np.meshgrid(K_grid, T_grid, indexing="ij")
    surface = black_scholes_call(float(S), KK, TT, r, sigma)
    return np.asarray(surface, dtype=float)


def _gradient_axis(values: np.ndarray, coords: np.ndarray, axis: int) -> np.ndarray:
    """
    First derivative along ``axis`` using non-uniform central differences.

    Thin wrapper around :func:`numpy.gradient` that accepts the 1-D coordinate
    vector for the chosen axis. ``numpy.gradient`` uses second-order central
    differences in the interior and second-order one-sided differences at the
    boundaries, and correctly handles non-uniform spacing.
    """
    return np.gradient(values, coords, axis=axis, edge_order=2)


def dupire_local_vol(
    call_surface: np.ndarray,
    S: float,
    K_grid: np.ndarray,
    T_grid: np.ndarray,
    r: float,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the Dupire local volatility from a call-price surface.

    Implements the Dupire (1994) forward equation (zero dividend yield)

        sigma_loc^2(K, T) = ( dC/dT + r K dC/dK ) / ( 0.5 K^2 d^2C/dK^2 )

    where the partial derivatives are approximated by central finite differences
    on the supplied grid. The second strike derivative ``d^2C/dK^2`` is computed
    as the derivative of the first strike derivative, which keeps the scheme
    consistent on non-uniform grids.

    The denominator ``0.5 K^2 d^2C/dK^2`` is proportional to the risk-neutral
    terminal density and vanishes in the deep wings; wherever it falls at or
    below ``eps`` (in absolute value) or is non-positive, the local variance is
    undefined and reported as ``NaN`` via the returned validity mask. Negative
    local variances arising from finite-difference noise are likewise masked so
    that every finite value returned is non-negative.

    Parameters
    ----------
    call_surface : numpy.ndarray
        Call-price surface ``C(K, T)`` of shape ``(n_K, n_T)``; entry ``[i, j]``
        is the price for strike ``K_grid[i]`` and maturity ``T_grid[j]``.
    S : float
        Current spot price. Accepted for interface completeness and forward
        reference; the zero-dividend Dupire formula does not use it directly
        once the surface is supplied.
    K_grid : numpy.ndarray
        One-dimensional, strictly increasing array of strikes, length ``n_K``.
    T_grid : numpy.ndarray
        One-dimensional, strictly increasing array of maturities, length
        ``n_T``. Entries should be strictly positive.
    r : float
        Continuously compounded risk-free rate.
    eps : float, optional
        Floor on the absolute value of the denominator below which the
        inversion is treated as ill-conditioned. Defaults to ``1e-8``.

    Returns
    -------
    local_vol : numpy.ndarray
        Local volatility ``sigma_loc(K, T)`` of shape ``(n_K, n_T)``. Entries
        where the inversion is ill-conditioned or would be negative are set to
        ``NaN``.
    valid : numpy.ndarray
        Boolean mask of shape ``(n_K, n_T)`` that is ``True`` exactly where
        ``local_vol`` holds a finite, non-negative value.

    Notes
    -----
    The variable ``S`` is retained in the signature so that callers can pass the
    spot consistently with the rest of the library and so the function can be
    extended to the dividend-paying case ``(r - q) K dC/dK + q C`` without an
    interface change.
    """
    call_surface = np.asarray(call_surface, dtype=float)
    K_grid = np.asarray(K_grid, dtype=float)
    T_grid = np.asarray(T_grid, dtype=float)

    if call_surface.ndim != 2:
        raise ValueError("call_surface must be a 2-D array of shape (n_K, n_T).")
    n_K, n_T = call_surface.shape
    if K_grid.shape != (n_K,):
        raise ValueError(
            f"K_grid must have length {n_K} to match call_surface axis 0."
        )
    if T_grid.shape != (n_T,):
        raise ValueError(
            f"T_grid must have length {n_T} to match call_surface axis 1."
        )

    # First-order partials. Axis 0 is the strike direction, axis 1 maturity.
    dC_dK = _gradient_axis(call_surface, K_grid, axis=0)
    dC_dT = _gradient_axis(call_surface, T_grid, axis=1)

    # Second strike derivative as the derivative of the first strike derivative;
    # robust to non-uniform K spacing (Andersen and Brotherton-Ratcliffe 1998).
    d2C_dK2 = _gradient_axis(dC_dK, K_grid, axis=0)

    # Broadcast the strike vector across maturities to form K and K^2 factors.
    K_col = K_grid[:, None]

    numerator = dC_dT + r * K_col * dC_dK
    denominator = 0.5 * K_col**2 * d2C_dK2

    # Mask the regions where the inversion is ill-conditioned: a tiny or
    # non-positive denominator (density ~ 0 in the wings) makes the ratio
    # meaningless. Compute the ratio only where it is well posed.
    well_posed = denominator > eps

    local_var = np.full_like(call_surface, np.nan, dtype=float)
    np.divide(numerator, denominator, out=local_var, where=well_posed)

    # Finite-difference noise can push the variance slightly negative near the
    # boundaries; such points are not trustworthy, so discard them rather than
    # taking the square root of a negative number.
    valid = well_posed & np.isfinite(local_var) & (local_var >= 0.0)

    local_vol = np.full_like(call_surface, np.nan, dtype=float)
    local_vol[valid] = np.sqrt(local_var[valid])

    return local_vol, valid


if __name__ == "__main__":
    # Quick self-check: a flat 20% Black-Scholes surface must invert back to a
    # local volatility of ~0.20 in the well-posed interior region.
    S0, r0, sig0 = 100.0, 0.03, 0.20
    Ks = np.linspace(60.0, 160.0, 81)
    Ts = np.linspace(0.1, 2.0, 40)

    surface = build_bs_call_surface(S0, Ks, Ts, r0, sig0)
    loc_vol, mask = dupire_local_vol(surface, S0, Ks, Ts, r0)

    # Restrict to a near-the-money, away-from-edge interior window.
    interior = np.zeros_like(mask)
    interior[5:-5, 2:-2] = True
    window = mask & interior & (Ks[:, None] > 0.8 * S0) & (Ks[:, None] < 1.3 * S0)

    recovered = loc_vol[window]
    print(f"interior points used : {recovered.size}")
    print(f"mean recovered sigma : {recovered.mean():.4f} (target {sig0:.2f})")
    print(f"max abs error        : {np.max(np.abs(recovered - sig0)):.4f}")
