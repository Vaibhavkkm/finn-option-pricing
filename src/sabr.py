# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
SABR Stochastic-Volatility Model

The SABR ("Stochastic Alpha-Beta-Rho") model describes the joint dynamics of a
forward rate ``F`` and its stochastic volatility ``alpha`` under the forward
measure:

    dF_t     = alpha_t * F_t^beta * dW_t^1
    dalpha_t = nu * alpha_t * dW_t^2
    d<W^1, W^2>_t = rho * dt

Closed-form pricing is not available, but Hagan, Kumar, Lesniewski and Woodward
(2002) derived a celebrated singular-perturbation expansion that maps any SABR
parameter set to an *equivalent Black-76 lognormal implied volatility*. Plugging
that implied vol into the Black-76 formula yields option prices that match the
model to leading order in maturity. The expansion reproduces the characteristic
volatility *smile* and *skew* observed in interest-rate and equity-index option
markets, which is why SABR became the market standard for interpolating and
extrapolating volatility surfaces.

The implied-vol formula has a removable singularity at the money (``F = K``):
the general expression involves ``log(F/K) / (z/x(z))`` factors that are 0/0 in
that limit. This module uses the dedicated ATM branch of Hagan et al. wherever
``F`` and ``K`` are numerically indistinguishable, so the smile is continuous
and finite through the at-the-money point.

References
----------
Hagan, P. S., Kumar, D., Lesniewski, A. S., & Woodward, D. E. (2002).
    Managing Smile Risk. Wilmott Magazine, September, 84-108.
Obloj, J. (2008). Fine-tune your smile: Correction to Hagan et al. Wilmott
    Magazine, 35, 102-104.
Black, F. (1976). The pricing of commodity contracts. Journal of Financial
    Economics, 3(1-2), 167-179.
"""

from __future__ import annotations

from typing import Union

import numpy as np
from scipy.stats import norm

ArrayLike = Union[float, np.ndarray]

# Below this relative separation between F and K we treat the strike as
# at-the-money and switch to the dedicated ATM branch of the expansion.
_ATM_TOL = 1e-7


def sabr_implied_vol(
    F: float,
    K: ArrayLike,
    T: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> ArrayLike:
    r"""
    Hagan et al. (2002) lognormal (Black-76) implied volatility for SABR.

    Implements equation (2.17a) of Hagan et al. (2002). For ``F != K`` the
    volatility is

    .. math::

        \sigma_B = \frac{\alpha}
        {(FK)^{(1-\beta)/2}\,\bigl[1 + \tfrac{(1-\beta)^2}{24}\log^2(F/K)
        + \tfrac{(1-\beta)^4}{1920}\log^4(F/K)\bigr]}
        \cdot \frac{z}{x(z)} \cdot \bigl(1 + A\,T\bigr),

    with

    .. math::

        z = \frac{\nu}{\alpha}(FK)^{(1-\beta)/2}\log(F/K), \qquad
        x(z) = \log\!\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho},

    .. math::

        A = \frac{(1-\beta)^2}{24}\frac{\alpha^2}{(FK)^{1-\beta}}
          + \frac{1}{4}\frac{\rho\beta\nu\alpha}{(FK)^{(1-\beta)/2}}
          + \frac{2 - 3\rho^2}{24}\nu^2.

    The factor ``z / x(z)`` is a removable ``0/0`` at the money; equation
    (2.18) gives the dedicated limit used when ``F`` and ``K`` are
    numerically indistinguishable.

    Parameters
    ----------
    F : float
        Forward price/rate of the underlying. Must be positive.
    K : float or numpy.ndarray
        Strike(s). Must be positive. Arrays are evaluated elementwise.
    T : float
        Time to maturity in years. Must be positive.
    alpha : float
        Initial volatility ``alpha_0`` (> 0).
    beta : float
        Elasticity / CEV exponent in ``[0, 1]``.
    rho : float
        Correlation between the forward and its volatility, in ``(-1, 1)``.
    nu : float
        Volatility of volatility ("vol-of-vol"), ``>= 0``.

    Returns
    -------
    float or numpy.ndarray
        The Black-76 lognormal implied volatility for each strike. The return
        type mirrors ``K`` (scalar in, scalar out).

    Notes
    -----
    As ``nu -> 0`` and ``beta -> 1`` the expansion collapses to the flat
    lognormal limit ``sigma_B -> alpha`` for every strike, which is used as a
    correctness check in the test-suite.
    """
    if F <= 0.0:
        raise ValueError("F must be positive.")
    if T <= 0.0:
        raise ValueError("T must be positive.")
    if alpha <= 0.0:
        raise ValueError("alpha must be positive.")
    if not -1.0 < rho < 1.0:
        raise ValueError("rho must lie strictly in (-1, 1).")
    if nu < 0.0:
        raise ValueError("nu must be non-negative.")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must lie in [0, 1].")

    K_arr = np.asarray(K, dtype=float)
    scalar_input = K_arr.ndim == 0
    K_arr = np.atleast_1d(K_arr)
    if np.any(K_arr <= 0.0):
        raise ValueError("K must be positive.")

    one_m_beta = 1.0 - beta
    # (F K)^((1-beta)/2) and log(F/K) are shared by both branches.
    fk_pow = (F * K_arr) ** (one_m_beta / 2.0)
    log_fk = np.log(F / K_arr)

    # z and x(z); for ATM strikes z -> 0 and z/x(z) -> 1.
    z = (nu / alpha) * fk_pow * log_fk
    sqrt_term = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    # x(z) = log((sqrt(1 - 2 rho z + z^2) + z - rho) / (1 - rho))
    x_z = np.log((sqrt_term + z - rho) / (1.0 - rho))

    # z / x(z) with the removable z -> 0 limit (== 1) inserted where needed.
    # Using a 2nd-order series guards against catastrophic cancellation for the
    # small-but-nonzero z that sit just outside the ATM tolerance band.
    atm = np.abs(log_fk) < _ATM_TOL
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.abs(z) < 1e-12, 1.0, z / x_z)
    # Series fallback: z/x(z) ~ 1 + (rho/2) z + ((2 - 3 rho^2)/12) z^2.
    series = 1.0 + 0.5 * rho * z + ((2.0 - 3.0 * rho * rho) / 12.0) * z * z
    ratio = np.where(np.abs(z) < 1e-6, series, ratio)

    # Denominator polynomial in log(F/K) (eq. 2.17a numerator expansion).
    denom = fk_pow * (
        1.0
        + (one_m_beta**2 / 24.0) * log_fk**2
        + (one_m_beta**4 / 1920.0) * log_fk**4
    )

    # Time-dependent correction term A (same for ATM and non-ATM branch when
    # written in terms of (F K)).
    fk_1mb = (F * K_arr) ** one_m_beta
    A = (
        (one_m_beta**2 / 24.0) * (alpha**2 / fk_1mb)
        + 0.25 * (rho * beta * nu * alpha) / fk_pow
        + ((2.0 - 3.0 * rho**2) / 24.0) * nu**2
    )

    vol = (alpha / denom) * ratio * (1.0 + A * T)

    # ATM branch (eq. 2.18): F = K, so fk_pow = F^(1-beta), log_fk = 0,
    # z = 0 -> ratio = 1, denom = F^(1-beta). This is exactly the limit of the
    # general formula, but we compute it directly to avoid 0/0 round-off.
    if np.any(atm):
        f_pow = F**one_m_beta
        A_atm = (
            (one_m_beta**2 / 24.0) * (alpha**2 / (F ** (2.0 * one_m_beta)))
            + 0.25 * (rho * beta * nu * alpha) / f_pow
            + ((2.0 - 3.0 * rho**2) / 24.0) * nu**2
        )
        vol_atm = (alpha / f_pow) * (1.0 + A_atm * T)
        vol = np.where(atm, vol_atm, vol)

    if scalar_input:
        return float(vol[0])
    return vol


def sabr_call_price(
    F: float,
    K: ArrayLike,
    T: float,
    r: float,
    alpha: float,
    beta: float,
    rho: float,
    nu: float,
) -> ArrayLike:
    r"""
    Black-76 European call price using the SABR implied volatility.

    The forward-measure Black-76 formula discounts a Black-Scholes-style
    payoff written in forward terms:

    .. math::

        C = e^{-rT}\,[\,F\,N(d_1) - K\,N(d_2)\,], \qquad
        d_{1,2} = \frac{\log(F/K) \pm \tfrac12 \sigma_B^2 T}{\sigma_B\sqrt{T}},

    where ``sigma_B`` is the SABR-implied lognormal volatility from
    :func:`sabr_implied_vol`. At ``T = 0`` (or ``sigma_B sqrt(T) -> 0``) the
    price collapses to the discounted intrinsic value ``e^{-rT} max(F - K, 0)``.

    Parameters
    ----------
    F : float
        Forward price/rate of the underlying. Must be positive.
    K : float or numpy.ndarray
        Strike(s). Must be positive.
    T : float
        Time to maturity in years. Must be positive.
    r : float
        Continuously compounded risk-free / discount rate.
    alpha : float
        Initial volatility ``alpha_0`` (> 0).
    beta : float
        Elasticity / CEV exponent in ``[0, 1]``.
    rho : float
        Correlation in ``(-1, 1)``.
    nu : float
        Volatility of volatility (>= 0).

    Returns
    -------
    float or numpy.ndarray
        Discounted Black-76 call price(s); type mirrors ``K``.
    """
    if T <= 0.0:
        raise ValueError("T must be positive.")

    K_arr = np.asarray(K, dtype=float)
    scalar_input = K_arr.ndim == 0
    K_arr = np.atleast_1d(K_arr)

    sigma = np.atleast_1d(sabr_implied_vol(F, K_arr, T, alpha, beta, rho, nu))
    disc = np.exp(-r * T)

    sqrt_T = np.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T

    # Guard the degenerate zero-vol case -> discounted intrinsic value.
    tiny = vol_sqrt_T < 1e-14
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K_arr) + 0.5 * sigma**2 * T) / vol_sqrt_T
        d2 = d1 - vol_sqrt_T
        price = disc * (F * norm.cdf(d1) - K_arr * norm.cdf(d2))

    intrinsic = disc * np.maximum(F - K_arr, 0.0)
    price = np.where(tiny, intrinsic, price)

    if scalar_input:
        return float(price[0])
    return price


if __name__ == "__main__":  # pragma: no cover
    # Quick sanity check: an at-the-money equity-style smile.
    F0, T0, r0 = 100.0, 1.0, 0.02
    alpha0, beta0, rho0, nu0 = 0.20, 0.7, -0.30, 0.40

    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    vols = sabr_implied_vol(F0, strikes, T0, alpha0, beta0, rho0, nu0)
    prices = sabr_call_price(F0, strikes, T0, r0, alpha0, beta0, rho0, nu0)

    print("SABR equivalent Black-76 smile (F=100, T=1y)")
    print(f"{'K':>8} {'impl vol':>10} {'call':>10}")
    for k, v, p in zip(strikes, vols, prices):
        print(f"{k:8.1f} {v:10.4f} {p:10.4f}")

    atm = sabr_implied_vol(F0, F0, T0, alpha0, beta0, rho0, nu0)
    near = sabr_implied_vol(F0, F0 * (1 + 1e-5), T0, alpha0, beta0, rho0, nu0)
    print(f"\nATM continuity: |vol(K=F) - vol(K=F(1+1e-5))| = {abs(atm - near):.2e}")
