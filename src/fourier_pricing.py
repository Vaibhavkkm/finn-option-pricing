# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Fourier-Transform Option Pricing Benchmarks

This module collects the two work-horse Fourier-transform engines that are used
throughout the quantitative-finance literature as fast, high-accuracy reference
prices for European options. Both methods exploit the fact that, for a great
many models, the characteristic function of the log-asset price is known in
closed form even when the density (and hence the price) is not.

Theory
------
Let ``x = ln(S_T)`` be the terminal log-price and let
``phi(u) = E[exp(i u x)]`` be its (risk-neutral) characteristic function. A
European call with strike ``K`` and maturity ``T`` has the risk-neutral price

    C = e^{-rT} * E[(S_T - K)^+].

Two complementary ways to recover ``C`` from ``phi`` are implemented here.

* **COS method** (Fang & Oosterlee, 2008). The density is approximated by a
  cosine (Fourier-cosine) series on a truncated interval ``[a, b]``; the series
  coefficients are read directly off ``phi`` evaluated at the grid frequencies
  ``k*pi/(b-a)``. The payoff is integrated analytically against the cosine
  basis, giving spectral (often exponential) convergence in the number of terms
  ``N`` for smooth densities. This is the method of choice for Heston and other
  affine models.

* **Carr-Madan FFT** (Carr & Madan, 1999). The (undiscounted) call price is not
  square-integrable in log-strike, so it is multiplied by a damping factor
  ``exp(alpha * k)`` with ``alpha > 0``; the Fourier transform of the damped
  price is an explicit function of ``phi``, and a single FFT returns prices on a
  whole grid of strikes simultaneously.

Both engines are validated in the accompanying test-suite against the
closed-form Black-Scholes price and against the semi-analytical Heston price.

References
----------
Carr, P. and Madan, D. (1999). Option valuation using the fast Fourier
transform. *Journal of Computational Finance*, 2(4), 61-73.

Fang, F. and Oosterlee, C. W. (2008). A novel pricing method for European
options based on Fourier-cosine series expansions. *SIAM Journal on Scientific
Computing*, 31(2), 826-848.

Heston, S. L. (1993). A closed-form solution for options with stochastic
volatility with applications to bond and currency options. *Review of
Financial Studies*, 6(2), 327-343.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .heston_analytical import heston_characteristic_function

__all__ = [
    "cos_bs_call",
    "cos_heston_call",
    "carr_madan_bs_call",
]


# ---------------------------------------------------------------------------
# Characteristic functions of the log-price x = ln(S_T)
# ---------------------------------------------------------------------------

def _gbm_log_cf(u: np.ndarray, S: float, T: float, r: float, sigma: float) -> np.ndarray:
    """
    Characteristic function of ``x = ln(S_T)`` under geometric Brownian motion.

    Under the risk-neutral measure ``x`` is normal with mean
    ``mu = ln(S) + (r - sigma^2/2) T`` and variance ``sigma^2 T``, so

        phi(u) = exp(i u mu - 0.5 sigma^2 T u^2).

    Parameters
    ----------
    u : numpy.ndarray
        Real evaluation frequencies.
    S : float
        Current spot price.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.

    Returns
    -------
    numpy.ndarray
        Complex characteristic-function values ``phi(u)``.
    """
    mu = np.log(S) + (r - 0.5 * sigma**2) * T
    return np.exp(1j * u * mu - 0.5 * sigma**2 * T * u**2)


def _heston_log_cf(
    u: np.ndarray,
    S: float,
    tau: float,
    r: float,
    v: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
) -> np.ndarray:
    """
    Characteristic function of ``x = ln(S_tau)`` under the Heston model.

    This delegates to :func:`src.heston_analytical.heston_characteristic_function`
    (the "little Heston trap" stable formulation of Albrecher et al., 2007) so
    that the COS engine and the semi-analytical integrator share *exactly* the
    same characteristic function. That reference implementation already folds
    the ``exp(i u ln S)`` and the ``r`` drift terms into ``phi``, hence the
    returned object is the CF of the log-price level (not of ``ln(S_tau/S)``).

    Parameters
    ----------
    u : numpy.ndarray
        Real evaluation frequencies.
    S, tau, r, v, kappa, theta, sigma, rho : float
        Standard Heston parameters; ``v`` is the *variance* (not volatility),
        ``tau`` is the time to maturity.

    Returns
    -------
    numpy.ndarray
        Complex characteristic-function values ``phi(u)``.
    """
    u = np.asarray(u, dtype=float)
    out = np.empty(u.shape, dtype=complex)
    flat = u.ravel()
    res = out.ravel()
    for idx, phi in enumerate(flat):
        res[idx] = heston_characteristic_function(
            complex(phi), S, v, tau, r, kappa, theta, sigma, rho
        )
    return out


# ---------------------------------------------------------------------------
# COS method (Fang & Oosterlee, 2008)
# ---------------------------------------------------------------------------

def _cos_call_from_cf(
    cf: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    K: float,
    r: float,
    T: float,
    x0_term: complex,
    N: int,
) -> float:
    """
    Generic COS-series call price given the characteristic function of ``ln S_T``.

    Implements equations (22)-(26) of Fang & Oosterlee (2008). The density on
    ``[a, b]`` is expanded in a cosine series whose coefficients are
    ``A_k = (2/(b-a)) Re[ phi(k pi/(b-a)) * exp(-i k pi a/(b-a)) ]`` and the
    payoff coefficients ``V_k`` for a call are the closed-form ``chi`` / ``psi``
    integrals below. The first term of the sum carries the usual ``1/2`` weight.

    Parameters
    ----------
    cf : callable
        ``cf(u)`` returns the characteristic function of ``ln S_T`` at real
        frequencies ``u``. When ``phi`` already contains the ``exp(i u ln S)``
        factor (as the Heston reference does), pass ``x0_term = 0``; otherwise
        pass ``x0_term`` equal to the centring point so the series is evaluated
        about it.
    a, b : float
        Truncation interval for the log-price (already absolute, in ``ln S``).
    K : float
        Strike price.
    r : float
        Risk-free rate.
    T : float
        Time to maturity.
    x0_term : complex
        Additional ``exp(i u * x0_term)`` shift applied to ``phi`` (see above).
    N : int
        Number of cosine terms.

    Returns
    -------
    float
        The COS-series European call price.
    """
    k = np.arange(N)
    u = k * np.pi / (b - a)

    # Density (Fourier-cosine) terms. The standard COS price is
    #   C = e^{-rT} sum_k' Re[phi(u_k) exp(i u_k (x0 - a))] V_k,
    # where the prime halves the k = 0 term and the (2/(b-a)) prefactor of the
    # density coefficients is carried inside V_k (see _call_payoff_coefficients).
    phi = cf(u)
    F_k = np.real(phi * np.exp(1j * u * (x0_term - a)))
    F_k[0] *= 0.5  # first term half-weighted

    # Payoff coefficients V_k for a call, integrated over the in-the-money
    # region [ln K, b] directly in absolute log-price coordinates x = ln S_T.
    V_k = _call_payoff_coefficients(a, b, K, k)

    price = np.exp(-r * T) * np.sum(F_k * V_k)
    return float(price)


def _call_payoff_coefficients(a: float, b: float, K: float, k: np.ndarray) -> np.ndarray:
    """
    Closed-form cosine coefficients of a call payoff (Fang & Oosterlee eq. 22-24).

    Working directly in absolute log-price ``x = ln S_T``, the call payoff
    ``(e^x - K)^+`` is non-zero on ``[ln K, b]``. Expanding it on the cosine
    basis ``cos(k pi (x - a)/(b - a))`` gives
    ``V_k = (2/(b-a)) (chi_k(ln K, b) - K * psi_k(ln K, b))`` where ``chi`` and
    ``psi`` are the standard analytic integrals of ``e^x cos(...)`` and
    ``cos(...)``.

    Parameters
    ----------
    a, b : float
        Truncation interval (absolute log-price coordinates).
    K : float
        Strike price.
    k : numpy.ndarray
        Integer mode indices ``0 .. N-1``.

    Returns
    -------
    numpy.ndarray
        Payoff coefficients ``V_k``.
    """
    c, d = np.log(K), b  # call is in the money for x in [ln K, b]
    bma = b - a
    omega = k * np.pi / bma

    # chi_k = integral_c^d e^x cos(omega (x - a)) dx  (analytic)
    chi = (1.0 / (1.0 + omega**2)) * (
        np.cos(omega * (d - a)) * np.exp(d)
        - np.cos(omega * (c - a)) * np.exp(c)
        + omega * np.sin(omega * (d - a)) * np.exp(d)
        - omega * np.sin(omega * (c - a)) * np.exp(c)
    )

    # psi_k = integral_c^d cos(omega (x - a)) dx  (analytic; k=0 handled separately)
    psi = np.empty_like(chi)
    psi[1:] = (np.sin(omega[1:] * (d - a)) - np.sin(omega[1:] * (c - a))) / omega[1:]
    psi[0] = d - c

    return (2.0 / bma) * (chi - K * psi)


def cos_bs_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    N: int = 256,
    L: float = 10.0,
) -> float:
    """
    Price a European call under Black-Scholes with the COS method.

    The truncation interval follows Fang & Oosterlee (2008, sec. 5):
    ``[a, b] = c1 +/- L sqrt(c2)`` built from the cumulants of ``ln S_T``,
    ``c1 = ln S + (r - sigma^2/2) T`` and ``c2 = sigma^2 T``. Because the
    Black-Scholes density is Gaussian (analytic and exponentially decaying), the
    COS series converges spectrally and a few hundred terms reach machine-level
    agreement with the closed-form price.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    N : int, optional
        Number of cosine terms (default 256).
    L : float, optional
        Truncation width in standard deviations (default 10).

    Returns
    -------
    float
        European call price.
    """
    if T <= 1e-12:
        return float(max(S - K, 0.0))

    c1 = np.log(S) + (r - 0.5 * sigma**2) * T
    c2 = sigma**2 * T
    a = c1 - L * np.sqrt(c2)
    b = c1 + L * np.sqrt(c2)

    def cf(u: np.ndarray) -> np.ndarray:
        return _gbm_log_cf(u, S, T, r, sigma)

    # _gbm_log_cf already carries exp(i u ln S) inside mu, so no extra shift.
    return _cos_call_from_cf(cf, a, b, K, r, T, x0_term=0.0, N=N)


def cos_heston_call(
    S: float,
    K: float,
    tau: float,
    r: float,
    v: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    N: int = 256,
    L: float = 12.0,
) -> float:
    """
    Price a European call under the Heston model with the COS method.

    The truncation interval is built from the analytic cumulants of the Heston
    log-price (Fang & Oosterlee, 2008, Table 11): the first cumulant is the
    risk-neutral drift ``ln S + r tau`` plus the variance-mean-reversion term,
    and the second cumulant collects the stochastic-volatility contributions.
    Using the model cumulants (rather than a crude Gaussian proxy) keeps ``L``
    modest while still bracketing the heavy tails induced by ``rho`` and the
    vol-of-vol.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    tau : float
        Time to maturity.
    r : float
        Risk-free rate.
    v : float
        Current variance (``v = sigma_spot^2``, *not* the volatility).
    kappa : float
        Mean-reversion speed of the variance.
    theta : float
        Long-run variance.
    sigma : float
        Volatility of variance ("vol of vol").
    rho : float
        Correlation between the spot and variance Brownian motions.
    N : int, optional
        Number of cosine terms (default 256).
    L : float, optional
        Truncation width in standard deviations (default 12).

    Returns
    -------
    float
        European call price.
    """
    if tau <= 1e-12:
        return float(max(S - K, 0.0))

    # Heston cumulants of the log-price (Fang & Oosterlee 2008, Table 11).
    e_kt = np.exp(-kappa * tau)
    c1 = (
        np.log(S)
        + r * tau
        + (1.0 - e_kt) * (theta - v) / (2.0 * kappa)
        - 0.5 * theta * tau
    )
    c2 = (1.0 / (8.0 * kappa**3)) * (
        sigma * tau * kappa * e_kt * (v - theta) * (8.0 * kappa * rho - 4.0 * sigma)
        + kappa * rho * sigma * (1.0 - e_kt) * (16.0 * theta - 8.0 * v)
        + 2.0 * theta * kappa * tau * (-4.0 * kappa * rho * sigma + sigma**2 + 4.0 * kappa**2)
        + sigma**2 * ((theta - 2.0 * v) * e_kt**2 + theta * (6.0 * e_kt - 7.0) + 2.0 * v)
        + 8.0 * kappa**2 * (v - theta) * (1.0 - e_kt)
    )
    width = L * np.sqrt(abs(c2))
    a = c1 - width
    b = c1 + width

    def cf(u: np.ndarray) -> np.ndarray:
        return _heston_log_cf(u, S, tau, r, v, kappa, theta, sigma, rho)

    # The reference Heston CF already contains exp(i u ln S), so x0_term = 0.
    return _cos_call_from_cf(cf, a, b, K, r, tau, x0_term=0.0, N=N)


# ---------------------------------------------------------------------------
# Carr-Madan FFT (Carr & Madan, 1999)
# ---------------------------------------------------------------------------

def carr_madan_bs_call(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    alpha: float = 1.5,
    N: int = 4096,
    eta: float = 0.25,
) -> float:
    """
    Price a European call under Black-Scholes with the Carr-Madan FFT.

    Following Carr & Madan (1999), the damped call price ``c_T(k) =
    exp(alpha k) C(k)`` (with ``k = ln K`` the log-strike) has Fourier transform

        psi(v) = e^{-rT} phi(v - (alpha + 1) i) /
                 (alpha^2 + alpha - v^2 + i (2 alpha + 1) v),

    where ``phi`` is the characteristic function of ``ln S_T``. A single FFT on
    the frequency grid ``v_j = eta j`` returns the call on a log-strike grid
    ``k_u = -b + lambda u`` with ``lambda = 2 pi / (N eta)`` and
    ``b = N lambda / 2``. Simpson weights are applied for accuracy, and the
    target strike is recovered by linear interpolation in log-strike.

    Parameters
    ----------
    S : float
        Current spot price.
    K : float
        Strike price.
    T : float
        Time to maturity.
    r : float
        Risk-free rate.
    sigma : float
        Volatility.
    alpha : float, optional
        Damping factor (must be > 0; default 1.5).
    N : int, optional
        FFT length, a power of two (default 4096).
    eta : float, optional
        Frequency-grid spacing (default 0.25).

    Returns
    -------
    float
        European call price at the requested strike ``K``.
    """
    if T <= 1e-12:
        return float(max(S - K, 0.0))

    lam = 2.0 * np.pi / (N * eta)         # log-strike spacing
    b = N * lam / 2.0                      # log-strike grid half-width
    v = eta * np.arange(N)                 # frequency grid v_j = eta * j

    # Characteristic function of ln S_T evaluated at v - (alpha + 1) i.
    u = v - (alpha + 1.0) * 1j
    phi = _gbm_log_cf(u, S, T, r, sigma)

    psi = np.exp(-r * T) * phi / (
        alpha**2 + alpha - v**2 + 1j * (2.0 * alpha + 1.0) * v
    )

    # Simpson weights: (eta/3)[1, 4, 2, 4, 2, ..., 4, 1].
    simpson = np.ones(N)
    simpson[1::2] = 4.0
    simpson[2::2] = 2.0
    simpson[0] = 1.0
    simpson *= eta / 3.0

    fft_input = np.exp(1j * b * v) * psi * simpson
    fft_values = np.real(np.fft.fft(fft_input))

    k_grid = -b + lam * np.arange(N)       # log-strike grid
    call_grid = np.exp(-alpha * k_grid) / np.pi * fft_values

    log_K = np.log(K)
    if log_K < k_grid[0] or log_K > k_grid[-1]:
        raise ValueError(
            "Strike K is outside the FFT log-strike grid; "
            "increase N or decrease eta."
        )
    return float(np.interp(log_K, k_grid, call_grid))


if __name__ == "__main__":
    from .analytical import black_scholes_call
    from .heston_analytical import heston_call_price

    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    print("Black-Scholes ATM call")
    print(f"  Analytical : {black_scholes_call(S, K, T, r, sigma):.6f}")
    print(f"  COS        : {cos_bs_call(S, K, T, r, sigma):.6f}")
    print(f"  Carr-Madan : {carr_madan_bs_call(S, K, T, r, sigma):.6f}")

    print("\nHeston ATM call (S=K=100, tau=1)")
    hp = heston_call_price(100.0, 100.0, 1.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.7)
    cp = cos_heston_call(100.0, 100.0, 1.0, 0.05, 0.04, 2.0, 0.04, 0.3, -0.7)
    print(f"  Semi-analytical : {hp:.6f}")
    print(f"  COS             : {cp:.6f}")
