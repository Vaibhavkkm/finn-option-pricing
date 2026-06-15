# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Heston Model Semi-Analytical Solution

Uses the characteristic function approach for European option pricing
under the Heston stochastic volatility model.

Reference: Heston, S. (1993). A Closed-Form Solution for Options with 
Stochastic Volatility with Applications to Bond and Currency Options.
"""

import warnings
from typing import Optional, Tuple

import numpy as np
from scipy.integrate import quad


def heston_characteristic_function(
    phi: complex,
    S: float,
    v: float,
    tau: float,  # time to maturity
    r: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float
) -> complex:
    """
    Compute the Heston characteristic function.
    
    Uses the formulation from Albrecher et al. (2007) which is more
    numerically stable than the original Heston formulation.
    """
    # Complex i
    i = complex(0, 1)
    
    # Intermediate variables
    a = kappa * theta
    b = kappa
    
    # d and g (using stable formulation)
    d = np.sqrt((rho * sigma * i * phi - b)**2 + sigma**2 * (i * phi + phi**2))
    g = (b - rho * sigma * i * phi - d) / (b - rho * sigma * i * phi + d)
    
    # Avoid numerical issues
    exp_d_tau = np.exp(-d * tau)
    
    # C and D coefficients
    C = r * i * phi * tau + (a / sigma**2) * (
        (b - rho * sigma * i * phi - d) * tau - 2 * np.log((1 - g * exp_d_tau) / (1 - g))
    )
    
    D = ((b - rho * sigma * i * phi - d) / sigma**2) * ((1 - exp_d_tau) / (1 - g * exp_d_tau))
    
    # Characteristic function
    cf = np.exp(C + D * v + i * phi * np.log(S))
    
    return cf


def heston_call_price(
    S: float,
    K: float,
    tau: float,  # time to maturity
    r: float,
    v: float,    # current variance
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    integration_limit: float = 100.0
) -> float:
    """
    Compute European call price under Heston model.
    
    Uses numerical integration of the characteristic function.
    
    Parameters:
        S: current stock price
        K: strike price
        tau: time to maturity (T - t)
        r: risk-free rate
        v: current variance (NOT volatility, v = σ²)
        kappa: mean reversion speed
        theta: long-term variance
        sigma: vol of vol
        rho: correlation
    
    Returns:
        Call option price
    """
    if tau < 1e-10:
        return max(S - K, 0)
    
    i = complex(0, 1)
    
    def integrand_P1(phi):
        """Integrand for P1 (probability S > K in stock measure)."""
        cf = heston_characteristic_function(
            phi - i, S, v, tau, r, kappa, theta, sigma, rho
        )
        numerator = np.exp(-i * phi * np.log(K)) * cf
        denominator = i * phi * S * np.exp(r * tau)
        return np.real(numerator / denominator)
    
    def integrand_P2(phi):
        """Integrand for P2 (probability S > K in risk-neutral measure)."""
        cf = heston_characteristic_function(
            phi, S, v, tau, r, kappa, theta, sigma, rho
        )
        numerator = np.exp(-i * phi * np.log(K)) * cf
        denominator = i * phi
        return np.real(numerator / denominator)
    
    # Suppress integration warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P1_integral, _ = quad(integrand_P1, 0, integration_limit, limit=100)
        P2_integral, _ = quad(integrand_P2, 0, integration_limit, limit=100)
    
    P1 = 0.5 + P1_integral / np.pi
    P2 = 0.5 + P2_integral / np.pi
    
    # Call price
    call = S * P1 - K * np.exp(-r * tau) * P2
    
    return max(call, 0)  # Ensure non-negative


def heston_call_price_vectorized(
    S: np.ndarray,
    K: float,
    tau: np.ndarray,
    r: float,
    v: np.ndarray,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float
) -> np.ndarray:
    """
    Vectorized Heston call pricing for arrays of S, tau, v.
    """
    # Proper NumPy broadcasting: every input must be either length-1 or share a
    # common shape. Mismatched lengths raise a clear ValueError instead of
    # silently truncating (or crashing with an index error, as before).
    S_b, tau_b, v_b = np.broadcast_arrays(
        np.atleast_1d(S), np.atleast_1d(tau), np.atleast_1d(v)
    )
    out_shape = S_b.shape

    S_flat, tau_flat, v_flat = S_b.ravel(), tau_b.ravel(), v_b.ravel()
    prices = np.empty(S_flat.size)
    for i in range(S_flat.size):
        prices[i] = heston_call_price(
            float(S_flat[i]), K, float(tau_flat[i]), r, float(v_flat[i]),
            kappa, theta, sigma, rho
        )

    return prices.reshape(out_shape)


def heston_monte_carlo(
    S0: float,
    K: float,
    T: float,
    r: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma: float,
    rho: float,
    n_paths: int = 100000,
    n_steps: int = 252,
    seed: Optional[int] = 42
) -> Tuple[float, float]:
    """
    Monte Carlo simulation for Heston call option.

    Uses Euler-Maruyama discretization with full truncation scheme.

    Uses a local RNG (``np.random.default_rng``) so it never disturbs the
    process-global NumPy random state of the caller. Pass ``seed=None`` for
    fresh entropy.

    Returns:
        (price, standard_error)
    """
    rng = np.random.default_rng(seed)

    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    # Correlation structure
    sqrt_1_minus_rho2 = np.sqrt(1 - rho**2)

    # Initialize paths
    S = np.full(n_paths, S0)
    v = np.full(n_paths, v0)

    for _ in range(n_steps):
        # Correlated Brownian increments
        Z1 = rng.standard_normal(n_paths)
        Z2 = rho * Z1 + sqrt_1_minus_rho2 * rng.standard_normal(n_paths)
        
        # Euler-Maruyama with full truncation
        v_plus = np.maximum(v, 0)  # Truncate variance
        
        S = S * np.exp((r - 0.5 * v_plus) * dt + np.sqrt(v_plus) * sqrt_dt * Z1)
        v = v + kappa * (theta - v_plus) * dt + sigma * np.sqrt(v_plus) * sqrt_dt * Z2
    
    # Payoff
    payoff = np.maximum(S - K, 0)
    
    # Discounted price
    price = np.exp(-r * T) * np.mean(payoff)
    std_error = np.exp(-r * T) * np.std(payoff) / np.sqrt(n_paths)
    
    return price, std_error


if __name__ == "__main__":
    # Test Heston pricing
    print("=" * 60)
    print("HESTON MODEL ANALYTICAL & MC COMPARISON")
    print("=" * 60)
    
    # Parameters (typical market values)
    S = 100
    K = 100
    T = 1.0
    r = 0.05
    v0 = 0.04       # Initial variance (σ = 20%)
    kappa = 2.0     # Mean reversion speed
    theta = 0.04    # Long-term variance
    sigma = 0.3     # Vol of vol
    rho = -0.7      # Leverage effect
    
    print("\nParameters:")
    print(f"  S={S}, K={K}, T={T}, r={r}")
    print(f"  v0={v0} (σ={np.sqrt(v0)*100:.0f}%)")
    print(f"  κ={kappa}, θ={theta}, σ_v={sigma}, ρ={rho}")
    
    # Semi-analytical price
    print("\nComputing semi-analytical price...")
    price_analytical = heston_call_price(S, K, T, r, v0, kappa, theta, sigma, rho)
    print(f"  Semi-analytical: {price_analytical:.4f}")
    
    # Monte Carlo price
    print("\nComputing Monte Carlo price (100k paths)...")
    price_mc, std_err = heston_monte_carlo(
        S, K, T, r, v0, kappa, theta, sigma, rho, n_paths=100000
    )
    print(f"  Monte Carlo:     {price_mc:.4f} ± {1.96*std_err:.4f}")
    
    # Compare
    diff = abs(price_analytical - price_mc)
    print(f"\n  Difference:      {diff:.4f}")
    print(f"  Within 95% CI:   {'✅ Yes' if diff < 1.96*std_err else '❌ No'}")
