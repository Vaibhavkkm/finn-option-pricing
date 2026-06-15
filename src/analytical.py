# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Analytical Black-Scholes Solution Module

Closed-form solutions for European option pricing and Greeks.
Functions are vectorized for efficient grid evaluation.
"""

from typing import Tuple, Union

import numpy as np
from scipy.stats import norm

ArrayLike = Union[float, np.ndarray]


def _d1(S: ArrayLike, K: float, T: ArrayLike, r: float, sigma: float) -> ArrayLike:
    """Calculate d1 parameter in Black-Scholes formula."""
    T = np.maximum(T, 1e-10)  # avoid division by zero
    # Clamp S away from 0 so log(S/K) stays finite at the S=0 boundary; the
    # caller masks those points anyway, but this avoids spurious -inf warnings.
    S = np.maximum(S, 1e-300)
    return (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def _d2(S: ArrayLike, K: float, T: ArrayLike, r: float, sigma: float) -> ArrayLike:
    """Calculate d2 parameter in Black-Scholes formula."""
    return _d1(S, K, T, r, sigma) - sigma * np.sqrt(np.maximum(T, 1e-10))


def black_scholes_call(S: ArrayLike, K: float, T: ArrayLike, r: float, sigma: float) -> ArrayLike:
    """
    European call option price using Black-Scholes formula.
    
    Formula: C = S * N(d1) - K * exp(-rT) * N(d2)
    
    Parameters:
        S: stock price (can be scalar or array)
        K: strike price
        T: time to maturity
        r: risk-free rate
        sigma: volatility
    
    Returns:
        call option price(s)
    """
    S = np.asarray(S)
    T = np.asarray(T)
    
    call = np.zeros_like(S, dtype=float)
    
    # at maturity, payoff is max(S-K, 0)
    at_maturity = T <= 1e-10
    if np.any(at_maturity):
        call = np.where(at_maturity, np.maximum(S - K, 0), call)
    
    # before maturity, use BS formula
    before_maturity = ~at_maturity
    if np.any(before_maturity):
        d1 = _d1(S, K, T, r, sigma)
        d2 = _d2(S, K, T, r, sigma)
        bs_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        call = np.where(before_maturity, bs_price, call)
    
    return call


def black_scholes_put(S: ArrayLike, K: float, T: ArrayLike, r: float, sigma: float) -> ArrayLike:
    """
    European put option price using Black-Scholes formula.
    
    Formula: P = K * exp(-rT) * N(-d2) - S * N(-d1)
    Uses put-call parity: P = C - S + K*exp(-rT)
    
    Parameters:
        S: stock price (can be scalar or array)
        K: strike price
        T: time to maturity
        r: risk-free rate
        sigma: volatility
    
    Returns:
        put option price(s)
    """
    S = np.asarray(S)
    T = np.asarray(T)
    
    put = np.zeros_like(S, dtype=float)
    
    # at maturity, payoff is max(K-S, 0)
    at_maturity = T <= 1e-10
    if np.any(at_maturity):
        put = np.where(at_maturity, np.maximum(K - S, 0), put)
    
    # before maturity
    before_maturity = ~at_maturity
    if np.any(before_maturity):
        d1 = _d1(S, K, T, r, sigma)
        d2 = _d2(S, K, T, r, sigma)
        bs_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
        put = np.where(before_maturity, bs_price, put)
    
    return put


def greeks(S: ArrayLike, K: float, T: ArrayLike, r: float, sigma: float, 
           option_type: str = "call") -> dict:
    """
    Compute all option Greeks (sensitivities).
    
    Greeks measure how option price changes with parameters:
        Delta: dV/dS (stock price sensitivity)
        Gamma: d²V/dS² (delta sensitivity)
        Theta: dV/dt (time decay, per day)
        Vega: dV/dσ (volatility sensitivity, per 1%)
        Rho: dV/dr (interest rate sensitivity, per 1%)
    
    Parameters:
        S: stock price
        K: strike price
        T: time to maturity
        r: risk-free rate
        sigma: volatility
        option_type: "call" or "put"
    
    Returns:
        dict with keys: delta, gamma, theta, vega, rho
    """
    S = np.asarray(S)
    T = np.asarray(T)
    T_safe = np.maximum(T, 1e-10)
    
    d1 = _d1(S, K, T_safe, r, sigma)
    d2 = _d2(S, K, T_safe, r, sigma)
    
    sqrt_T = np.sqrt(T_safe)
    exp_rT = np.exp(-r * T_safe)
    pdf_d1 = norm.pdf(d1)
    
    # gamma and vega are same for call and put
    gamma = pdf_d1 / (S * sigma * sqrt_T)
    vega = S * sqrt_T * pdf_d1 / 100  # per 1% vol change
    
    if option_type.lower() == "call":
        delta = norm.cdf(d1)
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_T) 
                 - r * K * exp_rT * norm.cdf(d2)) / 365  # per day
        rho = K * T_safe * exp_rT * norm.cdf(d2) / 100  # per 1% rate change
    else:
        delta = norm.cdf(d1) - 1
        theta = (-(S * pdf_d1 * sigma) / (2 * sqrt_T) 
                 + r * K * exp_rT * norm.cdf(-d2)) / 365
        rho = -K * T_safe * exp_rT * norm.cdf(-d2) / 100
    
    return {
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": rho
    }


def option_price_grid(S_range: Tuple[float, float], t_range: Tuple[float, float],
                      K: float, r: float, sigma: float, T_maturity: float,
                      n_S: int = 100, n_t: int = 100, 
                      option_type: str = "call") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate option prices over a 2D grid of (S, t) values.
    
    Creates a meshgrid and computes analytical price at each point.
    Useful for creating surface plots and comparing with FINN.
    
    Parameters:
        S_range: (S_min, S_max) stock price range
        t_range: (t_min, t_max) time range
        K: strike price
        r: risk-free rate
        sigma: volatility
        T_maturity: maturity time (for computing time-to-maturity)
        n_S: number of stock price points
        n_t: number of time points
        option_type: "call" or "put"
    
    Returns:
        S_grid: 2D array of stock prices
        t_grid: 2D array of times
        V_grid: 2D array of option prices
    """
    S = np.linspace(S_range[0], S_range[1], n_S)
    t = np.linspace(t_range[0], t_range[1], n_t)
    S_grid, t_grid = np.meshgrid(S, t, indexing='ij')
    
    # time to maturity = T - t
    T = T_maturity - t_grid
    
    if option_type.lower() == "call":
        V_grid = black_scholes_call(S_grid, K, T, r, sigma)
    else:
        V_grid = black_scholes_put(S_grid, K, T, r, sigma)
    
    return S_grid, t_grid, V_grid


if __name__ == "__main__":
    # quick verification
    K, r, sigma, T = 100, 0.05, 0.2, 1.0
    S = 100
    
    call = black_scholes_call(S, K, T, r, sigma)
    put = black_scholes_put(S, K, T, r, sigma)
    
    print(f"ATM Call (S=K={K}): ${call:.4f}")
    print(f"ATM Put (S=K={K}): ${put:.4f}")
    print(f"Put-Call Parity Check: {call - put:.4f} vs {S - K*np.exp(-r*T):.4f}")
    
    # test greeks
    g = greeks(S, K, T, r, sigma, "call")
    print("\nGreeks for ATM Call:")
    print(f"  Delta: {g['delta']:.4f}")
    print(f"  Gamma: {g['gamma']:.4f}")
    print(f"  Theta: {g['theta']:.4f} (per day)")
    print(f"  Vega:  {g['vega']:.4f} (per 1% vol)")
    print(f"  Rho:   {g['rho']:.4f} (per 1% rate)")
