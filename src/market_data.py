# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Market Data Utilities

Generate synthetic or load real market option data for calibration.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class MarketOption:
    """Single market option quote."""
    S: float        # Current stock price
    K: float        # Strike price
    T: float        # Time to maturity
    price: float    # Market price
    option_type: str = "call"


@dataclass
class MarketData:
    """Collection of market option quotes."""
    options: List[MarketOption]
    S_current: float  # Current stock price
    r: float          # Risk-free rate (assumed known)
    
    def __len__(self):
        return len(self.options)
    
    def to_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert to numpy arrays: S, K, T, prices."""
        S = np.array([o.S for o in self.options])
        K = np.array([o.K for o in self.options])
        T = np.array([o.T for o in self.options])
        prices = np.array([o.price for o in self.options])
        return S, K, T, prices


def generate_synthetic_market_data(
    S_current: float = 100.0,
    r: float = 0.05,
    true_sigma: float = 0.25,
    strikes: Optional[List[float]] = None,
    maturities: Optional[List[float]] = None,
    noise_level: float = 0.01,
    seed: Optional[int] = 42
) -> Tuple[MarketData, float]:
    """
    Generate synthetic market option prices using known volatility.
    
    This simulates what we'd get from real market data, but with a known
    true volatility for verification.
    
    Parameters:
        S_current: Current stock price
        r: Risk-free rate
        true_sigma: True volatility used to generate prices
        strikes: List of strike prices (default: around ATM)
        maturities: List of maturities (default: [0.25, 0.5, 1.0])
        noise_level: Relative noise to add (simulates bid-ask spread)
        seed: Random seed
    
    Returns:
        (MarketData, true_sigma): Market data and the true sigma for verification
    """
    from .analytical import black_scholes_call
    
    if seed is not None:
        np.random.seed(seed)
    
    if strikes is None:
        strikes = [80, 90, 95, 100, 105, 110, 120]
    
    if maturities is None:
        maturities = [0.25, 0.5, 1.0]
    
    options = []
    
    for T in maturities:
        for K in strikes:
            # Compute true price using known sigma
            true_price = black_scholes_call(S_current, K, T, r, true_sigma)
            
            # Add noise to simulate bid-ask spread
            noise = np.random.uniform(-noise_level, noise_level) * true_price
            market_price = max(true_price + noise, 0.01)  # Price must be positive
            
            options.append(MarketOption(
                S=S_current,
                K=K,
                T=T,
                price=market_price,
                option_type="call"
            ))
    
    return MarketData(options=options, S_current=S_current, r=r), true_sigma


def generate_volatility_surface_data(
    S_current: float = 100.0,
    r: float = 0.05,
    base_sigma: float = 0.20,
    vol_skew: float = 0.002,  # Volatility skew parameter
    vol_term: float = 0.01,   # Term structure parameter
    strikes: Optional[List[float]] = None,
    maturities: Optional[List[float]] = None,
    noise_level: float = 0.005,
    seed: Optional[int] = 42
) -> Tuple[MarketData, callable]:
    """
    Generate market data with a volatility surface (not constant sigma).
    
    The implied volatility varies with strike and maturity:
        σ(K, T) = base_σ + skew * (K - S_current) / S_current + term * sqrt(T)
    
    This creates realistic "smile" and term structure effects.
    
    Returns:
        (MarketData, sigma_function): Data and the true sigma surface function
    """
    from .analytical import black_scholes_call
    
    if seed is not None:
        np.random.seed(seed)
    
    if strikes is None:
        strikes = [80, 90, 95, 100, 105, 110, 120]
    
    if maturities is None:
        maturities = [0.25, 0.5, 1.0]
    
    def sigma_surface(K, T):
        """True volatility surface."""
        moneyness = (K - S_current) / S_current
        return base_sigma + vol_skew * moneyness + vol_term * np.sqrt(T)
    
    options = []
    
    for T in maturities:
        for K in strikes:
            sigma_local = sigma_surface(K, T)
            true_price = black_scholes_call(S_current, K, T, r, sigma_local)
            
            noise = np.random.uniform(-noise_level, noise_level) * true_price
            market_price = max(true_price + noise, 0.01)
            
            options.append(MarketOption(
                S=S_current,
                K=K,
                T=T,
                price=market_price,
                option_type="call"
            ))
    
    return MarketData(options=options, S_current=S_current, r=r), sigma_surface


def implied_volatility_newton(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    initial_guess: float = 0.2,
    tol: float = 1e-6,
    max_iter: int = 100,
    return_converged: bool = False,
):
    """
    Compute implied volatility using Newton-Raphson.

    This is the traditional approach for calibration: find σ such that
    BS(σ) = market_price.

    Unlike a naive implementation, non-convergence is reported honestly rather
    than returning a misleading number. If Newton fails to reach ``tol`` (e.g.
    the quote is below intrinsic value, or vega underflows for a near-zero-T or
    deep-OTM option), the returned implied vol is ``nan``.

    Parameters:
        return_converged: if True, return ``(sigma, converged)``; otherwise
            return just ``sigma`` (``nan`` on failure).
    """
    from .analytical import black_scholes_call, greeks

    sigma = initial_guess
    converged = False

    for _ in range(max_iter):
        if option_type == "call":
            price = black_scholes_call(S, K, T, r, sigma)
        else:
            from .analytical import black_scholes_put
            price = black_scholes_put(S, K, T, r, sigma)

        diff = price - market_price
        if abs(diff) < tol:
            converged = True
            break

        # Vega (sensitivity to volatility); if it underflows Newton cannot step.
        g = greeks(S, K, T, r, sigma, option_type)
        vega = g['vega'] * 100  # Convert from per 1% to per 100%
        if abs(vega) < 1e-10:
            break

        sigma = sigma - diff / vega
        sigma = max(0.01, min(sigma, 2.0))  # Keep in reasonable range

    result = sigma if converged else float('nan')
    if return_converged:
        return result, converged
    return result


def calibrate_all_implied_vols(market_data: MarketData) -> List[float]:
    """Compute implied volatility for all options in market data."""
    implied_vols = []

    for opt in market_data.options:
        iv = implied_volatility_newton(
            opt.price, opt.S, opt.K, opt.T, market_data.r, opt.option_type
        )
        implied_vols.append(iv)  # may be nan if Newton did not converge

    return implied_vols


if __name__ == "__main__":
    # Test synthetic data generation
    print("=" * 50)
    print("Synthetic Market Data Generation")
    print("=" * 50)
    
    market_data, true_sigma = generate_synthetic_market_data(
        S_current=100, r=0.05, true_sigma=0.25, noise_level=0.01
    )
    
    print(f"Generated {len(market_data)} options with true σ = {true_sigma}")
    print("\nSample options:")
    for opt in market_data.options[:5]:
        print(f"  K={opt.K:3.0f}, T={opt.T:.2f}, Price={opt.price:.4f}")
    
    # Calibrate implied vols
    print("\nCalibrating implied volatilities...")
    implied_vols = calibrate_all_implied_vols(market_data)
    mean_iv = np.nanmean(implied_vols)
    std_iv = np.nanstd(implied_vols)
    
    print(f"Mean implied vol: {mean_iv:.4f} (true: {true_sigma})")
    print(f"Std implied vol: {std_iv:.4f}")
    print(f"Calibration error: {abs(mean_iv - true_sigma):.4f}")
