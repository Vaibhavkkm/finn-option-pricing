# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Monte Carlo Methods for Option Pricing

Provides reference solutions for basket options where no analytical formula exists.
Used to verify FINN accuracy for multi-asset options.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class MonteCarloResult:
    """Results from Monte Carlo simulation."""
    price: float
    std_error: float
    confidence_interval: Tuple[float, float]
    n_paths: int


def basket_option_mc(
    S1_0: float,
    S2_0: float,
    K: float,
    T: float,
    r: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    w1: float = 0.5,
    w2: float = 0.5,
    n_paths: int = 100000,
    n_steps: int = 100,
    option_type: str = "call",
    seed: Optional[int] = None
) -> MonteCarloResult:
    """
    Price a basket option using Monte Carlo simulation.
    
    The basket option payoff is:
        Call: max(w1*S1_T + w2*S2_T - K, 0)
        Put:  max(K - w1*S1_T - w2*S2_T, 0)
    
    Uses correlated geometric Brownian motion for the two assets.
    
    Parameters:
        S1_0, S2_0: Initial stock prices
        K: Strike price
        T: Time to maturity
        r: Risk-free rate
        sigma1, sigma2: Volatilities
        rho: Correlation between assets (-1 to 1)
        w1, w2: Basket weights (should sum to 1 for standard basket)
        n_paths: Number of simulation paths
        n_steps: Number of time steps per path
        option_type: "call" or "put"
        seed: Random seed for reproducibility
    
    Returns:
        MonteCarloResult with price, standard error, and confidence interval
    """
    if seed is not None:
        np.random.seed(seed)
    
    dt = T / n_steps
    
    # Generate correlated random numbers using Cholesky decomposition
    # For two assets: Z2 = rho*Z1 + sqrt(1-rho^2)*Z_indep
    Z1 = np.random.standard_normal((n_paths, n_steps))
    Z_indep = np.random.standard_normal((n_paths, n_steps))
    Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z_indep
    
    # Simulate paths using GBM: S_t = S_0 * exp((r - 0.5*sigma^2)*t + sigma*W_t)
    # Incremental form: S_{t+dt} = S_t * exp((r - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    
    drift1 = (r - 0.5 * sigma1**2) * dt
    drift2 = (r - 0.5 * sigma2**2) * dt
    vol1 = sigma1 * np.sqrt(dt)
    vol2 = sigma2 * np.sqrt(dt)
    
    # Cumulative sum of log returns
    log_returns1 = drift1 + vol1 * Z1
    log_returns2 = drift2 + vol2 * Z2
    
    # Terminal stock prices
    S1_T = S1_0 * np.exp(np.sum(log_returns1, axis=1))
    S2_T = S2_0 * np.exp(np.sum(log_returns2, axis=1))
    
    # Basket value at maturity
    basket_T = w1 * S1_T + w2 * S2_T
    
    # Payoffs
    if option_type.lower() == "call":
        payoffs = np.maximum(basket_T - K, 0)
    else:
        payoffs = np.maximum(K - basket_T, 0)
    
    # Discounted expected payoff
    discount = np.exp(-r * T)
    discounted_payoffs = discount * payoffs
    
    price = np.mean(discounted_payoffs)
    std_error = np.std(discounted_payoffs) / np.sqrt(n_paths)
    
    # 95% confidence interval
    ci_lower = price - 1.96 * std_error
    ci_upper = price + 1.96 * std_error
    
    return MonteCarloResult(
        price=price,
        std_error=std_error,
        confidence_interval=(ci_lower, ci_upper),
        n_paths=n_paths
    )


def basket_option_mc_grid(
    S1_range: Tuple[float, float],
    S2_range: Tuple[float, float],
    t_values: np.ndarray,
    K: float,
    T: float,
    r: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    w1: float = 0.5,
    w2: float = 0.5,
    n_S1: int = 20,
    n_S2: int = 20,
    n_paths: int = 50000,
    option_type: str = "call",
    seed: Optional[int] = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute basket option prices on a grid using Monte Carlo.

    This is used to generate reference data for FINN comparison.

    Parameters:
        S1_range, S2_range: (min, max) for each stock price
        t_values: Array of time points
        option_type: "call" or "put" (now correctly propagated)
        Other parameters same as basket_option_mc

    Returns:
        S1_grid, S2_grid, t_grid, V_grid: Meshgrid arrays of prices
    """
    is_call = option_type.lower() == "call"
    S1_vals = np.linspace(S1_range[0], S1_range[1], n_S1)
    S2_vals = np.linspace(S2_range[0], S2_range[1], n_S2)
    
    n_t = len(t_values)
    V_grid = np.zeros((n_S1, n_S2, n_t))
    
    if seed is not None:
        np.random.seed(seed)
    
    total = n_S1 * n_S2 * n_t
    count = 0
    
    for i, S1_0 in enumerate(S1_vals):
        for j, S2_0 in enumerate(S2_vals):
            for k, t in enumerate(t_values):
                # Time remaining to maturity
                T_remaining = T - t
                
                if T_remaining <= 1e-10:
                    # At maturity, use payoff directly (type-aware)
                    basket = w1 * S1_0 + w2 * S2_0
                    V_grid[i, j, k] = max(basket - K, 0) if is_call else max(K - basket, 0)
                else:
                    result = basket_option_mc(
                        S1_0, S2_0, K, T_remaining, r,
                        sigma1, sigma2, rho, w1, w2,
                        n_paths=n_paths, n_steps=50,
                        option_type=option_type
                    )
                    V_grid[i, j, k] = result.price
                
                count += 1
                if count % 100 == 0:
                    print(f"  Progress: {count}/{total} ({100*count/total:.1f}%)")
    
    # Create meshgrids for plotting
    S1_grid, S2_grid = np.meshgrid(S1_vals, S2_vals, indexing='ij')
    
    return S1_grid, S2_grid, t_values, V_grid


def european_option_mc(
    S_0: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_paths: int = 100000,
    option_type: str = "call",
    seed: Optional[int] = None
) -> MonteCarloResult:
    """
    Price a European option using Monte Carlo (for verification).
    
    This should match the analytical Black-Scholes price.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Direct simulation to terminal time
    Z = np.random.standard_normal(n_paths)
    S_T = S_0 * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)
    
    if option_type.lower() == "call":
        payoffs = np.maximum(S_T - K, 0)
    else:
        payoffs = np.maximum(K - S_T, 0)
    
    discount = np.exp(-r * T)
    discounted_payoffs = discount * payoffs
    
    price = np.mean(discounted_payoffs)
    std_error = np.std(discounted_payoffs) / np.sqrt(n_paths)
    
    return MonteCarloResult(
        price=price,
        std_error=std_error,
        confidence_interval=(price - 1.96 * std_error, price + 1.96 * std_error),
        n_paths=n_paths
    )


if __name__ == "__main__":
    # Test 1: Verify MC matches analytical for 1D case
    from analytical import black_scholes_call
    
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.2
    
    analytical = black_scholes_call(S, K, T, r, sigma)
    mc_result = european_option_mc(S, K, T, r, sigma, n_paths=500000, seed=42)
    
    print("=" * 50)
    print("Test 1: MC vs Analytical (1D European Call)")
    print("=" * 50)
    print(f"Analytical: {analytical:.4f}")
    print(f"Monte Carlo: {mc_result.price:.4f} ± {mc_result.std_error:.4f}")
    print(f"95% CI: [{mc_result.confidence_interval[0]:.4f}, {mc_result.confidence_interval[1]:.4f}]")
    print(f"Error: {abs(mc_result.price - analytical):.4f}")
    
    # Test 2: 2D Basket option
    print("\n" + "=" * 50)
    print("Test 2: 2D Basket Option")
    print("=" * 50)
    
    S1_0, S2_0 = 100, 100
    K = 100
    T = 1.0
    r = 0.05
    sigma1, sigma2 = 0.2, 0.3
    rho = 0.5
    w1, w2 = 0.5, 0.5
    
    result = basket_option_mc(
        S1_0, S2_0, K, T, r, sigma1, sigma2, rho, w1, w2,
        n_paths=500000, seed=42
    )
    
    print(f"Basket Call Price: {result.price:.4f} ± {result.std_error:.4f}")
    print(f"95% CI: [{result.confidence_interval[0]:.4f}, {result.confidence_interval[1]:.4f}]")
    
    # Test 3: Effect of correlation
    print("\n" + "=" * 50)
    print("Test 3: Effect of Correlation on Basket Price")
    print("=" * 50)
    
    for rho_test in [-0.5, 0.0, 0.5, 0.9]:
        result = basket_option_mc(
            S1_0, S2_0, K, T, r, sigma1, sigma2, rho_test, w1, w2,
            n_paths=100000, seed=42
        )
        print(f"ρ = {rho_test:+.1f}: Price = {result.price:.4f}")
