# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Finite Difference Method for Black-Scholes PDE

Crank-Nicolson scheme for baseline comparison.
Second-order accurate in both space and time.
"""

import warnings
from typing import Tuple

import numpy as np
from scipy.linalg import solve_banded


def crank_nicolson_bs(S_max: float, K: float, T: float, r: float, sigma: float,
                      n_S: int = 200, n_t: int = 200, 
                      option_type: str = "call") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve Black-Scholes PDE using Crank-Nicolson scheme.
    
    The BS PDE is:
        dV/dt + 0.5*σ²*S²*d²V/dS² + r*S*dV/dS - r*V = 0
    
    We use backward time stepping from t=T to t=0.
    Crank-Nicolson averages explicit and implicit schemes for stability
    and second-order accuracy in both space and time.
    
    Parameters:
        S_max: maximum stock price on grid
        K: strike price
        T: time to maturity
        r: risk-free rate
        sigma: volatility
        n_S: number of stock price steps
        n_t: number of time steps
        option_type: "call" or "put"
    
    Returns:
        S: stock price grid (1D)
        t: time grid (1D, forward time)
        V: option prices (2D, shape n_S+1 x n_t+1)
    """
    # grid setup
    dS = S_max / n_S
    dt = T / n_t
    
    S = np.linspace(0, S_max, n_S + 1)
    t = np.linspace(0, T, n_t + 1)
    
    # solution matrix (rows = S index, cols = t index)
    V = np.zeros((n_S + 1, n_t + 1))
    
    # terminal condition at t = T
    if option_type.lower() == "call":
        V[:, -1] = np.maximum(S - K, 0)
    else:
        V[:, -1] = np.maximum(K - S, 0)
    
    # boundary conditions for all time
    if option_type.lower() == "call":
        V[0, :] = 0  # call worthless if S=0
        V[-1, :] = S_max - K * np.exp(-r * (T - t))  # for large S
    else:
        V[0, :] = K * np.exp(-r * (T - t))  # put = discounted K if S=0
        V[-1, :] = 0  # put worthless for large S
    
    # Standard coefficient formulation for Black-Scholes FD
    # Using the transformation: V_j at grid point S_j = j*dS
    # Second derivative: (V_{j+1} - 2*V_j + V_{j-1}) / dS^2
    # First derivative: (V_{j+1} - V_{j-1}) / (2*dS)
    
    j = np.arange(1, n_S)  # interior indices: 1, 2, ..., n_S-1
    S_j = j * dS  # stock price at each interior point
    
    # Coefficients for the implicit (new time) and explicit (old time) sides
    # From the discretization of: dV/dt = 0.5*σ²*S²*V_SS + r*S*V_S - r*V
    
    # For interior point j, the stencil coefficients are:
    # a_j: coefficient for V_{j-1}
    # b_j: coefficient for V_j
    # c_j: coefficient for V_{j+1}
    
    # After Crank-Nicolson averaging:
    # Implicit (left): (1 + 0.5*dt*r) - 0.5*dt * (diffusion + convection terms)
    # Explicit (right): (1 - 0.5*dt*r) + 0.5*dt * (diffusion + convection terms)
    
    # Standard form coefficients (dimensionless, using j index):
    nu = dt / (dS * dS)
    alpha_j = 0.25 * sigma**2 * (S_j**2) * nu - 0.25 * r * S_j * dt / dS
    beta_j = -0.5 * sigma**2 * (S_j**2) * nu - 0.5 * r * dt
    gamma_j = 0.25 * sigma**2 * (S_j**2) * nu + 0.25 * r * S_j * dt / dS
    
    # Implicit (left) side matrix A: A * V^n = rhs
    # A[i,i-1] = -alpha_j, A[i,i] = 1 - beta_j, A[i,i+1] = -gamma_j
    a_lower = -alpha_j[1:]   # sub-diagonal (for j=2,...,n_S-1)
    a_diag = 1 - beta_j      # main diagonal (for j=1,...,n_S-1)
    a_upper = -gamma_j[:-1]  # super-diagonal (for j=1,...,n_S-2)
    
    # Explicit (right) side coefficients
    # B[i,i-1] = alpha_j, B[i,i] = 1 + beta_j, B[i,i+1] = gamma_j
    b_lower = alpha_j
    b_diag = 1 + beta_j
    b_upper = gamma_j
    
    # build banded matrix for scipy solver
    A_band = np.zeros((3, n_S - 1))
    A_band[0, 1:] = a_upper     # super-diagonal (shifted right by 1)
    A_band[1, :] = a_diag       # main diagonal
    A_band[2, :-1] = a_lower    # sub-diagonal (shifted left by 1)
    
    # backward time stepping from T to 0
    for n in range(n_t - 1, -1, -1):
        # compute RHS: B * V^{n+1} for interior points
        rhs = np.zeros(n_S - 1)
        
        # For rhs[i], the corresponding grid index is j = i + 1
        # rhs[i] = b_lower[i] * V[j-1] + b_diag[i] * V[j] + b_upper[i] * V[j+1]
        #        = b_lower[i] * V[i] + b_diag[i] * V[i+1] + b_upper[i] * V[i+2]
        for i in range(n_S - 1):
            rhs[i] = (b_lower[i] * V[i, n + 1] + 
                      b_diag[i] * V[i + 1, n + 1] + 
                      b_upper[i] * V[i + 2, n + 1])
        
        # Boundary contributions (from the implicit side terms that involve known BCs)
        # First interior point (j=1) has contribution from V[0] which is known
        # Last interior point (j=n_S-1) has contribution from V[n_S] which is known
        rhs[0] += alpha_j[0] * V[0, n]
        rhs[-1] += gamma_j[-1] * V[-1, n]
        
        # solve tridiagonal system A * V^n = rhs
        V[1:-1, n] = solve_banded((1, 1), A_band, rhs)
    
    return S, t, V


def explicit_fd_bs(S_max: float, K: float, T: float, r: float, sigma: float,
                   n_S: int = 200, n_t: int = 1000,
                   option_type: str = "call") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Explicit finite difference scheme (simpler but needs small dt).
    
    Stability requires: dt <= dS² / (σ² * S_max²), i.e. n_t >= T·σ²·n_S².

    Mainly here for educational comparison. If the requested ``n_t`` violates the
    von Neumann stability bound, it is automatically increased (with a warning)
    so the scheme does not diverge — the previous shipped defaults were unstable.
    """
    # von Neumann stability for this explicit stencil: dt <= 1/(sigma^2 * n_S^2).
    n_t_min = int(np.ceil(T * sigma ** 2 * n_S ** 2)) + 1
    if n_t < n_t_min:
        warnings.warn(
            f"explicit_fd_bs: n_t={n_t} violates the von Neumann stability bound "
            f"for n_S={n_S}, sigma={sigma} (need n_t >= {n_t_min}); increasing "
            f"n_t to {n_t_min} to keep the explicit scheme stable.",
            stacklevel=2,
        )
        n_t = n_t_min

    S_max / n_S
    dt = T / n_t
    
    S = np.linspace(0, S_max, n_S + 1)
    t = np.linspace(0, T, n_t + 1)
    
    V = np.zeros((n_S + 1, n_t + 1))
    
    # terminal condition
    if option_type.lower() == "call":
        V[:, -1] = np.maximum(S - K, 0)
    else:
        V[:, -1] = np.maximum(K - S, 0)
    
    # boundaries
    if option_type.lower() == "call":
        V[0, :] = 0
        V[-1, :] = S_max - K * np.exp(-r * (T - t))
    else:
        V[0, :] = K * np.exp(-r * (T - t))
        V[-1, :] = 0
    
    # explicit update
    for n in range(n_t - 1, -1, -1):
        for j in range(1, n_S):
            alpha = 0.5 * dt * (sigma**2 * j**2 - r * j)
            beta = 1 - dt * (sigma**2 * j**2 + r)
            gamma = 0.5 * dt * (sigma**2 * j**2 + r * j)
            
            V[j, n] = alpha * V[j - 1, n + 1] + beta * V[j, n + 1] + gamma * V[j + 1, n + 1]
    
    return S, t, V


def interpolate_fd_solution(S_query: np.ndarray, t_query: np.ndarray,
                            S_grid: np.ndarray, t_grid: np.ndarray,
                            V_grid: np.ndarray) -> np.ndarray:
    """
    Interpolate FD solution at arbitrary query points.
    
    Useful for comparing FD with FINN at same locations.
    
    Parameters:
        S_query, t_query: points to query (2D arrays)
        S_grid, t_grid: FD grid points (1D arrays)
        V_grid: FD solution (2D array)
    
    Returns:
        interpolated values at query points
    """
    from scipy.interpolate import RegularGridInterpolator
    
    interp = RegularGridInterpolator(
        (S_grid, t_grid), V_grid,
        method='linear', bounds_error=False, fill_value=None
    )
    
    points = np.column_stack([S_query.flatten(), t_query.flatten()])
    V_interp = interp(points)
    
    return V_interp.reshape(S_query.shape)


if __name__ == "__main__":
    
    # test
    S_max, K, T, r, sigma = 200, 100, 1.0, 0.05, 0.2
    
    S, t, V = crank_nicolson_bs(S_max, K, T, r, sigma, n_S=200, n_t=200)
    
    print(f"Grid shape: {V.shape}")
    print(f"V(100, 0) from FD: {V[100, 0]:.4f}")
    
    # compare with analytical
    from analytical import black_scholes_call
    
    S_test = np.array([80, 100, 120])
    V_analytical = black_scholes_call(S_test, K, T, r, sigma)
    
    idx_80 = int(80 / S_max * 200)
    idx_100 = int(100 / S_max * 200)
    idx_120 = int(120 / S_max * 200)
    
    print("\nComparison at t=0:")
    print(f"S=80:  FD={V[idx_80, 0]:.4f}, Analytical={V_analytical[0]:.4f}")
    print(f"S=100: FD={V[idx_100, 0]:.4f}, Analytical={V_analytical[1]:.4f}")
    print(f"S=120: FD={V[idx_120, 0]:.4f}, Analytical={V_analytical[2]:.4f}")
