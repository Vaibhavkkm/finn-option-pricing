# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
American Option Pricing via the Linear-Complementarity Formulation

American options carry an early-exercise right, which turns the pricing problem
into a free-boundary problem: at each (S, t) the holder compares the continuation
value against the immediate payoff and exercises whenever the latter dominates.
Writing the Black-Scholes operator as

    L V = dV/dt + 0.5*sigma^2*S^2*d2V/dS2 + r*S*dV/dS - r*V,

the American value V and the payoff g satisfy the linear complementarity problem
(LCP)

    L V <= 0,    V - g >= 0,    (L V) * (V - g) = 0,

i.e. the PDE holds with equality in the continuation region while V is pinned to
g in the exercise region (Wilmott, Dewynne & Howison, 1993; Brennan & Schwartz,
1977). We discretise L with a Crank-Nicolson scheme (second order in space and
time, Crank & Nicolson, 1947) and solve the resulting discrete LCP at every time
step with Projected Successive Over-Relaxation (PSOR; Cryer, 1971). PSOR is a
Gauss-Seidel sweep in which each updated node is projected back onto the
constraint V_j >= g_j, which enforces the early-exercise condition node-by-node
without ever assembling the (unknown) free boundary explicitly.

For a non-dividend-paying underlying the American call never benefits from early
exercise, so its price coincides with the European call (Merton, 1973); this is
used as a closed-form validation limit. The American put, by contrast, carries a
strictly positive early-exercise premium when r > 0.

References
----------
Brennan, M. J. & Schwartz, E. S. (1977). The valuation of American put options.
    Journal of Finance, 32(2), 449-462.
Cryer, C. W. (1971). The solution of a quadratic programming problem using
    systematic overrelaxation. SIAM Journal on Control, 9(3), 385-392.
Crank, J. & Nicolson, P. (1947). A practical method for numerical evaluation of
    solutions of partial differential equations of the heat-conduction type.
    Proc. Cambridge Philos. Soc., 43(1), 50-67.
Merton, R. C. (1973). Theory of rational option pricing. Bell Journal of
    Economics and Management Science, 4(1), 141-183.
Wilmott, P., Dewynne, J. & Howison, S. (1993). Option Pricing: Mathematical
    Models and Computation. Oxford Financial Press.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def _psor_solve(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    rhs: np.ndarray,
    payoff: np.ndarray,
    x0: np.ndarray,
    omega: float,
    tol: float,
    max_iter: int = 10_000,
) -> np.ndarray:
    """
    Solve the tridiagonal discrete LCP with Projected SOR (Cryer, 1971).

    The interior system is ``A x = rhs`` with ``A`` tridiagonal,
    ``A[j, j-1] = a[j]``, ``A[j, j] = b[j]``, ``A[j, j+1] = c[j]``, subject to the
    element-wise constraint ``x >= payoff``. Each Gauss-Seidel update is
    over-relaxed by ``omega`` and then projected onto the constraint set:

        x_j <- max( payoff_j ,
                    (1 - omega) * x_j
                    + omega / b_j * (rhs_j - a_j * x_{j-1} - c_j * x_{j+1}) ).

    Parameters
    ----------
    a, b, c : numpy.ndarray
        Sub-, main- and super-diagonals of the tridiagonal matrix ``A`` (length
        ``m``; ``a[0]`` and ``c[-1]`` are unused because they fall outside the
        interior band).
    rhs : numpy.ndarray
        Right-hand side, already including the known boundary contributions.
    payoff : numpy.ndarray
        Lower obstacle ``g`` enforced node-by-node.
    x0 : numpy.ndarray
        Initial guess (the previous time level works well as a warm start).
    omega : float
        Over-relaxation parameter in ``(0, 2)``.
    tol : float
        Convergence tolerance on the max-norm of the per-sweep update.
    max_iter : int, optional
        Safety cap on the number of sweeps.

    Returns
    -------
    numpy.ndarray
        The projected solution satisfying ``x >= payoff``.
    """
    x = np.maximum(x0.copy(), payoff)
    m = x.shape[0]
    for _ in range(max_iter):
        err = 0.0
        for j in range(m):
            left = a[j] * x[j - 1] if j > 0 else 0.0
            right = c[j] * x[j + 1] if j < m - 1 else 0.0
            gs = (rhs[j] - left - right) / b[j]
            x_new = (1.0 - omega) * x[j] + omega * gs
            x_new = max(x_new, payoff[j])  # project onto V >= g
            err = max(err, abs(x_new - x[j]))
            x[j] = x_new
        if err < tol:
            break
    return x


def _american_psor(
    S_max: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_S: int,
    n_t: int,
    option_type: str,
    omega: float,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Core Crank-Nicolson + PSOR solver shared by the call and put wrappers.

    Returns the spatial grid, the forward-time grid and the full price surface
    ``V`` of shape ``(n_S + 1, n_t + 1)`` with ``V[:, 0]`` the price at ``t = 0``.
    Time stepping is performed backward in calendar time from the terminal payoff
    at ``t = T``; the constraint ``V >= g`` is imposed at every time level.
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    dS = S_max / n_S
    dt = T / n_t

    S = np.linspace(0.0, S_max, n_S + 1)
    t = np.linspace(0.0, T, n_t + 1)

    # Time-independent payoff obstacle g(S).
    if option_type == "call":
        payoff = np.maximum(S - K, 0.0)
    else:
        payoff = np.maximum(K - S, 0.0)

    V = np.zeros((n_S + 1, n_t + 1))
    V[:, -1] = payoff  # terminal condition at t = T

    # Crank-Nicolson stencil coefficients on the interior nodes j = 1..n_S-1,
    # using the dimensionless index form V_SS ~ (V_{j+1}-2V_j+V_{j-1})/dS^2 and
    # V_S ~ (V_{j+1}-V_{j-1})/(2 dS). These mirror crank_nicolson_bs so the
    # American solver reduces to the European scheme inside the continuation
    # region.
    j = np.arange(1, n_S)
    S_j = j * dS
    nu = dt / (dS * dS)
    alpha_j = 0.25 * sigma**2 * (S_j**2) * nu - 0.25 * r * S_j * dt / dS
    beta_j = -0.5 * sigma**2 * (S_j**2) * nu - 0.5 * r * dt
    gamma_j = 0.25 * sigma**2 * (S_j**2) * nu + 0.25 * r * S_j * dt / dS

    # Implicit (new time) tridiagonal A: A[j,j-1]=-alpha, A[j,j]=1-beta,
    # A[j,j+1]=-gamma. Explicit (old time) operator B has the conjugate signs.
    a_diag = -alpha_j
    b_diag = 1.0 - beta_j
    c_diag = -gamma_j

    interior_payoff = payoff[1:-1]

    for n in range(n_t - 1, -1, -1):
        # Dirichlet boundary conditions. The free boundary never reaches these
        # edges for the chosen S_max, so the European boundary data are exact.
        if option_type == "call":
            V[0, n] = 0.0
            V[-1, n] = S_max - K * np.exp(-r * (T - t[n]))
        else:
            # At S=0 the stock is worthless forever, so immediate exercise of an
            # American put is optimal: V(0, t) = K (the obstacle), NOT the
            # discounted European value K*e^{-r(T-t)}.
            V[0, n] = K
            V[-1, n] = 0.0

        # Explicit side rhs = B * V^{n+1} on the interior nodes.
        Vp = V[:, n + 1]
        rhs = alpha_j * Vp[:-2] + (1.0 + beta_j) * Vp[1:-1] + gamma_j * Vp[2:]

        # Move known boundary terms of the implicit operator to the rhs.
        rhs[0] += alpha_j[0] * V[0, n]
        rhs[-1] += gamma_j[-1] * V[-1, n]

        # Warm-started discrete LCP solve enforcing V >= g node-by-node.
        x0 = np.maximum(V[1:-1, n + 1], interior_payoff)
        V[1:-1, n] = _psor_solve(
            a_diag, b_diag, c_diag, rhs, interior_payoff, x0, omega, tol
        )

    return S, t, V


def american_put_psor(
    S_max: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_S: int = 200,
    n_t: int = 200,
    omega: float = 1.2,
    tol: float = 1e-8,
    return_grid: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Price an American put with Crank-Nicolson and Projected SOR.

    Solves the Black-Scholes linear-complementarity problem with the put payoff
    ``g(S) = max(K - S, 0)``, enforcing ``V >= g`` at every grid node so that the
    early-exercise right is respected (Brennan & Schwartz, 1977; Cryer, 1971).

    Parameters
    ----------
    S_max : float
        Upper bound of the stock-price grid. Choose ``S_max`` comfortably above
        ``K`` (e.g. ``>= 3K``) so the upper Dirichlet boundary is inactive.
    K : float
        Strike price.
    T : float
        Time to maturity.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility.
    n_S : int, optional
        Number of stock-price steps (grid has ``n_S + 1`` nodes).
    n_t : int, optional
        Number of time steps.
    omega : float, optional
        SOR over-relaxation parameter in ``(0, 2)``.
    tol : float, optional
        PSOR convergence tolerance on the per-sweep max-norm update.
    return_grid : bool, optional
        If ``True`` return the full surface ``(S, t, V)``; otherwise return the
        price at ``t = 0`` as ``(S, V_at_t0)``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(S, V_at_t0)`` when ``return_grid`` is ``False`` (default), or
        ``(S, t, V)`` when ``return_grid`` is ``True``. ``V`` has shape
        ``(n_S + 1, n_t + 1)`` with ``V[:, 0]`` the price at ``t = 0``.
    """
    S, t, V = _american_psor(
        S_max, K, T, r, sigma, n_S, n_t, "put", omega, tol
    )
    if return_grid:
        return S, t, V
    return S, V[:, 0]


def american_call_psor(
    S_max: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    n_S: int = 200,
    n_t: int = 200,
    omega: float = 1.2,
    tol: float = 1e-8,
    return_grid: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Price an American call with Crank-Nicolson and Projected SOR.

    On a non-dividend-paying underlying early exercise is never optimal, so the
    computed price agrees with the European call (Merton, 1973). The same LCP
    machinery is used as for the put, here with payoff ``g(S) = max(S - K, 0)``,
    which provides a strong consistency check on the solver.

    Parameters
    ----------
    S_max : float
        Upper bound of the stock-price grid (choose ``>= 3K``).
    K : float
        Strike price.
    T : float
        Time to maturity.
    r : float
        Risk-free interest rate.
    sigma : float
        Volatility.
    n_S : int, optional
        Number of stock-price steps.
    n_t : int, optional
        Number of time steps.
    omega : float, optional
        SOR over-relaxation parameter in ``(0, 2)``.
    tol : float, optional
        PSOR convergence tolerance.
    return_grid : bool, optional
        If ``True`` return ``(S, t, V)``; otherwise return ``(S, V_at_t0)``.

    Returns
    -------
    tuple of numpy.ndarray
        ``(S, V_at_t0)`` or, when ``return_grid`` is ``True``, ``(S, t, V)``.
    """
    S, t, V = _american_psor(
        S_max, K, T, r, sigma, n_S, n_t, "call", omega, tol
    )
    if return_grid:
        return S, t, V
    return S, V[:, 0]


def early_exercise_boundary(
    S: np.ndarray,
    t: np.ndarray,
    V: np.ndarray,
    K: float,
    option_type: str = "put",
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Extract the early-exercise (free) boundary from an American price surface.

    The optimal-exercise boundary ``S*(t)`` separates the exercise region (where
    ``V = g``) from the continuation region (where ``V > g``). For a put it is the
    largest stock price at each time at which the option is still worth exercising
    (``S* <= K``); for a call (with dividends) it is the smallest such price.

    Parameters
    ----------
    S : numpy.ndarray
        Stock-price grid (1D), as returned by the pricer with ``return_grid=True``.
    t : numpy.ndarray
        Forward-time grid (1D).
    V : numpy.ndarray
        Price surface of shape ``(len(S), len(t))``.
    K : float
        Strike price.
    option_type : str, optional
        ``"put"`` (default) or ``"call"``.
    tol : float, optional
        Absolute tolerance used to decide whether ``V`` is pinned to the payoff.

    Returns
    -------
    numpy.ndarray
        Boundary ``S*(t)`` for each time level (same length as ``t``). Entries are
        ``numpy.nan`` where the option is in its continuation region everywhere on
        the grid (e.g. at ``t = T`` the boundary degenerates to ``K``).
    """
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")

    if option_type == "put":
        payoff = np.maximum(K - S, 0.0)
    else:
        payoff = np.maximum(S - K, 0.0)

    n_t = V.shape[1]
    boundary = np.full(n_t, np.nan)

    for n in range(n_t):
        exercised = (V[:, n] - payoff) <= tol
        if option_type == "put":
            # Exercise region is S <= S*(t): take the largest exercised price
            # that is at or below the strike (the put pays nothing above K).
            mask = exercised & (S <= K)
            if np.any(mask):
                boundary[n] = S[mask].max()
        else:
            # Exercise region is S >= S*(t): take the smallest exercised price
            # at or above the strike.
            mask = exercised & (S >= K)
            if np.any(mask):
                boundary[n] = S[mask].min()

    return boundary
