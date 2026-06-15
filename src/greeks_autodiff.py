# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Option Greeks via Automatic Differentiation

Any FINN in this library maps ``(S, t) -> V`` and is, by construction,
differentiable end-to-end. The option *Greeks* are simply derivatives of that
map, so they can be read off the same computational graph that the network is
trained on -- no finite differences, no retraining, and no closed-form formula
required. This module exposes a single entry point, :func:`finn_greeks`, that
applies reverse-mode autodiff (``torch.autograd.grad``) to obtain

    delta = dV/dS,   gamma = d2V/dS2,   theta = dV/dt

for an arbitrary callable pricing surface.

Reading sensitivities straight from the autodiff graph is the standard
"adjoint algorithmic differentiation" (AAD) approach to Greeks; see Giles &
Glasserman (2006) for the Monte-Carlo formulation and Capriotti (2011) for the
general AAD treatment. For physics-informed/financ-informed networks the same
idea underlies the PDE-residual loss (Raissi, Perdikaris & Karniadakis, 2019),
so computing Greeks costs essentially nothing extra.

To validate the autodiff machinery *without* training a network, the module
also ships :class:`BSPriceTorch`: a tiny pure-``torch`` Black-Scholes pricer with
the same ``forward(S, t)`` signature as a FINN. Feeding it to
:func:`finn_greeks` reproduces the analytical Greeks of
:mod:`src.analytical`, which gives an exact, deterministic regression target
for the autodiff path.

References
----------
Black, F. & Scholes, M. (1973). The Pricing of Options and Corporate
    Liabilities. Journal of Political Economy, 81(3), 637-654.
Giles, M. & Glasserman, P. (2006). Smoking Adjoints: Fast Monte Carlo Greeks.
    Risk, 19(1), 88-92.
Capriotti, L. (2011). Fast Greeks by Algorithmic Differentiation. Journal of
    Computational Finance, 14(3), 3-35.
Raissi, M., Perdikaris, P. & Karniadakis, G. E. (2019). Physics-Informed
    Neural Networks. Journal of Computational Physics, 378, 686-707.
"""

from __future__ import annotations

import math
from typing import Callable, Dict

import torch

# A pricer is any callable taking (S, t) tensors of shape (N, 1) and returning
# a price tensor of shape (N, 1). Both BlackScholesFINN.forward and
# BSPriceTorch.forward satisfy this protocol.
PricerCallable = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _as_leaf(x: torch.Tensor) -> torch.Tensor:
    """
    Return a differentiable leaf tensor of shape ``(N, 1)``.

    The input is detached and cloned so that ``requires_grad`` can be set
    cleanly (autograd forbids setting it on a non-leaf) and reshaped to a
    column vector. The dtype is left untouched so the leaf stays compatible
    with the model's parameters: pass ``float64`` inputs when a sharp second
    derivative is wanted (e.g. validating against closed-form Greeks), or
    ``float32`` to match a network's weights.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor; any shape broadcastable to a column vector.

    Returns
    -------
    torch.Tensor
        A leaf tensor of shape ``(N, 1)`` with ``requires_grad=True``.
    """
    x = x.detach().clone().reshape(-1, 1)
    x.requires_grad_(True)
    return x


def finn_greeks(
    model: PricerCallable,
    S: torch.Tensor,
    t: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Compute first- and second-order Greeks of a pricing surface by autodiff.

    Given a differentiable pricer ``V = model(S, t)`` this returns the spot
    sensitivities ``delta = dV/dS`` and ``gamma = d2V/dS2`` together with the
    calendar-time sensitivity ``theta = dV/dt``. All derivatives are obtained
    with reverse-mode automatic differentiation over the model's own graph, so
    they are exact up to floating-point round-off (no finite-difference bias).

    The returned tensors share the dtype of the inputs and are detached from
    the autograd graph. For a sharp second derivative (gamma) when validating
    against closed-form Greeks, pass ``float64`` spot/time tensors; for a
    network whose weights are ``float32``, pass ``float32`` so dtypes match.

    Notes
    -----
    ``theta`` here is the derivative with respect to *calendar* time ``t``.
    With time-to-maturity ``tau = T - t`` we have ``dV/dt = -dV/dtau``; the
    Black-Scholes "theta" usually quoted as time decay is ``dV/dt`` (negative
    for a vanilla long option). :func:`src.analytical.greeks` reports that
    quantity scaled to a per-day figure, whereas this function returns it in
    per-year units to match the model's native time axis.

    Parameters
    ----------
    model : Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
        A pricer with signature ``model(S, t) -> V`` consuming and returning
        ``(N, 1)`` tensors (e.g. :class:`src.finn.BlackScholesFINN` or
        :class:`BSPriceTorch`).
    S : torch.Tensor
        Spot prices, shape ``(N, 1)`` (other shapes are flattened to a column).
    t : torch.Tensor
        Calendar times, shape ``(N, 1)``, broadcast-compatible with ``S``.

    Returns
    -------
    dict of str to torch.Tensor
        Keys ``"delta"``, ``"gamma"`` and ``"theta"``, each an ``(N, 1)``
        tensor (same dtype as the inputs) detached from the autograd graph.
    """
    S_leaf = _as_leaf(S)
    t_leaf = _as_leaf(t)

    V = model(S_leaf, t_leaf)
    if V.shape != S_leaf.shape:
        V = V.reshape(-1, 1)

    ones = torch.ones_like(V)

    # First derivatives. create_graph=True keeps the graph alive so that the
    # spot-gradient can itself be differentiated to obtain gamma.
    dV_dS = torch.autograd.grad(
        V, S_leaf, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]
    dV_dt = torch.autograd.grad(
        V, t_leaf, grad_outputs=ones, create_graph=True, retain_graph=True
    )[0]

    # Second spot derivative: gamma = d/dS (delta).
    d2V_dS2 = torch.autograd.grad(
        dV_dS, S_leaf, grad_outputs=torch.ones_like(dV_dS), retain_graph=False
    )[0]

    return {
        "delta": dV_dS.detach(),
        "gamma": d2V_dS2.detach(),
        "theta": dV_dt.detach(),
    }


def _norm_cdf(x: torch.Tensor) -> torch.Tensor:
    """
    Standard normal CDF evaluated with the error function.

    Uses ``Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))`` so the whole pricer stays
    inside ``torch`` and remains differentiable.
    """
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class BSPriceTorch(torch.nn.Module):
    """
    Closed-form Black-Scholes pricer with a FINN-compatible interface.

    This is *not* a trained network: it evaluates the exact Black-Scholes
    formula in pure ``torch`` so that :func:`finn_greeks` can be validated
    against :func:`src.analytical.greeks` without any optimisation. The
    ``forward(S, t)`` signature matches :class:`src.finn.BlackScholesFINN`,
    with ``t`` interpreted as calendar time and time-to-maturity ``tau = T - t``.

    The call price is (Black & Scholes, 1973)

        C = S * Phi(d1) - K * exp(-r * tau) * Phi(d2),

    with

        d1 = (log(S / K) + (r + sigma^2 / 2) * tau) / (sigma * sqrt(tau)),
        d2 = d1 - sigma * sqrt(tau).

    At ``tau <= 0`` the value collapses to the intrinsic payoff.

    Parameters
    ----------
    K : float
        Strike price.
    r : float
        Risk-free interest rate (continuous compounding).
    sigma : float
        Volatility.
    T : float
        Maturity in calendar time; time-to-maturity is ``T - t``.
    option_type : str, optional
        ``"call"`` (default) or ``"put"``.
    """

    def __init__(
        self,
        K: float,
        r: float,
        sigma: float,
        T: float,
        option_type: str = "call",
    ) -> None:
        super().__init__()
        if option_type.lower() not in ("call", "put"):
            raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")
        self.K = float(K)
        self.r = float(r)
        self.sigma = float(sigma)
        self.T = float(T)
        self.option_type = option_type.lower()

    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Price the option at spot ``S`` and calendar time ``t``.

        Parameters
        ----------
        S : torch.Tensor
            Spot prices, shape ``(N, 1)``.
        t : torch.Tensor
            Calendar times, shape ``(N, 1)``; time-to-maturity is ``T - t``.

        Returns
        -------
        torch.Tensor
            Option prices, shape ``(N, 1)``, in the dtype of ``S``.
        """
        tau = self.T - t

        # Clamp the time-to-maturity used inside the log-formula away from zero
        # so d1/d2 stay finite; the genuine tau <= 0 region is overwritten with
        # the intrinsic payoff below. A differentiable clamp keeps autograd
        # well-defined at the boundary.
        tau_safe = torch.clamp(tau, min=1e-12)
        sqrt_tau = torch.sqrt(tau_safe)

        d1 = (
            torch.log(S / self.K) + (self.r + 0.5 * self.sigma**2) * tau_safe
        ) / (self.sigma * sqrt_tau)
        d2 = d1 - self.sigma * sqrt_tau

        disc = torch.exp(-self.r * tau_safe)

        if self.option_type == "call":
            price = S * _norm_cdf(d1) - self.K * disc * _norm_cdf(d2)
            intrinsic = torch.clamp(S - self.K, min=0.0)
        else:  # put, via the Black-Scholes put formula
            price = self.K * disc * _norm_cdf(-d2) - S * _norm_cdf(-d1)
            intrinsic = torch.clamp(self.K - S, min=0.0)

        # At/after maturity the formula is undefined; return the payoff instead.
        expired = tau <= 0.0
        return torch.where(expired, intrinsic, price)
