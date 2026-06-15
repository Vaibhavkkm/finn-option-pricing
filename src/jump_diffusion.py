# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Merton (1976) Jump-Diffusion Option Pricing.

Merton extended the Black-Scholes framework by adding a compound-Poisson jump
component to the log-price dynamics, so that the underlying follows

    dS/S = (r - lambda*k) dt + sigma dW + (e^J - 1) dN,

where ``N`` is a Poisson process with intensity ``lambda``, the jump sizes
``J ~ Normal(mu_J, sigma_J^2)`` are i.i.d., and ``k = E[e^J - 1] =
exp(mu_J + 0.5*sigma_J^2) - 1`` is the mean relative jump size. Conditional on
exactly ``n`` jumps occurring before maturity, the terminal log-price is again
Gaussian, so the European price is a Poisson-weighted average of Black-Scholes
prices evaluated at jump-adjusted rate and volatility (Merton's series):

    C = sum_{n>=0} e^{-lambda' T} (lambda' T)^n / n!
            * BS(S, K, T, r_n, sigma_n),

    lambda' = lambda * (1 + k),
    r_n     = r - lambda*k + n*(mu_J + 0.5*sigma_J^2) / T,
    sigma_n = sqrt(sigma^2 + n*sigma_J^2 / T).

The same dynamics make the option value satisfy a partial integro-differential
equation (PIDE): the diffusion generator of Black-Scholes plus a non-local jump
term that integrates the value over the jump distribution. The
:class:`MertonJumpFINN` learns a mesh-free solution of that PIDE, evaluating the
jump expectation ``E[V(S e^J, t)]`` with Gauss-Hermite quadrature.

References
----------
Merton, R. C. (1976). Option Pricing When Underlying Stock Returns Are
    Discontinuous. *Journal of Financial Economics*, 3(1-2), 125-144.
Press, S. J. (1967). A Compound Events Model for Security Prices.
    *Journal of Business*, 40(3), 317-335.
Cont, R., & Tankov, P. (2004). *Financial Modelling with Jump Processes*.
    Chapman & Hall/CRC.
"""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.special import gammaln

from .analytical import black_scholes_call, black_scholes_put

ArrayLike = Union[float, np.ndarray]


def _merton_series(
    S: ArrayLike,
    K: float,
    T: float,
    r: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    option_type: str,
    n_terms: int,
) -> ArrayLike:
    """
    Evaluate the Poisson-weighted Black-Scholes series for a call or put.

    Each term conditions on exactly ``n`` jumps and reuses the closed-form
    Black-Scholes price with the jump-adjusted drift ``r_n`` and volatility
    ``sigma_n`` defined in the module docstring (Merton, 1976, Eq. 16).

    Parameters
    ----------
    S : float or numpy.ndarray
        Spot price(s).
    K : float
        Strike price.
    T : float
        Time to maturity (years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusive volatility.
    lam : float
        Jump intensity ``lambda`` (expected jumps per year).
    mu_j : float
        Mean of the log-jump size ``J``.
    sigma_j : float
        Standard deviation of the log-jump size ``J``.
    option_type : str
        ``"call"`` or ``"put"``.
    n_terms : int
        Number of Poisson terms to sum (``n = 0 .. n_terms - 1``).

    Returns
    -------
    float or numpy.ndarray
        Option price with the same shape as ``S``.
    """
    bs = black_scholes_call if option_type == "call" else black_scholes_put

    S_arr = np.asarray(S, dtype=float)
    price = np.zeros_like(S_arr, dtype=float)

    # k = E[e^J - 1]; m = E[J] in the lognormal sense used for the rate shift.
    m = mu_j + 0.5 * sigma_j**2
    k = math.exp(m) - 1.0
    lam_prime = lam * (1.0 + k)

    # When lam == 0 only the n = 0 term survives and reduces to plain BS,
    # which the series below reproduces exactly (lam_prime * T = 0 => weight 1).
    log_lam_T = math.log(lam_prime * T) if lam_prime * T > 0.0 else None

    for n in range(n_terms):
        if log_lam_T is None:
            # lam' T == 0: only n == 0 contributes (e^0 = 1), rest are 0.
            weight = 1.0 if n == 0 else 0.0
        else:
            # log-space Poisson weight avoids overflow of (lam' T)^n / n!.
            log_weight = -lam_prime * T + n * log_lam_T - gammaln(n + 1)
            weight = math.exp(log_weight)

        if weight == 0.0:
            continue

        r_n = r - lam * k + n * m / T
        sigma_n = math.sqrt(sigma**2 + n * sigma_j**2 / T)
        price = price + weight * np.asarray(bs(S_arr, K, T, r_n, sigma_n), dtype=float)

    if np.isscalar(S) or (isinstance(S, np.ndarray) and S.ndim == 0):
        return float(price)
    return price


def merton_jump_call(
    S: ArrayLike,
    K: float,
    T: float,
    r: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    n_terms: int = 60,
) -> ArrayLike:
    """
    Price a European call under the Merton jump-diffusion model.

    Parameters
    ----------
    S : float or numpy.ndarray
        Spot price(s).
    K : float
        Strike price.
    T : float
        Time to maturity (years).
    r : float
        Risk-free rate.
    sigma : float
        Diffusive volatility.
    lam : float
        Jump intensity ``lambda`` (expected jumps per year).
    mu_j : float
        Mean of the log-jump size.
    sigma_j : float
        Standard deviation of the log-jump size.
    n_terms : int, optional
        Number of Poisson terms in the series (default 60). The tail beyond a
        few times ``lambda * T`` is negligible.

    Returns
    -------
    float or numpy.ndarray
        Call price(s) with the same shape as ``S``.

    Notes
    -----
    With ``lam == 0`` the series collapses to a single term and returns exactly
    the Black-Scholes call price.
    """
    return _merton_series(
        S, K, T, r, sigma, lam, mu_j, sigma_j, "call", n_terms
    )


def merton_jump_put(
    S: ArrayLike,
    K: float,
    T: float,
    r: float,
    sigma: float,
    lam: float,
    mu_j: float,
    sigma_j: float,
    n_terms: int = 60,
) -> ArrayLike:
    """
    Price a European put under the Merton jump-diffusion model.

    Parameters are identical to :func:`merton_jump_call`; see that function for
    a full description.

    Returns
    -------
    float or numpy.ndarray
        Put price(s) with the same shape as ``S``.
    """
    return _merton_series(
        S, K, T, r, sigma, lam, mu_j, sigma_j, "put", n_terms
    )


class MertonJumpFINN(nn.Module):
    """
    Finance-Informed Neural Network for the Merton jump-diffusion PIDE.

    The network maps normalized ``(S, t)`` to the option value ``V`` and is
    trained so that its PIDE residual vanishes. Mirroring
    :class:`src.finn.BlackScholesFINN`, inputs are normalized to ``[0, 1]`` and
    the output is scaled by the strike for conditioning.

    The governing equation is the Black-Scholes partial integro-differential
    equation (Merton, 1976):

        V_t + 0.5*sigma^2*S^2*V_SS + (r - lambda*k)*S*V_S
            - (r + lambda)*V + lambda * E[V(S e^J, t)] = 0,

    with ``J ~ Normal(mu_J, sigma_J^2)`` and ``k = exp(mu_J + 0.5*sigma_J^2) -
    1``. The non-local expectation is approximated with Gauss-Hermite
    quadrature, which is exact for polynomials up to degree ``2*n - 1`` against
    a Gaussian weight.

    Attributes
    ----------
    layers : torch.nn.ModuleList
        Fully connected layers (input 2 -> hidden -> output 1).
    activation : Callable
        Element-wise activation function.
    K, r, sigma, T, S_max : float
        Contract / market parameters and the normalization scale.
    lam, mu_j, sigma_j : float
        Jump intensity and log-jump mean / standard deviation.
    """

    def __init__(
        self,
        hidden_layers: int = 4,
        neurons_per_layer: int = 50,
        K: float = 100.0,
        r: float = 0.05,
        sigma: float = 0.2,
        T: float = 1.0,
        S_max: float = 200.0,
        lam: float = 0.5,
        mu_j: float = -0.1,
        sigma_j: float = 0.15,
        activation: str = "tanh",
        n_quad: int = 16,
        seed: Optional[int] = None,
    ):
        """
        Initialize the jump-diffusion FINN.

        Parameters
        ----------
        hidden_layers : int, optional
            Number of hidden layers (default 4).
        neurons_per_layer : int, optional
            Neurons per hidden layer (default 50).
        K : float, optional
            Strike price (default 100).
        r : float, optional
            Risk-free rate (default 0.05).
        sigma : float, optional
            Diffusive volatility (default 0.2).
        T : float, optional
            Maturity used for time normalization (default 1.0).
        S_max : float, optional
            Upper spot bound used for normalization (default 200).
        lam : float, optional
            Jump intensity ``lambda`` (default 0.5).
        mu_j : float, optional
            Mean of the log-jump size (default -0.1, negative skew).
        sigma_j : float, optional
            Standard deviation of the log-jump size (default 0.15).
        activation : str, optional
            ``"tanh"``, ``"sin"``, or ``"gelu"`` (default ``"tanh"``).
        n_quad : int, optional
            Number of Gauss-Hermite nodes for the jump expectation (default 16).
        seed : int, optional
            Seeds torch before weight initialization for reproducibility.
        """
        super().__init__()

        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.S_max = S_max
        self.lam = lam
        self.mu_j = mu_j
        self.sigma_j = sigma_j

        # k = E[e^J - 1] for the compensated drift term.
        self.k = math.exp(mu_j + 0.5 * sigma_j**2) - 1.0

        layer_sizes = [2] + [neurons_per_layer] * hidden_layers + [1]
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

        if seed is not None:
            torch.manual_seed(seed)
        self._initialize_weights()

        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "sin":
            self.activation = torch.sin
        elif activation == "gelu":
            self.activation = nn.functional.gelu
        else:
            self.activation = torch.tanh

        # Probabilists' Gauss-Hermite quadrature: hermegauss integrates against
        # the weight e^{-x^2/2} with total mass sqrt(2*pi). For J ~ N(mu_j, sigma_j^2)
        # we set J = mu_j + sigma_j * x, giving the normalized expectation
        #   E[f(J)] = (1/sqrt(2*pi)) * sum_i w_i f(mu_j + sigma_j * x_i).
        nodes, weights = np.polynomial.hermite_e.hermegauss(n_quad)
        self.register_buffer(
            "_gh_nodes", torch.tensor(nodes, dtype=torch.float32)
        )
        self.register_buffer(
            "_gh_weights", torch.tensor(weights, dtype=torch.float32)
        )
        self._gh_norm = float(math.sqrt(2.0 * math.pi))

    def _initialize_weights(self) -> None:
        """Apply Xavier-normal initialization with zero biases."""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass mapping ``(S, t)`` to the option value ``V``.

        Parameters
        ----------
        S : torch.Tensor
            Spot prices, shape ``(N, 1)``.
        t : torch.Tensor
            Times, shape ``(N, 1)``.

        Returns
        -------
        torch.Tensor
            Option values, shape ``(N, 1)``.
        """
        S_norm = S / self.S_max
        t_norm = t / self.T

        x = torch.cat([S_norm, t_norm], dim=1)
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        V = self.layers[-1](x)
        return V * self.K

    def _jump_expectation(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Approximate ``E[V(S e^J, t)]`` by Gauss-Hermite quadrature.

        Parameters
        ----------
        S : torch.Tensor
            Spot prices, shape ``(N, 1)``.
        t : torch.Tensor
            Times, shape ``(N, 1)``.

        Returns
        -------
        torch.Tensor
            The expectation at each ``(S, t)``, shape ``(N, 1)``.
        """
        # Jump-displaced spots: S * exp(mu_j + sigma_j * x_i) for each node x_i.
        nodes = self._gh_nodes.to(S.device)
        weights = self._gh_weights.to(S.device)

        # Shape (N, n_quad): each column is one quadrature node.
        J = self.mu_j + self.sigma_j * nodes.view(1, -1)  # (1, n_quad)
        S_shift = S * torch.exp(J)  # (N, n_quad)

        N, n_quad = S_shift.shape
        S_flat = S_shift.reshape(-1, 1)
        t_flat = t.expand(-1, n_quad).reshape(-1, 1)

        V_shift = self.forward(S_flat, t_flat).reshape(N, n_quad)

        # Weighted sum normalized for the Gaussian density (e^{-x^2/2}).
        expectation = (V_shift * weights.view(1, -1)).sum(dim=1, keepdim=True)
        return expectation / self._gh_norm

    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute the Merton PIDE residual at the collocation points.

        The residual of

            V_t + 0.5*sigma^2*S^2*V_SS + (r - lambda*k)*S*V_S
                - (r + lambda)*V + lambda * E[V(S e^J, t)]

        is returned; it should be near zero where ``V`` solves the PIDE. First
        and second spatial derivatives and the time derivative are obtained by
        automatic differentiation, and the non-local term by quadrature.

        Parameters
        ----------
        S : torch.Tensor
            Spot prices, shape ``(N, 1)``.
        t : torch.Tensor
            Times, shape ``(N, 1)``.

        Returns
        -------
        torch.Tensor
            PIDE residual, shape ``(N, 1)``.
        """
        S = S.requires_grad_(True)
        t = t.requires_grad_(True)

        V = self.forward(S, t)

        V_S = torch.autograd.grad(
            V, S, grad_outputs=torch.ones_like(V),
            create_graph=True, retain_graph=True
        )[0]

        V_t = torch.autograd.grad(
            V, t, grad_outputs=torch.ones_like(V),
            create_graph=True, retain_graph=True
        )[0]

        V_SS = torch.autograd.grad(
            V_S, S, grad_outputs=torch.ones_like(V_S),
            create_graph=True, retain_graph=True
        )[0]

        jump_term = self._jump_expectation(S, t)

        residual = (
            V_t
            + 0.5 * self.sigma**2 * S**2 * V_SS
            + (self.r - self.lam * self.k) * S * V_S
            - (self.r + self.lam) * V
            + self.lam * jump_term
        )
        return residual


if __name__ == "__main__":
    # Quick sanity check against the Black-Scholes limit and parity.
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    lam, mu_j, sigma_j = 0.75, -0.1, 0.15

    bs_c = float(black_scholes_call(S, K, T, r, sigma))
    jc = merton_jump_call(S, K, T, r, sigma, lam, mu_j, sigma_j)
    jp = merton_jump_put(S, K, T, r, sigma, lam, mu_j, sigma_j)

    print(f"BS call (lam=0 limit):     {float(merton_jump_call(S, K, T, r, sigma, 0.0, mu_j, sigma_j)):.6f}")
    print(f"BS call (analytical):      {bs_c:.6f}")
    print(f"Merton call:               {jc:.6f}")
    print(f"Merton put:                {jp:.6f}")
    parity_lhs = jc - jp
    parity_rhs = S - K * math.exp(-r * T)
    print(f"Put-call parity: {parity_lhs:.6f} vs {parity_rhs:.6f}")

    model = MertonJumpFINN(K=K, r=r, sigma=sigma, T=T, lam=lam,
                           mu_j=mu_j, sigma_j=sigma_j, seed=0)
    St = torch.tensor([[100.0], [120.0]])
    tt = torch.tensor([[0.3], [0.7]])
    print(f"PIDE residual shape: {tuple(model.pde_residual(St, tt).shape)}")
