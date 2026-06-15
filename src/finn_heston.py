# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Heston Stochastic Volatility FINN Model

Finance-Informed Neural Network for the Heston model where volatility is stochastic.
The variance follows a CIR (Cox-Ingersoll-Ross) process.

Heston PDE:
    ∂V/∂t + ½vS²∂²V/∂S² + ρσvS∂²V/∂S∂v + ½σ²v∂²V/∂v² 
          + rS∂V/∂S + κ(θ-v)∂V/∂v - rV = 0

Parameters:
    κ (kappa) = mean reversion speed
    θ (theta) = long-term variance
    σ (sigma) = volatility of volatility
    ρ (rho)   = correlation between stock and variance
    r         = risk-free rate
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc


class HestonFINN(nn.Module):
    """
    Finance-Informed Neural Network for Heston stochastic volatility model.
    
    Input: (S, v, t) - stock price, variance, time
    Output: V - option value
    """
    
    def __init__(
        self,
        K: float,           # strike price
        r: float,           # risk-free rate
        kappa: float,       # mean reversion speed
        theta: float,       # long-term variance
        sigma: float,       # vol of vol
        rho: float,         # correlation
        T: float,           # maturity
        S_max: float = 200.0,
        v_max: float = 1.0,  # max variance to consider
        hidden_layers: int = 5,
        neurons_per_layer: int = 64
    ):
        super().__init__()
        
        # Store Heston parameters
        self.K = K
        self.r = r
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.T = T
        self.S_max = S_max
        self.v_max = v_max
        
        # Build network: 3 inputs (S, v, t) -> 1 output (V)
        layer_sizes = [3] + [neurons_per_layer] * hidden_layers + [1]
        self.layers = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier initialization for stable training."""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, S: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: (S, v, t) -> V
        
        Normalizes inputs to [0,1] for numerical stability.
        """
        # Normalize inputs
        S_norm = S / self.S_max
        v_norm = v / self.v_max
        t_norm = t / self.T
        
        x = torch.cat([S_norm, v_norm, t_norm], dim=1)
        
        # Hidden layers with tanh activation
        for layer in self.layers[:-1]:
            x = torch.tanh(layer(x))
        
        # Output layer (no activation), scale by K
        V = self.layers[-1](x) * self.K
        
        return V
    
    def pde_residual(self, S: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute Heston PDE residual using automatic differentiation.
        
        Heston PDE:
            ∂V/∂t + ½vS²∂²V/∂S² + ρσvS∂²V/∂S∂v + ½σ²v∂²V/∂v² 
                  + rS∂V/∂S + κ(θ-v)∂V/∂v - rV = 0
        """
        S = S.requires_grad_(True)
        v = v.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, v, t)
        ones = torch.ones_like(V)
        
        # First derivatives
        V_S = torch.autograd.grad(V, S, grad_outputs=ones, create_graph=True)[0]
        V_v = torch.autograd.grad(V, v, grad_outputs=ones, create_graph=True)[0]
        V_t = torch.autograd.grad(V, t, grad_outputs=ones, create_graph=True)[0]
        
        # Second derivatives
        V_SS = torch.autograd.grad(V_S, S, grad_outputs=ones, create_graph=True)[0]
        V_vv = torch.autograd.grad(V_v, v, grad_outputs=ones, create_graph=True)[0]
        
        # Mixed partial derivative ∂²V/∂S∂v
        V_Sv = torch.autograd.grad(V_S, v, grad_outputs=ones, create_graph=True)[0]
        
        # Heston PDE residual
        residual = (
            V_t 
            + 0.5 * v * S**2 * V_SS                      # diffusion in S
            + self.rho * self.sigma * v * S * V_Sv       # cross term
            + 0.5 * self.sigma**2 * v * V_vv             # diffusion in v
            + self.r * S * V_S                           # drift in S
            + self.kappa * (self.theta - v) * V_v        # mean-reverting drift in v
            - self.r * V                                  # discounting
        )
        
        return residual
    
    def terminal_condition(self, S: torch.Tensor) -> torch.Tensor:
        """European call payoff at maturity."""
        return torch.maximum(S - self.K, torch.zeros_like(S))


def generate_heston_collocation_points(
    n_points: int,
    S_range: Tuple[float, float],
    v_range: Tuple[float, float],
    t_range: Tuple[float, float],
    seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate 3D collocation points for Heston training using Latin Hypercube.
    
    Returns:
        S, v, t tensors of shape (n_points, 1)
    """
    np.random.seed(seed)
    
    sampler = qmc.LatinHypercube(d=3, seed=seed)
    samples = sampler.random(n=n_points)
    
    S = qmc.scale(samples[:, 0:1], S_range[0], S_range[1])
    v = qmc.scale(samples[:, 1:2], v_range[0], v_range[1])
    t = qmc.scale(samples[:, 2:3], t_range[0], t_range[1])
    
    return (
        torch.tensor(S, dtype=torch.float32),
        torch.tensor(v, dtype=torch.float32),
        torch.tensor(t, dtype=torch.float32)
    )


def generate_heston_boundary_points(
    n_ic: int,
    n_bc: int,
    S_range: Tuple[float, float],
    v_range: Tuple[float, float],
    t_range: Tuple[float, float],
    K: float,
    r: float = 0.05,
    T: Optional[float] = None,
    seed: int = 42
) -> dict:
    """
    Generate boundary/initial condition points for Heston.

    BC1: Terminal condition at t=T (payoff)
    BC2: S=0 boundary (option worthless)
    BC3: v=0 boundary (reduces to Black-Scholes)
    BC4: S=S_max boundary (deep ITM): V ≈ S_max - K·e^{-r(T-t)}

    The deep-ITM (S=S_max) boundary is essential: for a call the solution is
    dominated near and above the strike by the linear asymptote, and without it
    the network is under-constrained exactly where the option has value. The
    returned ``*_bc_smax`` / ``V_bc_smax`` tensors mirror the 1D Black-Scholes
    generator so a training loop can add this term to its boundary loss.

    Parameters:
        r: risk-free rate (used for the deep-ITM discount factor)
        T: maturity; defaults to ``t_range[1]`` when None
    """
    np.random.seed(seed)

    S_min, S_max = S_range
    v_min, v_max = v_range
    t_min, t_max = t_range
    if T is None:
        T = t_max

    # Terminal condition (t = T)
    S_ic = np.random.uniform(S_min, S_max, n_ic)
    v_ic = np.random.uniform(v_min, v_max, n_ic)
    V_ic = np.maximum(S_ic - K, 0)  # call payoff

    # S = 0 boundary
    S_bc_s0 = np.full(n_bc, S_min + 1e-6)
    v_bc_s0 = np.random.uniform(v_min, v_max, n_bc)
    t_bc_s0 = np.random.uniform(t_min, t_max, n_bc)

    # v = 0 boundary (Feller condition)
    S_bc_v0 = np.random.uniform(S_min, S_max, n_bc)
    v_bc_v0 = np.full(n_bc, v_min + 1e-6)
    t_bc_v0 = np.random.uniform(t_min, t_max, n_bc)

    # S = S_max boundary (deep ITM): V ≈ S_max - K·e^{-r(T - t)}
    S_bc_smax = np.full(n_bc, S_max)
    v_bc_smax = np.random.uniform(v_min, v_max, n_bc)
    t_bc_smax = np.random.uniform(t_min, t_max, n_bc)
    V_bc_smax = np.maximum(S_max - K * np.exp(-r * (T - t_bc_smax)), 0.0)

    return {
        # Terminal condition
        "S_ic": torch.tensor(S_ic, dtype=torch.float32).reshape(-1, 1),
        "v_ic": torch.tensor(v_ic, dtype=torch.float32).reshape(-1, 1),
        "V_ic": torch.tensor(V_ic, dtype=torch.float32).reshape(-1, 1),
        # S=0 boundary
        "S_bc_s0": torch.tensor(S_bc_s0, dtype=torch.float32).reshape(-1, 1),
        "v_bc_s0": torch.tensor(v_bc_s0, dtype=torch.float32).reshape(-1, 1),
        "t_bc_s0": torch.tensor(t_bc_s0, dtype=torch.float32).reshape(-1, 1),
        # v=0 boundary
        "S_bc_v0": torch.tensor(S_bc_v0, dtype=torch.float32).reshape(-1, 1),
        "v_bc_v0": torch.tensor(v_bc_v0, dtype=torch.float32).reshape(-1, 1),
        "t_bc_v0": torch.tensor(t_bc_v0, dtype=torch.float32).reshape(-1, 1),
        # S=S_max boundary (deep ITM)
        "S_bc_smax": torch.tensor(S_bc_smax, dtype=torch.float32).reshape(-1, 1),
        "v_bc_smax": torch.tensor(v_bc_smax, dtype=torch.float32).reshape(-1, 1),
        "t_bc_smax": torch.tensor(t_bc_smax, dtype=torch.float32).reshape(-1, 1),
        "V_bc_smax": torch.tensor(V_bc_smax, dtype=torch.float32).reshape(-1, 1),
    }


if __name__ == "__main__":
    # Quick test
    device = torch.device('mps' if torch.backends.mps.is_available() 
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Typical Heston parameters
    model = HestonFINN(
        K=100,
        r=0.05,
        kappa=2.0,      # mean reversion speed
        theta=0.04,     # long-term variance (20% vol)
        sigma=0.3,      # vol of vol
        rho=-0.7,       # negative correlation (leverage effect)
        T=1.0,
        S_max=200,
        v_max=0.5
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params}")
    
    # Test forward pass
    S = torch.tensor([[100.0]], device=device)
    v = torch.tensor([[0.04]], device=device)  # v=0.04 means σ ≈ 20%
    t = torch.tensor([[0.5]], device=device)
    
    V = model(S, v, t)
    print(f"V(S=100, v=0.04, t=0.5) = {V.item():.4f}")
    
    # Test PDE residual
    residual = model.pde_residual(S, v, t)
    print(f"PDE residual = {residual.item():.6f}")
    
    # Test collocation points
    S_col, v_col, t_col = generate_heston_collocation_points(
        1000, (1, 200), (0.01, 0.5), (0, 1)
    )
    print(f"Collocation points: {S_col.shape[0]}")
