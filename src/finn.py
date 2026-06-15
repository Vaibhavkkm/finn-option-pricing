# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
FINN Model for Black-Scholes PDE

Neural network that learns to solve the Black-Scholes equation
by minimizing PDE residual + boundary/initial conditions.
Uses automatic differentiation for exact derivative computation.
"""

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import qmc


class BlackScholesFINN(nn.Module):
    """
    Finance-Informed Neural Network for option pricing.
    
    Takes normalized (S, t) as input, outputs option price V.
    Uses autodiff to compute derivatives for PDE residual loss.
    
    Attributes:
        layers: list of linear layers
        activation: activation function (tanh by default)
        K, r, sigma, T, S_max: Black-Scholes parameters
    """
    
    def __init__(self, hidden_layers: int = 4, neurons_per_layer: int = 50,
                 K: float = 100.0, r: float = 0.05, sigma: float = 0.2,
                 T: float = 1.0, S_max: float = 200.0, activation: str = "tanh",
                 seed: Optional[int] = None):
        """
        Initialize FINN architecture.

        Parameters:
            hidden_layers: number of hidden layers
            neurons_per_layer: neurons in each hidden layer
            K: strike price
            r: risk-free rate
            sigma: volatility
            T: time to maturity
            S_max: max stock price for normalization
            activation: "tanh", "sin", or "gelu"
            seed: if given, seeds torch before weight initialization so the
                model's (otherwise nondeterministic) Xavier init is reproducible
        """
        super().__init__()

        # store problem parameters
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.S_max = S_max

        # build layers: input(2) -> hidden -> output(1)
        layer_sizes = [2] + [neurons_per_layer] * hidden_layers + [1]
        self.layers = nn.ModuleList()

        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))

        # Xavier init for better convergence (seed torch first if requested so
        # weight initialization is reproducible independently of the caller)
        if seed is not None:
            torch.manual_seed(seed)
        self._initialize_weights()
        
        # set activation
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "sin":
            self.activation = torch.sin
        elif activation == "gelu":
            self.activation = nn.functional.gelu
        else:
            self.activation = torch.tanh
    
    def _initialize_weights(self):
        """Xavier initialization for stable training."""
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: (S, t) -> V
        
        Normalizes inputs to [0,1] for better training stability.
        Scales output by K for numerical conditioning.
        """
        # normalize to [0,1]
        S_norm = S / self.S_max
        t_norm = t / self.T
        
        x = torch.cat([S_norm, t_norm], dim=1)
        
        # hidden layers with activation
        for _i, layer in enumerate(self.layers[:-1]):
            x = self.activation(layer(x))
        
        # output layer (no activation)
        V = self.layers[-1](x)
        
        # scale by strike for better conditioning
        return V * self.K
    
    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute Black-Scholes PDE residual using autodiff.
        
        The BS PDE is:
            dV/dt + 0.5*σ²*S²*d²V/dS² + r*S*dV/dS - r*V = 0
        
        Autodiff gives us exact derivatives, not finite differences.
        """
        S = S.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, t)
        
        # first derivatives via autodiff
        V_S = torch.autograd.grad(
            V, S, grad_outputs=torch.ones_like(V),
            create_graph=True, retain_graph=True
        )[0]
        
        V_t = torch.autograd.grad(
            V, t, grad_outputs=torch.ones_like(V),
            create_graph=True, retain_graph=True
        )[0]
        
        # second derivative
        V_SS = torch.autograd.grad(
            V_S, S, grad_outputs=torch.ones_like(V_S),
            create_graph=True, retain_graph=True
        )[0]
        
        # PDE residual - should be zero if V solves the equation
        residual = (V_t + 
                   0.5 * self.sigma**2 * S**2 * V_SS + 
                   self.r * S * V_S - 
                   self.r * V)
        
        return residual
    
    def compute_loss(self, S_pde: torch.Tensor, t_pde: torch.Tensor,
                     S_ic: torch.Tensor, V_ic: torch.Tensor,
                     S_bc_lower: torch.Tensor, t_bc_lower: torch.Tensor,
                     S_bc_upper: torch.Tensor, t_bc_upper: torch.Tensor,
                     lambda_pde: float = 1.0, lambda_ic: float = 10.0,
                     lambda_bc: float = 1.0) -> Tuple[torch.Tensor, dict]:
        """
        Compute total FINN loss.
        
        Total loss = λ_pde * L_pde + λ_ic * L_ic + λ_bc * L_bc
        
        Parameters:
            S_pde, t_pde: collocation points for PDE residual
            S_ic, V_ic: initial condition points and values
            S_bc_lower, t_bc_lower: lower boundary points (S ≈ 0)
            S_bc_upper, t_bc_upper: upper boundary points (S = S_max)
            lambda_*: loss weights
        
        Returns:
            total_loss, dict with individual loss components
        """
        # PDE loss - residual should be zero
        residual = self.pde_residual(S_pde, t_pde)
        L_pde = torch.mean(residual**2)
        
        # IC loss - at t=T, option value = payoff
        t_ic = torch.full_like(S_ic, self.T)
        V_pred_ic = self.forward(S_ic, t_ic)
        L_ic = torch.mean((V_pred_ic - V_ic)**2)
        
        # BC loss - lower boundary (S ≈ 0): call = 0
        V_pred_lower = self.forward(S_bc_lower, t_bc_lower)
        V_true_lower = torch.zeros_like(V_pred_lower)
        
        # upper boundary (S large): V ≈ S - K*exp(-r*(T-t))
        t_to_maturity = self.T - t_bc_upper
        V_true_upper = S_bc_upper - self.K * torch.exp(-self.r * t_to_maturity)
        V_pred_upper = self.forward(S_bc_upper, t_bc_upper)
        
        L_bc = torch.mean((V_pred_lower - V_true_lower)**2) + \
               torch.mean((V_pred_upper - V_true_upper)**2)
        
        # weighted total
        total_loss = lambda_pde * L_pde + lambda_ic * L_ic + lambda_bc * L_bc
        
        loss_dict = {
            "total": total_loss.item(),
            "pde": L_pde.item(),
            "ic": L_ic.item(),
            "bc": L_bc.item()
        }
        
        return total_loss, loss_dict


def generate_collocation_points(n_points: int, S_range: Tuple[float, float],
                                 t_range: Tuple[float, float], method: str = "lhs",
                                 seed: int = 42, K: float = 100.0
                                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generate collocation points for PDE training.

    Parameters:
        n_points: how many points to generate
        S_range: (S_min, S_max) stock price range
        t_range: (t_min, t_max) time range
        method: "uniform", "lhs" (Latin Hypercube), or "strike_clustered"
        seed: random seed
        K: strike price used to centre the cluster when
            ``method="strike_clustered"`` (ignored otherwise)

    Returns:
        S, t: collocation point tensors
    """
    np.random.seed(seed)

    if method == "uniform":
        S = np.random.uniform(S_range[0], S_range[1], n_points)
        t = np.random.uniform(t_range[0], t_range[1], n_points)

    elif method == "lhs":
        # Latin Hypercube - better space-filling than random
        sampler = qmc.LatinHypercube(d=2, seed=seed)
        samples = sampler.random(n=n_points)
        S = qmc.scale(samples[:, 0:1], S_range[0], S_range[1]).flatten()
        t = qmc.scale(samples[:, 1:2], t_range[0], t_range[1]).flatten()

    elif method == "strike_clustered":
        # more samples near the actual strike for better accuracy there
        n_uniform = n_points // 2
        n_clustered = n_points - n_uniform

        S_uniform = np.random.uniform(S_range[0], S_range[1], n_uniform)
        S_clustered = np.random.normal(K, K * 0.3, n_clustered)
        S_clustered = np.clip(S_clustered, S_range[0], S_range[1])
        S = np.concatenate([S_uniform, S_clustered])

        t = np.random.uniform(t_range[0], t_range[1], n_points)

    else:
        raise ValueError(f"Unknown sampling method: {method}")
    
    S_tensor = torch.tensor(S, dtype=torch.float32).reshape(-1, 1)
    t_tensor = torch.tensor(t, dtype=torch.float32).reshape(-1, 1)
    
    return S_tensor, t_tensor


def generate_boundary_points(n_ic: int, n_bc: int, S_range: Tuple[float, float],
                              t_range: Tuple[float, float], K: float, 
                              seed: int = 42) -> dict:
    """
    Generate points for initial and boundary conditions.
    
    Parameters:
        n_ic: number of initial condition points
        n_bc: number of boundary condition points (per boundary)
        S_range: stock price range
        t_range: time range
        K: strike price
        seed: random seed
    
    Returns:
        dict with IC and BC tensors
    """
    np.random.seed(seed)
    
    S_min, S_max = S_range
    t_min, t_max = t_range
    
    # initial condition at maturity (t = T)
    S_ic = np.random.uniform(S_min, S_max, n_ic)
    V_ic = np.maximum(S_ic - K, 0)  # call payoff
    
    # lower boundary: S ≈ 0
    S_bc_lower = np.full(n_bc, S_min + 1e-6)
    t_bc_lower = np.random.uniform(t_min, t_max, n_bc)
    
    # upper boundary: S = S_max
    S_bc_upper = np.full(n_bc, S_max)
    t_bc_upper = np.random.uniform(t_min, t_max, n_bc)
    
    return {
        "S_ic": torch.tensor(S_ic, dtype=torch.float32).reshape(-1, 1),
        "V_ic": torch.tensor(V_ic, dtype=torch.float32).reshape(-1, 1),
        "S_bc_lower": torch.tensor(S_bc_lower, dtype=torch.float32).reshape(-1, 1),
        "t_bc_lower": torch.tensor(t_bc_lower, dtype=torch.float32).reshape(-1, 1),
        "S_bc_upper": torch.tensor(S_bc_upper, dtype=torch.float32).reshape(-1, 1),
        "t_bc_upper": torch.tensor(t_bc_upper, dtype=torch.float32).reshape(-1, 1),
    }


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # quick test
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = BlackScholesFINN(
        hidden_layers=4, neurons_per_layer=50,
        K=100, r=0.05, sigma=0.2, T=1.0, S_max=200
    ).to(device)
    
    print(f"Model parameters: {count_parameters(model)}")
    
    # test forward
    S = torch.tensor([[100.0], [150.0]], device=device)
    t = torch.tensor([[0.5], [0.5]], device=device)
    V = model(S, t)
    print(f"V(100, 0.5) = {V[0].item():.4f}")
    print(f"V(150, 0.5) = {V[1].item():.4f}")
    
    # test collocation
    S_col, t_col = generate_collocation_points(1000, (0, 200), (0, 1), "lhs")
    print(f"Collocation points shape: {S_col.shape}")
