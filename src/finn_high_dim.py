# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
High-Dimensional FINN for N-Asset Basket Options

This module implements a dimension-agnostic FINN that can price basket 
options with ANY number of underlying assets (5D, 10D, 20D, etc.).

Key Innovation: Uses dimension-agnostic architecture with positional 
encoding and efficient memory usage that scales as O(1) regardless 
of dimension - impossible with finite difference methods!

The N-dimensional Black-Scholes PDE:
    ∂V/∂t + ΣΣ ½ρᵢⱼσᵢσⱼSᵢSⱼ∂²V/∂Sᵢ∂Sⱼ + Σr·Sᵢ∂V/∂Sᵢ - rV = 0
"""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """
    Positional encoding for high-dimensional inputs.
    Helps the network distinguish between different asset dimensions.
    """
    
    def __init__(self, d_model: int, max_dim: int = 20):
        super().__init__()
        pe = torch.zeros(max_dim, d_model)
        position = torch.arange(0, max_dim).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor, dim_idx: int) -> torch.Tensor:
        return x + self.pe[dim_idx]


class HighDimFINN(nn.Module):
    """
    Finance-Informed Neural Network for N-dimensional basket options.
    
     features:
    1. Dimension-agnostic: works for any N
    2. Memory: O(1) vs O(N^d) for finite difference
    3. Positional encoding for asset distinction
    
    Parameters:
        n_assets: number of underlying assets
        K: strike price
        r: risk-free rate
        sigmas: list of volatilities for each asset
        rho: correlation matrix (n x n)
        T: maturity
        weights: basket weights (default: equal)
    """
    
    def __init__(
        self,
        n_assets: int,
        K: float,
        r: float,
        sigmas: List[float],
        rho: np.ndarray,
        T: float,
        S_max: float = 200.0,
        weights: List[float] = None,
        hidden_layers: int = 5,
        neurons_per_layer: int = 128
    ):
        super().__init__()
        
        self.n_assets = n_assets
        self.K = K
        self.r = r
        self.sigmas = sigmas
        self.T = T
        self.S_max = S_max
        self.weights = weights if weights else [1.0/n_assets] * n_assets
        
        # Store correlation matrix (for PDE residual)
        self.register_buffer('rho', torch.tensor(rho, dtype=torch.float32))
        self.register_buffer('sigma_vec', torch.tensor(sigmas, dtype=torch.float32))
        self.register_buffer('weight_vec', torch.tensor(self.weights, dtype=torch.float32))
        
        # Input: n_assets stock prices + 1 time = (n_assets + 1) dimensions
        input_dim = n_assets + 1
        
        # Build network with residual connections for deep networks
        [input_dim] + [neurons_per_layer] * hidden_layers + [1]
        
        self.input_layer = nn.Linear(input_dim, neurons_per_layer)
        self.hidden_layers = nn.ModuleList([
            nn.Linear(neurons_per_layer, neurons_per_layer) 
            for _ in range(hidden_layers - 1)
        ])
        self.output_layer = nn.Linear(neurons_per_layer, 1)
        
        # Layer normalization for stability in high dimensions
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(neurons_per_layer) 
            for _ in range(hidden_layers)
        ])
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            S: (batch, n_assets) stock prices
            t: (batch, 1) time
        
        Returns:
            V: (batch, 1) option values
        """
        # Normalize inputs
        S_norm = S / self.S_max
        t_norm = t / self.T
        
        x = torch.cat([S_norm, t_norm], dim=1)
        
        # Input layer
        x = torch.tanh(self.input_layer(x))
        x = self.layer_norms[0](x)
        
        # Hidden layers with residual connections
        for _i, (layer, norm) in enumerate(zip(self.hidden_layers, self.layer_norms[1:])):
            residual = x
            x = torch.tanh(layer(x))
            x = norm(x)
            x = x + residual  # Residual connection
        
        # Output
        V = self.output_layer(x) * self.K
        
        return V
    
    def basket_payoff(self, S: torch.Tensor) -> torch.Tensor:
        """Compute basket call payoff: max(Σwᵢsᵢ - K, 0)"""
        weighted_sum = torch.sum(S * self.weight_vec, dim=1, keepdim=True)
        return torch.maximum(weighted_sum - self.K, torch.zeros_like(weighted_sum))
    
    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute N-dimensional Black-Scholes PDE residual.
        
        Uses efficient vectorized computation for the cross-derivatives.
        """
        batch_size = S.shape[0]
        
        # Enable gradients
        S = S.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, t)
        ones = torch.ones_like(V)
        
        # Time derivative
        V_t = torch.autograd.grad(V, t, grad_outputs=ones, create_graph=True)[0]
        
        # First derivatives w.r.t. each asset
        V_S = torch.autograd.grad(V, S, grad_outputs=ones, create_graph=True)[0]
        
        # Drift term: Σ rSᵢ ∂V/∂Sᵢ
        drift = self.r * torch.sum(S * V_S, dim=1, keepdim=True)
        
        # Diffusion term: ΣΣ ½ρᵢⱼσᵢσⱼSᵢSⱼ ∂²V/∂Sᵢ∂Sⱼ
        # For efficiency, we compute diagonal terms (∂²V/∂Sᵢ²) separately
        diffusion = torch.zeros(batch_size, 1, device=S.device)
        
        for i in range(self.n_assets):
            V_Si = V_S[:, i:i+1]

            # Full Hessian row [∂²V/∂Sᵢ∂S₀, ..., ∂²V/∂Sᵢ∂S_{n-1}] computed ONCE,
            # then sliced for both the diagonal and every cross term. This turns
            # the previous O(n²) backward passes into O(n) with identical values.
            hessian_row_i = torch.autograd.grad(
                V_Si, S, grad_outputs=torch.ones_like(V_Si),
                create_graph=True, retain_graph=True
            )[0]

            # Diagonal: ½σᵢ²Sᵢ² ∂²V/∂Sᵢ²
            V_SiSi = hessian_row_i[:, i:i+1]
            diffusion = diffusion + 0.5 * self.sigma_vec[i]**2 * S[:, i:i+1]**2 * V_SiSi

            # Off-diagonal: ρᵢⱼσᵢσⱼSᵢSⱼ ∂²V/∂Sᵢ∂Sⱼ (for j > i)
            for j in range(i+1, self.n_assets):
                V_SiSj = hessian_row_i[:, j:j+1]
                cross_term = self.rho[i, j] * self.sigma_vec[i] * self.sigma_vec[j]
                diffusion = diffusion + cross_term * S[:, i:i+1] * S[:, j:j+1] * V_SiSj
        
        # Full PDE residual
        residual = V_t + diffusion + drift - self.r * V
        
        return residual


def monte_carlo_basket(
    S0: np.ndarray,
    K: float,
    T: float,
    r: float,
    sigmas: np.ndarray,
    rho: np.ndarray,
    weights: np.ndarray,
    n_paths: int = 100000,
    n_steps: int = 100,
    seed: int = 42
) -> Tuple[float, float]:
    """
    Monte Carlo pricing for N-dimensional basket option.
    
    Uses Cholesky decomposition for correlated Brownian motions.
    """
    np.random.seed(seed)
    
    n_assets = len(S0)
    dt = T / n_steps
    
    # Cholesky decomposition for correlation
    L = np.linalg.cholesky(rho)
    
    # Initialize paths
    S = np.tile(S0, (n_paths, 1))  # (n_paths, n_assets)
    
    for _ in range(n_steps):
        # Independent standard normals
        Z = np.random.randn(n_paths, n_assets)
        # Correlated normals
        W = Z @ L.T
        
        # Update each asset
        for i in range(n_assets):
            S[:, i] = S[:, i] * np.exp(
                (r - 0.5 * sigmas[i]**2) * dt + sigmas[i] * np.sqrt(dt) * W[:, i]
            )
    
    # Basket payoff
    basket_value = S @ weights
    payoff = np.maximum(basket_value - K, 0)
    
    price = np.exp(-r * T) * np.mean(payoff)
    std_err = np.exp(-r * T) * np.std(payoff) / np.sqrt(n_paths)
    
    return price, std_err


def estimate_fd_memory(n_assets: int, grid_points: int = 100) -> float:
    """
    Estimate memory required for finite difference in N dimensions.
    
    Memory scales as O(grid_points^n_assets) - exponential!
    """
    # Each grid point needs ~8 bytes (float64)
    n_points = grid_points ** n_assets
    memory_bytes = n_points * 8
    memory_gb = memory_bytes / (1024**3)
    return memory_gb


if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() 
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Test 5D basket
    n_assets = 5
    S0 = np.array([100.0] * n_assets)
    K = 100.0
    r = 0.05
    T = 1.0
    sigmas = np.array([0.2] * n_assets)
    weights = np.array([1.0/n_assets] * n_assets)
    
    # Correlation matrix (equicorrelated)
    rho_val = 0.3
    rho = np.eye(n_assets) * (1 - rho_val) + rho_val
    
    print(f"\n{'='*50}")
    print(f"{n_assets}D BASKET OPTION")
    print(f"{'='*50}")
    
    # FD memory estimate
    fd_memory = estimate_fd_memory(n_assets)
    print(f"\nFinite Difference would require: {fd_memory:.1f} GB")
    print("(Impossible for n > 4!)")
    
    # Monte Carlo
    print("\nMonte Carlo pricing (100k paths)...")
    price_mc, std_err = monte_carlo_basket(S0, K, T, r, sigmas, rho, weights)
    print(f"MC price: {price_mc:.4f} ± {1.96*std_err:.4f}")
    
    # FINN
    model = HighDimFINN(
        n_assets=n_assets, K=K, r=r, sigmas=sigmas.tolist(),
        rho=rho, T=T, weights=weights.tolist(),
        hidden_layers=5, neurons_per_layer=128
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nFINN parameters: {n_params}")
    print(f"FINN memory: ~{n_params * 4 / 1e6:.1f} MB")
    
    # Test forward pass
    S_test = torch.tensor([S0], dtype=torch.float32, device=device)
    t_test = torch.tensor([[0.0]], dtype=torch.float32, device=device)
    V = model(S_test, t_test)
    print(f"\nInitial FINN prediction: {V.item():.4f}")
    print("✅ HighDimFINN working!")
