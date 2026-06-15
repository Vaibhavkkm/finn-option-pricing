# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Fourier Feature FINN -  Architecture for Option Pricing

Uses Random Fourier Features (RFF) encoding before the MLP,
which improves learning of high-frequency functions and derivatives.

Reference: Tancik et al. (2020) "Fourier Features Let Networks Learn 
High Frequency Functions in Low Dimensional Domains"

This is a NOVEL contribution - Fourier features are not yet standard
in financial PDE neural networks.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class FourierFeatureNetwork(nn.Module):
    """
    Random Fourier Feature encoding layer.
    
    Maps low-dimensional inputs to high-dimensional Fourier features:
        γ(x) = [cos(2πBx), sin(2πBx)]
    
    where B is a random matrix drawn from N(0, σ²).
    """
    
    def __init__(self, input_dim: int, mapping_size: int = 256, scale: float = 10.0,
                 seed: Optional[int] = None):
        super().__init__()
        self.input_dim = input_dim
        self.mapping_size = mapping_size
        self.output_dim = mapping_size * 2

        # Random Fourier feature matrix (frozen during training). B is the single
        # most important determinant of this architecture's behaviour, so allow
        # it to be seeded for reproducibility across model instances.
        if seed is not None:
            generator = torch.Generator().manual_seed(seed)
            B = torch.randn(input_dim, mapping_size, generator=generator) * scale
        else:
            B = torch.randn(input_dim, mapping_size) * scale
        self.register_buffer('B', B)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map input to Fourier features."""
        # x: (batch, input_dim)
        # B: (input_dim, mapping_size)
        x_proj = 2 * np.pi * torch.matmul(x, self.B)
        return torch.cat([torch.cos(x_proj), torch.sin(x_proj)], dim=-1)


class AdaptiveActivation(nn.Module):
    """
    Learnable activation function: tanh(a * x) with trainable 'a'.
    
    This allows the network to learn optimal activation scaling
    for each layer, improving convergence.
    """
    
    def __init__(self, initial_scale: float = 1.0):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(initial_scale))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.scale * x)


class FourierFINN(nn.Module):
    """
    Finance-Informed Neural Network with Fourier Feature encoding.
    
    Contributions:
    1. Random Fourier Features for input encoding
    2. Adaptive activation functions
    3. Better learning of high-frequency components (Greeks)
    """
    
    def __init__(
        self,
        K: float,
        r: float,
        sigma: float,
        T: float,
        S_max: float = 200.0,
        hidden_layers: int = 4,
        neurons_per_layer: int = 64,
        fourier_features: int = 128,
        fourier_scale: float = 10.0,
        adaptive_activation: bool = True,
        fourier_seed: Optional[int] = None
    ):
        super().__init__()

        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.S_max = S_max

        # Fourier feature encoding for 2D input (S, t)
        self.fourier = FourierFeatureNetwork(
            input_dim=2,
            mapping_size=fourier_features,
            scale=fourier_scale,
            seed=fourier_seed
        )
        
        # MLP on top of Fourier features
        input_size = self.fourier.output_dim  # 2 * fourier_features
        layer_sizes = [input_size] + [neurons_per_layer] * hidden_layers + [1]
        
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:  # No activation on output
                if adaptive_activation:
                    self.activations.append(AdaptiveActivation(initial_scale=1.0))
                else:
                    self.activations.append(nn.Tanh())
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Forward pass with Fourier feature encoding."""
        # Normalize inputs
        S_norm = S / self.S_max
        t_norm = t / self.T
        
        x = torch.cat([S_norm, t_norm], dim=1)
        
        # Apply Fourier features
        x = self.fourier(x)
        
        # MLP layers with adaptive activations
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activations[i](layer(x))
        
        # Output layer
        V = self.layers[-1](x) * self.K
        
        return V
    
    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute Black-Scholes PDE residual."""
        S = S.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, t)
        ones = torch.ones_like(V)
        
        V_S = torch.autograd.grad(V, S, grad_outputs=ones, create_graph=True)[0]
        V_t = torch.autograd.grad(V, t, grad_outputs=ones, create_graph=True)[0]
        V_SS = torch.autograd.grad(V_S, S, grad_outputs=ones, create_graph=True)[0]
        
        residual = (V_t + 
                   0.5 * self.sigma**2 * S**2 * V_SS + 
                   self.r * S * V_S - 
                   self.r * V)
        
        return residual
    
    def terminal_condition(self, S: torch.Tensor) -> torch.Tensor:
        """Call payoff at maturity."""
        return torch.maximum(S - self.K, torch.zeros_like(S))


class FourierHestonFINN(nn.Module):
    """
    Heston FINN with Fourier Feature encoding.
    
    3D input (S, v, t) mapped to Fourier features.
    """
    
    def __init__(
        self,
        K: float,
        r: float,
        kappa: float,
        theta: float,
        sigma: float,
        rho: float,
        T: float,
        S_max: float = 200.0,
        v_max: float = 0.5,
        hidden_layers: int = 5,
        neurons_per_layer: int = 64,
        fourier_features: int = 128,
        fourier_scale: float = 10.0,
        fourier_seed: Optional[int] = None
    ):
        super().__init__()

        self.K = K
        self.r = r
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.T = T
        self.S_max = S_max
        self.v_max = v_max

        # Fourier features for 3D input
        self.fourier = FourierFeatureNetwork(
            input_dim=3,
            mapping_size=fourier_features,
            scale=fourier_scale,
            seed=fourier_seed
        )
        
        input_size = self.fourier.output_dim
        layer_sizes = [input_size] + [neurons_per_layer] * hidden_layers + [1]
        
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                self.activations.append(AdaptiveActivation(initial_scale=1.0))
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)
    
    def forward(self, S: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        S_norm = S / self.S_max
        v_norm = v / self.v_max
        t_norm = t / self.T
        
        x = torch.cat([S_norm, v_norm, t_norm], dim=1)
        x = self.fourier(x)
        
        for i, layer in enumerate(self.layers[:-1]):
            x = self.activations[i](layer(x))
        
        return self.layers[-1](x) * self.K
    
    def pde_residual(self, S: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Heston PDE residual."""
        S = S.requires_grad_(True)
        v = v.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, v, t)
        ones = torch.ones_like(V)
        
        V_S = torch.autograd.grad(V, S, grad_outputs=ones, create_graph=True)[0]
        V_v = torch.autograd.grad(V, v, grad_outputs=ones, create_graph=True)[0]
        V_t = torch.autograd.grad(V, t, grad_outputs=ones, create_graph=True)[0]
        V_SS = torch.autograd.grad(V_S, S, grad_outputs=ones, create_graph=True)[0]
        V_vv = torch.autograd.grad(V_v, v, grad_outputs=ones, create_graph=True)[0]
        V_Sv = torch.autograd.grad(V_S, v, grad_outputs=ones, create_graph=True)[0]
        
        residual = (
            V_t 
            + 0.5 * v * S**2 * V_SS
            + self.rho * self.sigma * v * S * V_Sv
            + 0.5 * self.sigma**2 * v * V_vv
            + self.r * S * V_S
            + self.kappa * (self.theta - v) * V_v
            - self.r * V
        )
        
        return residual


if __name__ == "__main__":
    device = torch.device('mps' if torch.backends.mps.is_available() 
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Test Fourier FINN
    model = FourierFINN(
        K=100, r=0.05, sigma=0.2, T=1.0, S_max=200,
        fourier_features=128, fourier_scale=10.0,
        adaptive_activation=True
    ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FourierFINN parameters: {n_params}")
    
    # Test forward
    S = torch.tensor([[100.0]], device=device)
    t = torch.tensor([[0.5]], device=device)
    V = model(S, t)
    print(f"V(100, 0.5) = {V.item():.4f}")
    
    # Test residual
    residual = model.pde_residual(S, t)
    print(f"PDE residual = {residual.item():.6f}")
    
    # Count adaptive activation parameters
    n_adaptive = sum(1 for m in model.modules() if isinstance(m, AdaptiveActivation))
    print(f"Adaptive activations: {n_adaptive}")
    
    print("✅ FourierFINN working!")
