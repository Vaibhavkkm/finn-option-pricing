# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
2D FINN for Multi-Asset (Basket) Option Pricing

Solves the 2D Black-Scholes PDE for basket options on two correlated assets.
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def _bs_call_torch(S: torch.Tensor, K: float, tau: torch.Tensor,
                   r: float, sigma: float) -> torch.Tensor:
    """
    Black-Scholes European call price, evaluated with torch ops.

    Used to impose the *exact* degenerate-boundary value of a 2D basket option
    (when one asset hits zero the basket collapses to a 1D call on the other
    leg). ``S`` and ``tau`` are tensors; the result needs no gradients (it is a
    training target), so this is intentionally autograd-free in spirit.
    """
    eps = 1e-8
    tau = torch.clamp(tau, min=eps)
    sqrt_tau = torch.sqrt(tau)
    S_safe = torch.clamp(S, min=eps)
    d1 = (torch.log(S_safe / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    def cdf(x):
        return 0.5 * (1.0 + torch.erf(x / np.sqrt(2.0)))
    call = S_safe * cdf(d1) - K * torch.exp(-r * tau) * cdf(d2)
    # below the strike-less regime the formula is valid; clamp tiny negatives
    return torch.clamp(call, min=0.0)


class BlackScholesFINN2D(nn.Module):
    """
    Finance-Informed Neural Network for 2-asset basket options.
    
    Solves the 2D Black-Scholes PDE:
        ∂V/∂t + (1/2)σ₁²S₁²∂²V/∂S₁² + (1/2)σ₂²S₂²∂²V/∂S₂² 
              + ρσ₁σ₂S₁S₂∂²V/∂S₁∂S₂ + rS₁∂V/∂S₁ + rS₂∂V/∂S₂ - rV = 0
    
    With terminal condition (basket call):
        V(S₁, S₂, T) = max(w₁S₁ + w₂S₂ - K, 0)
    """
    
    def __init__(
        self,
        K: float,
        r: float,
        sigma1: float,
        sigma2: float,
        rho: float,
        T: float,
        S1_max: float,
        S2_max: float,
        w1: float = 0.5,
        w2: float = 0.5,
        hidden_layers: int = 5,
        neurons_per_layer: int = 64
    ):
        super().__init__()
        
        # Store parameters
        self.K = K
        self.r = r
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.rho = rho
        self.T = T
        self.S1_max = S1_max
        self.S2_max = S2_max
        self.w1 = w1
        self.w2 = w2
        
        # Build network: Input (S1, S2, t) -> Hidden layers -> Output V
        layers = []
        
        # Input layer: 3 inputs (S1_norm, S2_norm, t_norm)
        layers.append(nn.Linear(3, neurons_per_layer))
        layers.append(nn.Tanh())
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons_per_layer, neurons_per_layer))
            layers.append(nn.Tanh())
        
        # Output layer
        layers.append(nn.Linear(neurons_per_layer, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights using Xavier
        self._init_weights()
    
    def _init_weights(self):
        for m in self.network:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, S1: torch.Tensor, S2: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: compute option price V(S1, S2, t).
        
        Inputs are normalized internally for better training.
        """
        # Normalize inputs to [0, 1]
        S1_norm = S1 / self.S1_max
        S2_norm = S2 / self.S2_max
        t_norm = t / self.T
        
        # Concatenate inputs
        x = torch.cat([S1_norm, S2_norm, t_norm], dim=1)
        
        # Network output (scaled by K for better conditioning)
        V = self.network(x) * self.K
        
        return V
    
    def compute_derivatives(
        self, 
        S1: torch.Tensor, 
        S2: torch.Tensor, 
        t: torch.Tensor
    ) -> dict:
        """
        Compute all derivatives needed for PDE residual using autograd.
        
        Returns dict with: V, V_t, V_S1, V_S2, V_S1S1, V_S2S2, V_S1S2
        """
        # Enable gradient computation
        S1 = S1.requires_grad_(True)
        S2 = S2.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S1, S2, t)
        
        # First derivatives
        grad_outputs = torch.ones_like(V)
        
        V_S1 = torch.autograd.grad(V, S1, grad_outputs=grad_outputs, create_graph=True)[0]
        V_S2 = torch.autograd.grad(V, S2, grad_outputs=grad_outputs, create_graph=True)[0]
        V_t = torch.autograd.grad(V, t, grad_outputs=grad_outputs, create_graph=True)[0]
        
        # Second derivatives
        V_S1S1 = torch.autograd.grad(V_S1, S1, grad_outputs=grad_outputs, create_graph=True)[0]
        V_S2S2 = torch.autograd.grad(V_S2, S2, grad_outputs=grad_outputs, create_graph=True)[0]
        V_S1S2 = torch.autograd.grad(V_S1, S2, grad_outputs=grad_outputs, create_graph=True)[0]
        
        return {
            'V': V,
            'V_t': V_t,
            'V_S1': V_S1,
            'V_S2': V_S2,
            'V_S1S1': V_S1S1,
            'V_S2S2': V_S2S2,
            'V_S1S2': V_S1S2
        }
    
    def pde_residual(
        self, 
        S1: torch.Tensor, 
        S2: torch.Tensor, 
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the 2D Black-Scholes PDE residual.
        
        PDE: ∂V/∂t + (1/2)σ₁²S₁²∂²V/∂S₁² + (1/2)σ₂²S₂²∂²V/∂S₂² 
                   + ρσ₁σ₂S₁S₂∂²V/∂S₁∂S₂ + rS₁∂V/∂S₁ + rS₂∂V/∂S₂ - rV = 0
        
        Returns the residual (should be zero if PDE is satisfied).
        """
        derivs = self.compute_derivatives(S1, S2, t)
        
        V = derivs['V']
        V_t = derivs['V_t']
        V_S1 = derivs['V_S1']
        V_S2 = derivs['V_S2']
        V_S1S1 = derivs['V_S1S1']
        V_S2S2 = derivs['V_S2S2']
        V_S1S2 = derivs['V_S1S2']
        
        # PDE terms
        diffusion1 = 0.5 * self.sigma1**2 * S1**2 * V_S1S1
        diffusion2 = 0.5 * self.sigma2**2 * S2**2 * V_S2S2
        cross_term = self.rho * self.sigma1 * self.sigma2 * S1 * S2 * V_S1S2
        convection1 = self.r * S1 * V_S1
        convection2 = self.r * S2 * V_S2
        reaction = -self.r * V
        
        residual = V_t + diffusion1 + diffusion2 + cross_term + convection1 + convection2 + reaction
        
        return residual
    
    def terminal_condition(self, S1: torch.Tensor, S2: torch.Tensor) -> torch.Tensor:
        """Basket call payoff at maturity: max(w1*S1 + w2*S2 - K, 0)"""
        basket_value = self.w1 * S1 + self.w2 * S2
        return torch.maximum(basket_value - self.K, torch.zeros_like(S1))
    
    def boundary_loss(
        self,
        S1_bc: torch.Tensor,
        S2_bc: torch.Tensor,
        t_bc: torch.Tensor,
        bc_type: str
    ) -> torch.Tensor:
        """
        Compute boundary condition loss.
        
        bc_type:
            's1_zero': S1 = 0 boundary
            's2_zero': S2 = 0 boundary
            's1_max': S1 = S1_max boundary
            's2_max': S2 = S2_max boundary
        """
        V_pred = self.forward(S1_bc, S2_bc, t_bc)

        if bc_type == 's1_zero':
            # At S1 = 0 the basket collapses to a 1D European call on the
            # surviving leg w2*S2 (GBM with vol sigma2), NOT zero.
            T_remaining = self.T - t_bc
            V_true = _bs_call_torch(self.w2 * S2_bc, self.K, T_remaining,
                                    self.r, self.sigma2)

        elif bc_type == 's2_zero':
            # At S2 = 0 the basket collapses to a 1D European call on w1*S1.
            T_remaining = self.T - t_bc
            V_true = _bs_call_torch(self.w1 * S1_bc, self.K, T_remaining,
                                    self.r, self.sigma1)

        elif bc_type == 's1_max':
            # At S1 = S1_max (large), basket is deep ITM
            T_remaining = self.T - t_bc
            basket_value = self.w1 * S1_bc + self.w2 * S2_bc
            V_true = basket_value - self.K * torch.exp(-self.r * T_remaining)
            V_true = torch.maximum(V_true, torch.zeros_like(V_true))
            
        elif bc_type == 's2_max':
            # At S2 = S2_max (large), basket is deep ITM
            T_remaining = self.T - t_bc
            basket_value = self.w1 * S1_bc + self.w2 * S2_bc
            V_true = basket_value - self.K * torch.exp(-self.r * T_remaining)
            V_true = torch.maximum(V_true, torch.zeros_like(V_true))
        else:
            raise ValueError(f"Unknown boundary type: {bc_type}")
        
        return torch.mean((V_pred - V_true)**2)


def generate_collocation_points_2d(
    n_interior: int,
    n_terminal: int,
    n_boundary: int,
    S1_max: float,
    S2_max: float,
    T: float,
    method: str = 'lhs',
    seed: Optional[int] = None
) -> dict:
    """
    Generate collocation points for 2D FINN training.

    Returns dict with:
        - interior: (S1, S2, t) for PDE residual
        - terminal: (S1, S2) at t=T for IC
        - boundary_s1_zero, boundary_s2_zero, etc. for BCs

    Parameters:
        seed: when given, makes both the Latin-Hypercube samplers and the
            uniform/boundary draws deterministic. scipy's QMC samplers do NOT
            consult numpy's global RNG, so the seed must be threaded explicitly.
    """
    if seed is not None:
        np.random.seed(seed)

    if method == 'lhs':
        from scipy.stats import qmc
        sampler = qmc.LatinHypercube(d=3, seed=seed)

        # Interior points (avoid boundaries slightly)
        interior_samples = sampler.random(n=n_interior)
        S1_int = interior_samples[:, 0] * (S1_max * 0.95 - 1) + 1
        S2_int = interior_samples[:, 1] * (S2_max * 0.95 - 1) + 1
        t_int = interior_samples[:, 2] * (T * 0.99 - 0.01) + 0.01

        # Terminal points (at t = T). Offset the seed so the two samplers are
        # not perfectly correlated while staying deterministic.
        term_seed = None if seed is None else seed + 1
        terminal_samples = qmc.LatinHypercube(d=2, seed=term_seed).random(n=n_terminal)
        S1_term = terminal_samples[:, 0] * S1_max
        S2_term = terminal_samples[:, 1] * S2_max

    else:  # uniform
        S1_int = np.random.uniform(1, S1_max * 0.95, n_interior)
        S2_int = np.random.uniform(1, S2_max * 0.95, n_interior)
        t_int = np.random.uniform(0.01, T * 0.99, n_interior)
        
        S1_term = np.random.uniform(0, S1_max, n_terminal)
        S2_term = np.random.uniform(0, S2_max, n_terminal)
    
    # Boundary points
    n_bc_per_edge = n_boundary // 4
    t_bc = np.random.uniform(0, T, n_bc_per_edge)
    
    # S1 = 0 boundary
    S1_bc_s1zero = np.zeros(n_bc_per_edge)
    S2_bc_s1zero = np.random.uniform(0, S2_max, n_bc_per_edge)
    
    # S2 = 0 boundary
    S1_bc_s2zero = np.random.uniform(0, S1_max, n_bc_per_edge)
    S2_bc_s2zero = np.zeros(n_bc_per_edge)
    
    # S1 = S1_max boundary
    S1_bc_s1max = np.full(n_bc_per_edge, S1_max)
    S2_bc_s1max = np.random.uniform(0, S2_max, n_bc_per_edge)
    
    # S2 = S2_max boundary
    S1_bc_s2max = np.random.uniform(0, S1_max, n_bc_per_edge)
    S2_bc_s2max = np.full(n_bc_per_edge, S2_max)
    
    return {
        'interior': (S1_int, S2_int, t_int),
        'terminal': (S1_term, S2_term),
        'boundary_s1_zero': (S1_bc_s1zero, S2_bc_s1zero, t_bc),
        'boundary_s2_zero': (S1_bc_s2zero, S2_bc_s2zero, t_bc),
        'boundary_s1_max': (S1_bc_s1max, S2_bc_s1max, t_bc),
        'boundary_s2_max': (S1_bc_s2max, S2_bc_s2max, t_bc),
    }


def to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert numpy array to torch tensor."""
    return torch.tensor(arr, dtype=torch.float32, device=device).reshape(-1, 1)


if __name__ == "__main__":
    # Quick test of the model
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Parameters
    K, r = 100, 0.05
    sigma1, sigma2 = 0.2, 0.3
    rho = 0.5
    T = 1.0
    S1_max, S2_max = 200, 200
    
    # Create model
    model = BlackScholesFINN2D(
        K=K, r=r, sigma1=sigma1, sigma2=sigma2, rho=rho,
        T=T, S1_max=S1_max, S2_max=S2_max
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Test forward pass
    S1 = torch.tensor([[100.0]], device=device)
    S2 = torch.tensor([[100.0]], device=device)
    t = torch.tensor([[0.0]], device=device)
    
    V = model(S1, S2, t)
    print(f"V(100, 100, 0) = {V.item():.4f}")
    
    # Test PDE residual
    residual = model.pde_residual(S1, S2, t)
    print(f"PDE residual (untrained): {residual.item():.4f}")
    
    # Test collocation point generation
    points = generate_collocation_points_2d(
        n_interior=1000, n_terminal=500, n_boundary=400,
        S1_max=S1_max, S2_max=S2_max, T=T
    )
    print(f"Interior points: {len(points['interior'][0])}")
    print(f"Terminal points: {len(points['terminal'][0])}")
