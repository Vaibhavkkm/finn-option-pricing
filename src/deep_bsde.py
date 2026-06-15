# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Deep BSDE Method for Option Pricing

Implements the Deep BSDE method from E, Han, Jentzen (2017)
"Deep Learning-Based Numerical Methods for High-Dimensional 
Parabolic PDEs and Backward SDEs"

This serves as a baseline comparison for FINN.
"""

import time
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DeepBSDE(nn.Module):
    """
    Deep BSDE solver for Black-Scholes option pricing.
    
    Solves the BSDE:
        Y_t = g(X_T) - ∫_t^T Z_s dW_s - ∫_t^T f(s, X_s, Y_s, Z_s) ds
    
    where:
        X_t = stock price (geometric Brownian motion)
        Y_t = option value
        Z_t = delta (hedge ratio)
        g(x) = payoff function
        f = generator (0 for risk-neutral pricing)
    """
    
    def __init__(
        self,
        K: float,
        r: float,
        sigma: float,
        T: float,
        n_steps: int = 50,
        hidden_dim: int = 64
    ):
        super().__init__()
        
        self.K = K
        self.r = r
        self.sigma = sigma
        self.T = T
        self.n_steps = n_steps
        self.dt = T / n_steps
        
        # Initial value Y_0 (learnable)
        self.Y0 = nn.Parameter(torch.tensor(10.0))
        
        # Initial gradient Z_0 (learnable)
        self.Z0 = nn.Parameter(torch.tensor(0.5))
        
        # Networks for Z at each time step
        self.z_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1)
            ) for _ in range(n_steps - 1)
        ])
    
    def forward(self, S0: float, n_paths: int = 1024) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simulate paths and compute option values.
        
        Returns:
            Y_T: terminal values
            Y_0: initial value (the option price)
        """
        device = self.Y0.device
        
        # Initialize
        S = torch.full((n_paths, 1), S0, device=device)
        Y = self.Y0.expand(n_paths, 1)
        
        sqrt_dt = np.sqrt(self.dt)
        
        for i in range(self.n_steps):
            # Generate Brownian increment
            dW = torch.randn(n_paths, 1, device=device) * sqrt_dt
            
            # Get Z from network (or initial parameter)
            if i == 0:
                Z = self.Z0.expand(n_paths, 1)
            else:
                # Normalize S for network input
                S_norm = S / self.K
                Z = self.z_nets[i - 1](S_norm)
            
            # Update S (geometric Brownian motion)
            S_new = S * torch.exp((self.r - 0.5 * self.sigma**2) * self.dt 
                                   + self.sigma * dW)
            
            # Update Y (BSDE dynamics)
            # dY = r*Y*dt + Z*sigma*S*dW (for Black-Scholes)
            Y = Y + self.r * Y * self.dt + Z * self.sigma * S * dW
            
            S = S_new
        
        # Terminal condition
        payoff = torch.maximum(S - self.K, torch.zeros_like(S))
        
        return Y, payoff, S
    
    def loss(self, S0: float, n_paths: int = 1024) -> torch.Tensor:
        """
        Loss = E[(Y_T - g(X_T))^2]
        
        The BSDE should satisfy Y_T = g(X_T) (terminal condition).
        """
        Y_T, payoff, _ = self.forward(S0, n_paths)
        return torch.mean((Y_T - payoff)**2)


def train_deep_bsde(
    model: DeepBSDE,
    S0: float,
    epochs: int = 5000,
    n_paths: int = 1024,
    lr: float = 1e-3,
    device: torch.device = None,
    verbose: bool = True,
    seed: int = 0
) -> dict:
    """Train Deep BSDE model.

    The training signal comes entirely from random Brownian increments and
    random weight initialization, so ``seed`` is honoured (both torch and numpy)
    to make runs reproducible.
    """

    if device is None:
        device = torch.device('cpu')

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1000, gamma=0.5)
    
    history = {"epoch": [], "loss": [], "price": []}
    start_time = time.time()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = model.loss(S0, n_paths)
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if epoch % 500 == 0 and verbose:
            price = model.Y0.item()
            elapsed = time.time() - start_time
            print(f"Epoch {epoch:5d} | Loss: {loss.item():.4e} | "
                  f"Price: {price:.4f} | Time: {elapsed:.1f}s")
            history["epoch"].append(epoch)
            history["loss"].append(loss.item())
            history["price"].append(price)
    
    return {
        "price": model.Y0.item(),
        "training_time": time.time() - start_time,
        "history": history
    }


if __name__ == "__main__":
    from src.analytical import black_scholes_call
    
    device = torch.device('mps' if torch.backends.mps.is_available() 
                          else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Parameters
    S0 = 100
    K = 100
    r = 0.05
    sigma = 0.2
    T = 1.0
    
    # Analytical price
    price_analytical = black_scholes_call(S0, K, T, r, sigma)
    print(f"\nAnalytical price: {price_analytical:.4f}")
    
    # Deep BSDE
    print("\nTraining Deep BSDE...")
    model = DeepBSDE(K=K, r=r, sigma=sigma, T=T, n_steps=50)
    result = train_deep_bsde(model, S0, epochs=3000, device=device)
    
    price_bsde = result["price"]
    error = abs(price_bsde - price_analytical)
    
    print(f"\nDeep BSDE price: {price_bsde:.4f}")
    print(f"Error: {error:.4f} ({100*error/price_analytical:.2f}%)")
    print(f"Training time: {result['training_time']:.1f}s")
