# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Inverse Calibration using Finance-Informed Neural Networks

Learn implied volatility from market option prices by solving an inverse problem.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class CalibrationFINN(nn.Module):
    """
    FINN that learns volatility from market option prices.
    
    This solves the inverse problem: given market prices, find σ.
    
    The network learns:
    1. The option pricing function V(S, t; σ)
    2. The volatility parameter σ (as a trainable parameter)
    
    Loss = L_pde + λ_ic * L_ic + λ_bc * L_bc + λ_market * L_market
    
    Where L_market matches predicted prices to observed market prices.
    """
    
    def __init__(
        self,
        K: float,
        r: float,
        T: float,
        S_max: float,
        sigma_init: float = 0.3,
        hidden_layers: int = 4,
        neurons_per_layer: int = 50,
        learn_sigma: bool = True
    ):
        super().__init__()
        
        self.K = K
        self.r = r
        self.T = T
        self.S_max = S_max
        
        # Learnable volatility parameter (use float32 for MPS compatibility)
        if learn_sigma:
            self.log_sigma = nn.Parameter(torch.tensor(np.log(sigma_init), dtype=torch.float32))
        else:
            self.register_buffer('log_sigma', torch.tensor(np.log(sigma_init), dtype=torch.float32))
        
        # Build price network
        layers = []
        layers.append(nn.Linear(2, neurons_per_layer))
        layers.append(nn.Tanh())
        
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons_per_layer, neurons_per_layer))
            layers.append(nn.Tanh())
        
        layers.append(nn.Linear(neurons_per_layer, 1))
        
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.network:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
    
    @property
    def sigma(self) -> torch.Tensor:
        """Current volatility (always positive via exp transform)."""
        return torch.exp(self.log_sigma)
    
    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Compute option price V(S, t)."""
        S_norm = S / self.S_max
        t_norm = t / self.T
        x = torch.cat([S_norm, t_norm], dim=1)
        V = self.network(x) * self.K
        return V
    
    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute Black-Scholes PDE residual using learned sigma.
        
        PDE: ∂V/∂t + 0.5*σ²*S²*∂²V/∂S² + r*S*∂V/∂S - r*V = 0
        """
        S = S.requires_grad_(True)
        t = t.requires_grad_(True)
        
        V = self.forward(S, t)
        
        grad_outputs = torch.ones_like(V)
        V_S = torch.autograd.grad(V, S, grad_outputs=grad_outputs, create_graph=True)[0]
        V_t = torch.autograd.grad(V, t, grad_outputs=grad_outputs, create_graph=True)[0]
        V_SS = torch.autograd.grad(V_S, S, grad_outputs=grad_outputs, create_graph=True)[0]
        
        sigma = self.sigma
        residual = V_t + 0.5 * sigma**2 * S**2 * V_SS + self.r * S * V_S - self.r * V
        
        return residual
    
    def terminal_condition(self, S: torch.Tensor) -> torch.Tensor:
        """Call payoff at maturity."""
        return torch.maximum(S - self.K, torch.zeros_like(S))
    
    def market_loss(
        self, 
        S_market: torch.Tensor, 
        K_market: torch.Tensor,
        T_market: torch.Tensor, 
        V_market: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute loss between analytical BS prices (using learned sigma) and market prices.
        
        This is simpler and more stable than using the network output:
        We directly use Black-Scholes formula with our learned sigma.
        """
        # Use the learned sigma with Black-Scholes formula
        sigma = self.sigma
        
        # Black-Scholes call price formula
        d1 = (torch.log(S_market / K_market) + (self.r + 0.5 * sigma**2) * T_market) / (sigma * torch.sqrt(T_market) + 1e-8)
        d2 = d1 - sigma * torch.sqrt(T_market)
        
        # Standard normal CDF approximation
        cdf_d1 = 0.5 * (1 + torch.erf(d1 / np.sqrt(2)))
        cdf_d2 = 0.5 * (1 + torch.erf(d2 / np.sqrt(2)))
        
        V_bs = S_market * cdf_d1 - K_market * torch.exp(-self.r * T_market) * cdf_d2
        
        # Relative error loss
        return torch.mean(((V_bs - V_market) / (V_market + 1e-6))**2)


def train_calibration_finn(
    model: CalibrationFINN,
    S_market: np.ndarray,
    K_market: np.ndarray,
    T_market: np.ndarray,
    V_market: np.ndarray,
    n_collocation: int = 5000,
    n_ic: int = 500,
    adam_epochs: int = 10000,
    lbfgs_epochs: int = 500,
    adam_lr: float = 1e-3,
    lambda_pde: float = 0.1,
    lambda_ic: float = 1.0,
    lambda_bc: float = 0.1,
    lambda_market: float = 100.0,
    device: torch.device = None,
    verbose: bool = True,
    log_interval: int = 500,
    seed: int = 42
) -> dict:
    """
    Train calibration FINN to learn volatility from market data.
    
    Parameters:
        model: CalibrationFINN instance
        S_market, K_market, T_market, V_market: Market option data
        n_collocation: PDE collocation points
        n_ic: Initial condition points
        lambda_*: Loss weights
        device: torch device
        verbose: Print progress
    
    Returns:
        dict with training history and calibrated sigma
    """
    from .finn import generate_boundary_points, generate_collocation_points
    
    if device is None:
        device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    model = model.to(device)
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Generate collocation points
    S_range = (1e-6, model.S_max)
    t_range = (0, model.T)
    
    S_pde, t_pde = generate_collocation_points(
        n_collocation, S_range, t_range, "lhs", seed
    )
    S_pde, t_pde = S_pde.to(device), t_pde.to(device)
    
    bc_data = generate_boundary_points(n_ic, 100, S_range, t_range, model.K, seed)
    for key in bc_data:
        bc_data[key] = bc_data[key].to(device)
    
    # Convert market data to tensors
    S_mkt = torch.tensor(S_market, dtype=torch.float32, device=device).reshape(-1, 1)
    K_mkt = torch.tensor(K_market, dtype=torch.float32, device=device).reshape(-1, 1)
    T_mkt = torch.tensor(T_market, dtype=torch.float32, device=device).reshape(-1, 1)
    V_mkt = torch.tensor(V_market, dtype=torch.float32, device=device).reshape(-1, 1)
    
    def compute_loss():
        # PDE residual (regularization, less important)
        residual = model.pde_residual(S_pde, t_pde)
        L_pde = torch.mean(residual**2)
        
        # Terminal condition
        t_T = torch.full_like(bc_data["S_ic"], model.T)
        V_pred_ic = model(bc_data["S_ic"], t_T)
        L_ic = torch.mean((V_pred_ic - bc_data["V_ic"])**2)
        
        # Boundary conditions
        V_pred_lower = model(bc_data["S_bc_lower"], bc_data["t_bc_lower"])
        L_bc_lower = torch.mean(V_pred_lower**2)
        
        t_to_mat = model.T - bc_data["t_bc_upper"]
        V_true_upper = bc_data["S_bc_upper"] - model.K * torch.exp(-model.r * t_to_mat)
        V_pred_upper = model(bc_data["S_bc_upper"], bc_data["t_bc_upper"])
        L_bc_upper = torch.mean((V_pred_upper - V_true_upper)**2)
        L_bc = L_bc_lower + L_bc_upper
        
        # Market data fitting (most important for calibration!)
        L_market = model.market_loss(S_mkt, K_mkt, T_mkt, V_mkt)
        
        # Total loss
        loss = lambda_pde * L_pde + lambda_ic * L_ic + lambda_bc * L_bc + lambda_market * L_market
        
        return loss, {
            'total': loss.item(),
            'pde': L_pde.item(),
            'ic': L_ic.item(),
            'bc': L_bc.item(),
            'market': L_market.item()
        }
    
    history = {
        "epoch": [],
        "loss_total": [],
        "sigma": [],
        "time": []
    }
    
    start_time = time.time()
    
    # Adam training
    if verbose:
        print(f"Training Calibration FINN ({adam_epochs} epochs)")
        print(f"  Market data points: {len(S_market)}")
        print(f"  Initial sigma: {model.sigma.item():.4f}")
    
    optimizer = optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=1000, min_lr=1e-6
    )
    
    for epoch in range(adam_epochs):
        optimizer.zero_grad()
        loss, loss_dict = compute_loss()
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        
        if epoch % log_interval == 0:
            elapsed = time.time() - start_time
            current_sigma = model.sigma.item()
            
            history["epoch"].append(epoch)
            history["loss_total"].append(loss_dict["total"])
            history["sigma"].append(current_sigma)
            history["time"].append(elapsed)
            
            if verbose:
                print(f"  Epoch {epoch:5d} | Loss: {loss_dict['total']:.2e} | "
                      f"σ: {current_sigma:.4f} | Market: {loss_dict['market']:.2e} | "
                      f"Time: {elapsed:.1f}s")
    
    # L-BFGS fine-tuning
    if lbfgs_epochs > 0:
        if verbose:
            print(f"\nL-BFGS fine-tuning ({lbfgs_epochs} iterations)")
        
        lbfgs = optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_epochs,
            max_eval=int(1.25 * lbfgs_epochs),
            history_size=50,
            line_search_fn='strong_wolfe'
        )
        
        def closure():
            lbfgs.zero_grad()
            loss, _ = compute_loss()
            loss.backward()
            return loss
        
        lbfgs.step(closure)
    
    total_time = time.time() - start_time
    final_sigma = model.sigma.item()
    
    if verbose:
        print("\nCalibration complete!")
        print(f"  Calibrated σ: {final_sigma:.4f}")
        print(f"  Total time: {total_time:.1f}s")
    
    return {
        "history": history,
        "calibrated_sigma": final_sigma,
        "training_time": total_time
    }


if __name__ == "__main__":
    # Test calibration (run as a module: ``python -m src.inverse_calibration``)
    from .market_data import generate_synthetic_market_data
    
    print("=" * 60)
    print("Testing Inverse Calibration FINN")
    print("=" * 60)
    
    # Generate synthetic market data with known sigma
    true_sigma = 0.25
    market_data, _ = generate_synthetic_market_data(
        S_current=100, r=0.05, true_sigma=true_sigma,
        strikes=[90, 100, 110],
        maturities=[0.5, 1.0],
        noise_level=0.01,
        seed=42
    )
    
    print(f"\nTrue volatility: {true_sigma}")
    print(f"Market data points: {len(market_data)}")
    
    # Convert to arrays
    S, K, T, prices = market_data.to_arrays()
    
    # Create calibration FINN (starting with wrong sigma)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    
    model = CalibrationFINN(
        K=100, r=0.05, T=1.0, S_max=200,
        sigma_init=0.15,  # Start with wrong guess
        hidden_layers=4,
        neurons_per_layer=50,
        learn_sigma=True
    )
    
    print(f"Initial guess: {model.sigma.item():.4f}")
    
    # Train
    result = train_calibration_finn(
        model,
        S_market=S,
        K_market=K,
        T_market=T,
        V_market=prices,
        n_collocation=2000,
        n_ic=200,
        adam_epochs=5000,
        lbfgs_epochs=200,
        adam_lr=1e-3,
        lambda_market=100.0,
        device=device,
        verbose=True,
        log_interval=500
    )
    
    print("\n" + "=" * 60)
    print("Calibration Results:")
    print(f"  True σ:       {true_sigma:.4f}")
    print(f"  Calibrated σ: {result['calibrated_sigma']:.4f}")
    print(f"  Error:        {abs(result['calibrated_sigma'] - true_sigma):.4f}")
    print("=" * 60)
