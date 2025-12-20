"""
PINN Training Module

Complete training pipeline with Adam + L-BFGS optimization,
learning rate scheduling, loss logging, and model checkpointing.
"""

import torch
import torch.optim as optim
import numpy as np
import time
from typing import Optional
from pathlib import Path

from .pinn import (
    BlackScholesPINN, 
    generate_collocation_points, 
    generate_boundary_points,
    count_parameters
)


def train_pinn(model: BlackScholesPINN, n_collocation: int = 5000, n_ic: int = 500,
               n_bc: int = 200, adam_epochs: int = 10000, lbfgs_epochs: int = 1000,
               adam_lr: float = 1e-3, lambda_pde: float = 1.0, lambda_ic: float = 10.0,
               lambda_bc: float = 1.0, sampling_method: str = "lhs",
               device: torch.device = None, verbose: bool = True,
               checkpoint_dir: Optional[Path] = None, log_interval: int = 500,
               seed: int = 42) -> dict:
    """
    Train the PINN with two-phase optimization.
    
    Phase 1: Adam optimizer for broad exploration (10k epochs)
    Phase 2: L-BFGS for fine-tuning (1k iterations)
    
    Parameters:
        model: PINN model instance
        n_collocation: points for PDE residual
        n_ic: initial condition points
        n_bc: boundary condition points per boundary
        adam_epochs: Adam training epochs
        lbfgs_epochs: L-BFGS iterations
        adam_lr: Adam learning rate
        lambda_*: loss weights
        sampling_method: collocation sampling method
        device: torch device
        verbose: print progress
        checkpoint_dir: where to save model
        log_interval: epochs between logging
        seed: random seed
    
    Returns:
        dict with training history and final metrics
    """
    if device is None:
        # M1/M2 Mac uses MPS, NVIDIA uses CUDA
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    
    model = model.to(device)
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # generate training points
    S_range = (1e-6, model.S_max)
    t_range = (0, model.T)
    
    S_pde, t_pde = generate_collocation_points(
        n_collocation, S_range, t_range, sampling_method, seed
    )
    S_pde, t_pde = S_pde.to(device), t_pde.to(device)
    
    bc_data = generate_boundary_points(n_ic, n_bc, S_range, t_range, model.K, seed)
    for key in bc_data:
        bc_data[key] = bc_data[key].to(device)
    
    # training history
    history = {
        "epoch": [],
        "loss_total": [],
        "loss_pde": [],
        "loss_ic": [],
        "loss_bc": [],
        "time": []
    }
    
    start_time = time.time()
    
    # ========== Phase 1: Adam ==========
    if verbose:
        print(f"Phase 1: Adam optimization ({adam_epochs} epochs)")
        print(f"  Collocation points: {n_collocation}")
        print(f"  Model parameters: {count_parameters(model)}")
    
    optimizer = optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=1000, min_lr=1e-6
    )
    
    for epoch in range(adam_epochs):
        optimizer.zero_grad()
        
        loss, loss_dict = model.compute_loss(
            S_pde, t_pde,
            bc_data["S_ic"], bc_data["V_ic"],
            bc_data["S_bc_lower"], bc_data["t_bc_lower"],
            bc_data["S_bc_upper"], bc_data["t_bc_upper"],
            lambda_pde, lambda_ic, lambda_bc
        )
        
        loss.backward()
        optimizer.step()
        scheduler.step(loss)
        
        if epoch % log_interval == 0:
            elapsed = time.time() - start_time
            history["epoch"].append(epoch)
            history["loss_total"].append(loss_dict["total"])
            history["loss_pde"].append(loss_dict["pde"])
            history["loss_ic"].append(loss_dict["ic"])
            history["loss_bc"].append(loss_dict["bc"])
            history["time"].append(elapsed)
            
            if verbose:
                print(f"  Epoch {epoch:5d} | Loss: {loss_dict['total']:.2e} | "
                      f"PDE: {loss_dict['pde']:.2e} | IC: {loss_dict['ic']:.2e} | "
                      f"BC: {loss_dict['bc']:.2e} | Time: {elapsed:.1f}s")
    
    # ========== Phase 2: L-BFGS ==========
    if lbfgs_epochs > 0:
        if verbose:
            print(f"\nPhase 2: L-BFGS fine-tuning ({lbfgs_epochs} iterations)")
        
        lbfgs = optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_epochs,
            max_eval=int(1.25 * lbfgs_epochs),
            history_size=50,
            line_search_fn='strong_wolfe'
        )
        
        lbfgs_iter = [0]
        
        def closure():
            lbfgs.zero_grad()
            loss, loss_dict = model.compute_loss(
                S_pde, t_pde,
                bc_data["S_ic"], bc_data["V_ic"],
                bc_data["S_bc_lower"], bc_data["t_bc_lower"],
                bc_data["S_bc_upper"], bc_data["t_bc_upper"],
                lambda_pde, lambda_ic, lambda_bc
            )
            loss.backward()
            
            if lbfgs_iter[0] % 100 == 0 and verbose:
                elapsed = time.time() - start_time
                print(f"  L-BFGS iter {lbfgs_iter[0]:4d} | Loss: {loss_dict['total']:.2e}")
                
                history["epoch"].append(adam_epochs + lbfgs_iter[0])
                history["loss_total"].append(loss_dict["total"])
                history["loss_pde"].append(loss_dict["pde"])
                history["loss_ic"].append(loss_dict["ic"])
                history["loss_bc"].append(loss_dict["bc"])
                history["time"].append(elapsed)
            
            lbfgs_iter[0] += 1
            return loss
        
        lbfgs.step(closure)
    
    # final evaluation - just do a forward pass to get final loss
    model.eval()
    with torch.no_grad():
        # compute IC and BC losses only (not PDE, which needs gradients)
        t_ic = torch.full_like(bc_data["S_ic"], model.T)
        V_pred_ic = model(bc_data["S_ic"], t_ic)
        L_ic = torch.mean((V_pred_ic - bc_data["V_ic"])**2).item()
        
        V_pred_lower = model(bc_data["S_bc_lower"], bc_data["t_bc_lower"])
        L_bc_lower = torch.mean(V_pred_lower**2).item()
        
        t_to_mat = model.T - bc_data["t_bc_upper"]
        V_true_upper = bc_data["S_bc_upper"] - model.K * torch.exp(-model.r * t_to_mat)
        V_pred_upper = model(bc_data["S_bc_upper"], bc_data["t_bc_upper"])
        L_bc_upper = torch.mean((V_pred_upper - V_true_upper)**2).item()
        
        final_dict = {
            "total": history["loss_total"][-1] if history["loss_total"] else 0,
            "pde": history["loss_pde"][-1] if history["loss_pde"] else 0,
            "ic": L_ic,
            "bc": L_bc_lower + L_bc_upper
        }
    model.train()
    
    total_time = time.time() - start_time
    
    if verbose:
        print(f"\nTraining complete!")
        print(f"  Final loss: {final_dict['total']:.2e}")
        print(f"  Total time: {total_time:.1f}s")
    
    # save checkpoint
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_dir / "trained_model.pth")
        if verbose:
            print(f"  Model saved to {checkpoint_dir / 'trained_model.pth'}")
    
    return {
        "history": history,
        "final_loss": final_dict,
        "training_time": total_time,
        "n_collocation": n_collocation,
        "n_parameters": count_parameters(model)
    }


def train_with_resampling(model: BlackScholesPINN, n_collocation: int = 5000,
                          n_ic: int = 500, n_bc: int = 200, total_epochs: int = 10000,
                          resample_interval: int = 2000, adam_lr: float = 1e-3,
                          sampling_method: str = "lhs", device: torch.device = None,
                          verbose: bool = True, seed: int = 42) -> dict:
    """
    Train with periodic resampling of collocation points.
    
    Resampling helps avoid overfitting to specific point locations
    and can improve generalization.
    
    Parameters:
        model: PINN model
        n_collocation, n_ic, n_bc: point counts
        total_epochs: total training epochs
        resample_interval: epochs between resampling
        adam_lr: learning rate
        sampling_method: how to sample points
        device: torch device
        verbose: print progress
        seed: random seed
    
    Returns:
        training history dict
    """
    if device is None:
        # M1/M2 Mac uses MPS, NVIDIA uses CUDA
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=adam_lr)
    
    S_range = (1e-6, model.S_max)
    t_range = (0, model.T)
    
    history = {"epoch": [], "loss_total": []}
    start_time = time.time()
    
    current_seed = seed
    
    for epoch in range(total_epochs):
        # resample periodically
        if epoch % resample_interval == 0:
            current_seed += 1
            S_pde, t_pde = generate_collocation_points(
                n_collocation, S_range, t_range, sampling_method, current_seed
            )
            S_pde, t_pde = S_pde.to(device), t_pde.to(device)
            
            bc_data = generate_boundary_points(
                n_ic, n_bc, S_range, t_range, model.K, current_seed
            )
            for key in bc_data:
                bc_data[key] = bc_data[key].to(device)
            
            if verbose and epoch > 0:
                print(f"  Resampled points at epoch {epoch}")
        
        optimizer.zero_grad()
        loss, loss_dict = model.compute_loss(
            S_pde, t_pde,
            bc_data["S_ic"], bc_data["V_ic"],
            bc_data["S_bc_lower"], bc_data["t_bc_lower"],
            bc_data["S_bc_upper"], bc_data["t_bc_upper"]
        )
        loss.backward()
        optimizer.step()
        
        if epoch % 500 == 0:
            history["epoch"].append(epoch)
            history["loss_total"].append(loss_dict["total"])
            
            if verbose:
                print(f"  Epoch {epoch:5d} | Loss: {loss_dict['total']:.2e}")
    
    return {"history": history, "training_time": time.time() - start_time}


if __name__ == "__main__":
    # quick test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = BlackScholesPINN(
        hidden_layers=4, neurons_per_layer=50,
        K=100, r=0.05, sigma=0.2, T=1.0, S_max=200
    )
    
    result = train_pinn(
        model,
        n_collocation=1000,
        adam_epochs=500,
        lbfgs_epochs=0,
        device=device,
        log_interval=100,
        verbose=True
    )
    
    print(f"\nFinal loss: {result['final_loss']}")
