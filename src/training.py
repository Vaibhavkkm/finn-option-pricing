"""
FINN Training Module

Complete training pipeline with Adam + L-BFGS optimization,
learning rate scheduling, loss logging, and model checkpointing.
"""

import torch
import torch.optim as optim
import numpy as np
import time
from typing import Optional
from pathlib import Path

from .finn import (
    BlackScholesFINN, 
    generate_collocation_points, 
    generate_boundary_points,
    count_parameters
)


def train_finn(model: BlackScholesFINN, n_collocation: int = 5000, n_ic: int = 500,
               n_bc: int = 200, adam_epochs: int = 10000, lbfgs_epochs: int = 1000,
               adam_lr: float = 1e-3, lambda_pde: float = 1.0, lambda_ic: float = 10.0,
               lambda_bc: float = 1.0, sampling_method: str = "lhs",
               device: torch.device = None, verbose: bool = True,
               checkpoint_dir: Optional[Path] = None, log_interval: int = 500,
               seed: int = 42) -> dict:
    """
    Train the FINN with two-phase optimization.
    
    Phase 1: Adam optimizer for broad exploration (10k epochs)
    Phase 2: L-BFGS for fine-tuning (1k iterations)
    
    Parameters:
        model: FINN model instance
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


def train_with_resampling(model: BlackScholesFINN, n_collocation: int = 5000,
                          n_ic: int = 500, n_bc: int = 200, total_epochs: int = 10000,
                          resample_interval: int = 2000, adam_lr: float = 1e-3,
                          sampling_method: str = "lhs", device: torch.device = None,
                          verbose: bool = True, seed: int = 42) -> dict:
    """
    Train with periodic resampling of collocation points.
    
    Resampling helps avoid overfitting to specific point locations
    and can improve generalization.
    
    Parameters:
        model: FINN model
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


# ============================================================================
# 2D FINN Training for Basket Options
# ============================================================================

def train_finn_2d(
    model,  # BlackScholesFINN2D
    n_interior: int = 10000,
    n_terminal: int = 2000,
    n_boundary: int = 1000,
    adam_epochs: int = 15000,
    lbfgs_epochs: int = 500,
    adam_lr: float = 1e-3,
    lambda_pde: float = 1.0,
    lambda_ic: float = 10.0,
    lambda_bc: float = 1.0,
    sampling_method: str = "lhs",
    device: torch.device = None,
    verbose: bool = True,
    checkpoint_path: Optional[Path] = None,
    log_interval: int = 500,
    seed: int = 42
) -> dict:
    """
    Train 2D FINN for basket option pricing.
    
    Uses Adam + L-BFGS two-phase optimization with collocation on (S1, S2, t).
    
    Parameters:
        model: BlackScholesFINN2D instance
        n_interior: interior collocation points
        n_terminal: terminal condition points  
        n_boundary: boundary points (split among 4 boundaries)
        adam_epochs: Adam training epochs
        lbfgs_epochs: L-BFGS fine-tuning iterations
        adam_lr: Adam learning rate
        lambda_*: loss weights
        sampling_method: 'lhs' or 'uniform'
        device: torch device
        verbose: print progress
        checkpoint_path: where to save model
        log_interval: epochs between logging
        seed: random seed
    
    Returns:
        dict with training history and metrics
    """
    from .finn_2d import generate_collocation_points_2d, to_tensor
    
    if device is None:
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    
    model = model.to(device)
    
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Generate collocation points
    points = generate_collocation_points_2d(
        n_interior=n_interior,
        n_terminal=n_terminal,
        n_boundary=n_boundary,
        S1_max=model.S1_max,
        S2_max=model.S2_max,
        T=model.T,
        method=sampling_method
    )
    
    # Convert to tensors
    S1_int = to_tensor(points['interior'][0], device)
    S2_int = to_tensor(points['interior'][1], device)
    t_int = to_tensor(points['interior'][2], device)
    
    S1_term = to_tensor(points['terminal'][0], device)
    S2_term = to_tensor(points['terminal'][1], device)
    
    # Boundary tensors
    bc_s1_zero = {
        'S1': to_tensor(points['boundary_s1_zero'][0], device),
        'S2': to_tensor(points['boundary_s1_zero'][1], device),
        't': to_tensor(points['boundary_s1_zero'][2], device)
    }
    bc_s2_zero = {
        'S1': to_tensor(points['boundary_s2_zero'][0], device),
        'S2': to_tensor(points['boundary_s2_zero'][1], device),
        't': to_tensor(points['boundary_s2_zero'][2], device)
    }
    bc_s1_max = {
        'S1': to_tensor(points['boundary_s1_max'][0], device),
        'S2': to_tensor(points['boundary_s1_max'][1], device),
        't': to_tensor(points['boundary_s1_max'][2], device)
    }
    bc_s2_max = {
        'S1': to_tensor(points['boundary_s2_max'][0], device),
        'S2': to_tensor(points['boundary_s2_max'][1], device),
        't': to_tensor(points['boundary_s2_max'][2], device)
    }
    
    def compute_loss():
        """Compute total loss for 2D FINN."""
        # PDE residual loss
        residual = model.pde_residual(S1_int, S2_int, t_int)
        L_pde = torch.mean(residual**2)
        
        # Terminal condition (IC) loss
        t_T = torch.full_like(S1_term, model.T)
        V_pred_term = model(S1_term, S2_term, t_T)
        V_true_term = model.terminal_condition(S1_term, S2_term)
        L_ic = torch.mean((V_pred_term - V_true_term)**2)
        
        # Boundary condition losses
        L_bc_s1zero = model.boundary_loss(
            bc_s1_zero['S1'], bc_s1_zero['S2'], bc_s1_zero['t'], 's1_zero'
        )
        L_bc_s2zero = model.boundary_loss(
            bc_s2_zero['S1'], bc_s2_zero['S2'], bc_s2_zero['t'], 's2_zero'
        )
        L_bc_s1max = model.boundary_loss(
            bc_s1_max['S1'], bc_s1_max['S2'], bc_s1_max['t'], 's1_max'
        )
        L_bc_s2max = model.boundary_loss(
            bc_s2_max['S1'], bc_s2_max['S2'], bc_s2_max['t'], 's2_max'
        )
        L_bc = L_bc_s1zero + L_bc_s2zero + L_bc_s1max + L_bc_s2max
        
        # Total weighted loss
        loss = lambda_pde * L_pde + lambda_ic * L_ic + lambda_bc * L_bc
        
        return loss, {
            'total': loss.item(),
            'pde': L_pde.item(),
            'ic': L_ic.item(),
            'bc': L_bc.item()
        }
    
    # Training history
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
        print(f"  Interior points: {n_interior}")
        print(f"  Terminal points: {n_terminal}")
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = optim.Adam(model.parameters(), lr=adam_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2000, min_lr=1e-6
    )
    
    for epoch in range(adam_epochs):
        optimizer.zero_grad()
        loss, loss_dict = compute_loss()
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
            loss, loss_dict = compute_loss()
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
    
    total_time = time.time() - start_time
    
    # Final loss evaluation (need gradients for PDE residual)
    model.eval()
    _, final_loss_dict = compute_loss()
    model.train()
    
    if verbose:
        print(f"\nTraining complete!")
        print(f"  Final loss: {final_loss_dict['total']:.2e}")
        print(f"  Total time: {total_time:.1f}s")
    
    # Save checkpoint
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': model.state_dict(),
            'training_time': total_time,
            'final_loss': final_loss_dict,
            'n_interior': n_interior
        }, checkpoint_path)
        if verbose:
            print(f"  Model saved to {checkpoint_path}")
    
    return {
        "history": history,
        "final_loss": final_loss_dict,
        "training_time": total_time,
        "n_interior": n_interior,
        "n_parameters": sum(p.numel() for p in model.parameters())
    }


if __name__ == "__main__":
    # quick test
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = BlackScholesFINN(
        hidden_layers=4, neurons_per_layer=50,
        K=100, r=0.05, sigma=0.2, T=1.0, S_max=200
    )
    
    result = train_finn(
        model,
        n_collocation=1000,
        adam_epochs=500,
        lbfgs_epochs=0,
        device=device,
        log_interval=100,
        verbose=True
    )
    
    print(f"\nFinal loss: {result['final_loss']}")

