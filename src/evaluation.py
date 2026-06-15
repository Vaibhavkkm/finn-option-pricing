# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Evaluation Module

Error metrics, convergence analysis, and comparison utilities.
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


@dataclass
class ErrorMetrics:
    """Container for error metric values."""
    L2_error: float
    L2_relative: float
    Linf_error: float
    Linf_relative: float
    RMSE: float
    MAE: float


def compute_errors(V_pred: np.ndarray, V_true: np.ndarray, 
                   epsilon: float = 1e-10) -> ErrorMetrics:
    """
    Compute various error metrics between predicted and true solutions.
    
    Parameters:
        V_pred: predicted option prices
        V_true: true (analytical) option prices
        epsilon: small value to prevent division by zero
    
    Returns:
        ErrorMetrics dataclass with all metrics
    """
    V_pred = np.asarray(V_pred).flatten()
    V_true = np.asarray(V_true).flatten()
    
    abs_error = np.abs(V_pred - V_true)
    
    # L2 norm error
    L2_error = np.sqrt(np.mean(abs_error**2))
    L2_true = np.sqrt(np.mean(V_true**2))
    L2_relative = L2_error / (L2_true + epsilon)
    
    # max error
    Linf_error = np.max(abs_error)
    Linf_true = np.max(np.abs(V_true))
    Linf_relative = Linf_error / (Linf_true + epsilon)
    
    # other metrics
    RMSE = L2_error
    MAE = np.mean(abs_error)
    
    return ErrorMetrics(
        L2_error=L2_error,
        L2_relative=L2_relative,
        Linf_error=Linf_error,
        Linf_relative=Linf_relative,
        RMSE=RMSE,
        MAE=MAE
    )


def convergence_rate(h_values: np.ndarray, error_values: np.ndarray) -> Tuple[float, float]:
    """
    Compute convergence rate from log-log linear regression.
    
    For error ~ h^p, log(error) = p*log(h) + C
    So the slope gives convergence rate.
    
    Parameters:
        h_values: discretization parameter (e.g., 1/N_collocation)
        error_values: corresponding error values
    
    Returns:
        rate: convergence rate (slope in log-log space)
        intercept: y-intercept for plotting fit line
    """
    log_h = np.log(h_values)
    log_err = np.log(error_values)
    
    coeffs = np.polyfit(log_h, log_err, 1)
    rate = coeffs[0]
    intercept = coeffs[1]
    
    return rate, intercept


def evaluate_finn_on_grid(model, S_range: Tuple[float, float], t_range: Tuple[float, float],
                          n_S: int = 100, n_t: int = 100, 
                          device: torch.device = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate trained FINN on a regular grid.
    
    Parameters:
        model: trained FINN model
        S_range: (S_min, S_max) stock price range
        t_range: (t_min, t_max) time range
        n_S: number of stock price points
        n_t: number of time points
        device: torch device
    
    Returns:
        S_grid: 2D stock price array
        t_grid: 2D time array
        V_grid: 2D predicted option price array
    """
    if device is None:
        device = next(model.parameters()).device
    
    S = np.linspace(S_range[0], S_range[1], n_S)
    t = np.linspace(t_range[0], t_range[1], n_t)
    S_grid, t_grid = np.meshgrid(S, t, indexing='ij')
    
    # flatten for batch prediction
    S_flat = torch.tensor(S_grid.flatten(), dtype=torch.float32).reshape(-1, 1).to(device)
    t_flat = torch.tensor(t_grid.flatten(), dtype=torch.float32).reshape(-1, 1).to(device)
    
    model.eval()
    with torch.no_grad():
        V_flat = model(S_flat, t_flat)
    
    V_grid = V_flat.cpu().numpy().reshape(n_S, n_t)
    
    return S_grid, t_grid, V_grid


def compare_with_analytical(model, analytical_func, K: float, r: float, sigma: float, T: float,
                            S_range: Tuple[float, float] = (1, 200), n_S: int = 100, n_t: int = 100,
                            device: torch.device = None) -> Tuple[ErrorMetrics, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compare FINN predictions with analytical Black-Scholes solution.
    
    Parameters:
        model: trained FINN
        analytical_func: Black-Scholes analytical function
        K, r, sigma, T: BS parameters
        S_range: stock price range
        n_S, n_t: grid resolution
        device: torch device
    
    Returns:
        metrics: error metrics
        S_grid, t_grid: evaluation grid
        V_pinn: FINN predictions
        V_analytical: analytical solution
    """
    # FINN predictions
    S_grid, t_grid, V_pinn = evaluate_finn_on_grid(
        model, S_range, (0, T), n_S, n_t, device
    )
    
    # analytical solution
    T_to_maturity = T - t_grid
    V_analytical = analytical_func(S_grid, K, T_to_maturity, r, sigma)
    
    # compute errors (exclude boundary regions for fair comparison)
    mask = (S_grid > S_range[0] + 1) & (S_grid < S_range[1] - 1)
    mask &= (t_grid > 0.01) & (t_grid < T - 0.01)
    
    metrics = compute_errors(V_pinn[mask], V_analytical[mask])
    
    return metrics, S_grid, t_grid, V_pinn, V_analytical


def run_convergence_study_collocation(model_class, model_kwargs: dict, train_func, train_kwargs: dict,
                                       analytical_func, n_collocation_list: List[int],
                                       n_trials: int = 1, device: torch.device = None) -> dict:
    """
    Run convergence study varying collocation points.
    
    Parameters:
        model_class: FINN class
        model_kwargs: model constructor args
        train_func: training function
        train_kwargs: base training args
        analytical_func: analytical solution
        n_collocation_list: collocation counts to test
        n_trials: trials for averaging
        device: torch device
    
    Returns:
        dict with convergence study results
    """
    results = {
        "n_collocation": [],
        "L2_error": [],
        "L2_error_std": [],
        "Linf_error": [],
        "training_time": []
    }
    
    K = model_kwargs.get("K", 100)
    r = model_kwargs.get("r", 0.05)
    sigma = model_kwargs.get("sigma", 0.2)
    T = model_kwargs.get("T", 1.0)
    
    for n_col in n_collocation_list:
        trial_errors_L2 = []
        trial_errors_Linf = []
        trial_times = []
        
        for trial in range(n_trials):
            model = model_class(**model_kwargs)
            if device is not None:
                model = model.to(device)
            
            train_kwargs_copy = train_kwargs.copy()
            train_kwargs_copy["n_collocation"] = n_col
            train_kwargs_copy["seed"] = 42 + trial
            train_kwargs_copy["verbose"] = False
            
            train_result = train_func(model, device=device, **train_kwargs_copy)
            
            metrics, *_ = compare_with_analytical(
                model, analytical_func, K, r, sigma, T, device=device
            )
            
            trial_errors_L2.append(metrics.L2_relative)
            trial_errors_Linf.append(metrics.Linf_error)
            trial_times.append(train_result["training_time"])
        
        results["n_collocation"].append(n_col)
        results["L2_error"].append(np.mean(trial_errors_L2))
        results["L2_error_std"].append(np.std(trial_errors_L2))
        results["Linf_error"].append(np.mean(trial_errors_Linf))
        results["training_time"].append(np.mean(trial_times))
    
    # compute convergence rate
    h_values = 1.0 / np.array(results["n_collocation"])
    rate, _ = convergence_rate(h_values, np.array(results["L2_error"]))
    results["convergence_rate"] = rate
    
    return results


def run_convergence_study_architecture(model_class, base_model_kwargs: dict, train_func, train_kwargs: dict,
                                        analytical_func, hidden_layers_list: List[int],
                                        neurons_list: List[int], device: torch.device = None) -> dict:
    """
    Run convergence study varying network architecture.
    
    Parameters:
        model_class: FINN class
        base_model_kwargs: base model args
        train_func: training function
        train_kwargs: training args
        analytical_func: analytical solution
        hidden_layers_list: layer counts to test
        neurons_list: neuron counts to test
        device: torch device
    
    Returns:
        dict with architecture study results
    """
    results = {
        "hidden_layers": [],
        "neurons": [],
        "n_parameters": [],
        "L2_error": [],
        "training_time": []
    }
    
    K = base_model_kwargs.get("K", 100)
    r = base_model_kwargs.get("r", 0.05)
    sigma = base_model_kwargs.get("sigma", 0.2)
    T = base_model_kwargs.get("T", 1.0)
    
    for n_layers in hidden_layers_list:
        for n_neurons in neurons_list:
            model_kwargs = base_model_kwargs.copy()
            model_kwargs["hidden_layers"] = n_layers
            model_kwargs["neurons_per_layer"] = n_neurons
            
            model = model_class(**model_kwargs)
            if device is not None:
                model = model.to(device)
            
            n_params = sum(p.numel() for p in model.parameters())
            
            train_kwargs_copy = train_kwargs.copy()
            train_kwargs_copy["verbose"] = False
            train_result = train_func(model, device=device, **train_kwargs_copy)
            
            metrics, *_ = compare_with_analytical(
                model, analytical_func, K, r, sigma, T, device=device
            )
            
            results["hidden_layers"].append(n_layers)
            results["neurons"].append(n_neurons)
            results["n_parameters"].append(n_params)
            results["L2_error"].append(metrics.L2_relative)
            results["training_time"].append(train_result["training_time"])
    
    return results


def method_comparison(pinn_results: dict, fd_results: dict, analytical_func,
                      K: float, r: float, sigma: float, T: float,
                      S_test: np.ndarray, t_test: float = 0.0) -> dict:
    """
    Compare different solution methods.
    
    Parameters:
        pinn_results: dict with FINN model and predictions
        fd_results: dict with FD solution grid
        analytical_func: analytical BS function
        K, r, sigma, T: problem parameters
        S_test: stock prices for comparison
        t_test: time point for comparison
    
    Returns:
        comparison dict
    """
    T_remaining = T - t_test
    V_analytical = analytical_func(S_test, K, T_remaining, r, sigma)
    
    comparison = {
        "S_test": S_test,
        "V_analytical": V_analytical,
        "t_test": t_test
    }
    
    return comparison


if __name__ == "__main__":
    # test error metrics
    V_true = np.array([10.0, 15.0, 20.0, 25.0])
    V_pred = np.array([10.1, 14.8, 20.3, 24.9])
    
    metrics = compute_errors(V_pred, V_true)
    print("Error Metrics Test:")
    print(f"  L2 Error: {metrics.L2_error:.4f}")
    print(f"  L2 Relative: {metrics.L2_relative:.4f}")
    print(f"  Linf Error: {metrics.Linf_error:.4f}")
    print(f"  MAE: {metrics.MAE:.4f}")
    
    # test convergence rate
    h = np.array([0.1, 0.05, 0.025, 0.0125])
    err = 0.5 * h**2  # second-order convergence
    rate, _ = convergence_rate(h, err)
    print(f"\nConvergence rate (expected 2.0): {rate:.2f}")
