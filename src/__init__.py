"""
Black-Scholes PINN Package

Solves the Black-Scholes PDE using neural networks.
"""

from .analytical import black_scholes_call, black_scholes_put, greeks
from .pinn import BlackScholesPINN
from .finite_difference import crank_nicolson_bs
from .training import train_pinn
from .evaluation import compute_errors, convergence_rate
from .visualization import plot_option_surface, plot_error_heatmap

__version__ = "1.0.0"
__author__ = "Advanced Discretisation Methods Project"

__all__ = [
    "black_scholes_call",
    "black_scholes_put", 
    "greeks",
    "BlackScholesPINN",
    "crank_nicolson_bs",
    "train_pinn",
    "compute_errors",
    "convergence_rate",
    "plot_option_surface",
    "plot_error_heatmap",
]
