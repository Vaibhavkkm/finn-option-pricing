"""
Black-Scholes FINN Package

Solves the Black-Scholes PDE using neural networks.
"""

from .analytical import black_scholes_call, black_scholes_put, greeks
from .finn import BlackScholesFINN
from .finite_difference import crank_nicolson_bs
from .training import train_finn
from .evaluation import compute_errors, convergence_rate
from .visualization import plot_option_surface, plot_error_heatmap

__version__ = "1.0.0"
__author__ = "Advanced Discretisation Methods Project"

__all__ = [
    "black_scholes_call",
    "black_scholes_put", 
    "greeks",
    "BlackScholesFINN",
    "crank_nicolson_bs",
    "train_finn",
    "compute_errors",
    "convergence_rate",
    "plot_option_surface",
    "plot_error_heatmap",
]

# Heston stochastic volatility
from .finn_heston import HestonFINN, generate_heston_collocation_points
from .heston_analytical import heston_call_price, heston_monte_carlo

#  architectures
from .finn_fourier import FourierFINN, FourierHestonFINN
from .deep_bsde import DeepBSDE
from .finn_high_dim import HighDimFINN, monte_carlo_basket

# Extreme high-dimensional
from .finn_extreme_high_dim import ExtremeHighDimFINN
