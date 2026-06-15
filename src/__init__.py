# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Black-Scholes FINN Package

Solves the Black-Scholes PDE using neural networks.
"""

from .analytical import black_scholes_call, black_scholes_put, greeks
from .evaluation import compute_errors, convergence_rate
from .finite_difference import crank_nicolson_bs
from .finn import BlackScholesFINN
from .training import train_finn
from .utils import count_parameters, get_device, set_seed
from .visualization import plot_error_heatmap, plot_option_surface

__version__ = "1.1.0"
__author__ = "Vaibhav Mangroliya"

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
    "get_device",
    "set_seed",
    "count_parameters",
]

# Heston stochastic volatility
# Advanced PINN training methods
from .adaptive import (
    HardConstraintBS,
    SelfAdaptiveWeights,
    causal_weights,
    residual_adaptive_refinement,
)
from .american import american_call_psor, american_put_psor, early_exercise_boundary
from .deep_bsde import DeepBSDE

# Extreme high-dimensional
from .finn_extreme_high_dim import ExtremeHighDimFINN

#  architectures
from .finn_fourier import FourierFINN, FourierHestonFINN
from .finn_heston import HestonFINN, generate_heston_collocation_points
from .finn_high_dim import HighDimFINN, monte_carlo_basket
from .fourier_pricing import carr_madan_bs_call, cos_bs_call, cos_heston_call
from .greeks_autodiff import BSPriceTorch, finn_greeks
from .heston_analytical import heston_call_price, heston_monte_carlo

# Advanced models: jumps, early exercise, transform methods, stochastic vol
from .jump_diffusion import MertonJumpFINN, merton_jump_call, merton_jump_put
from .local_volatility import build_bs_call_surface, dupire_local_vol
from .sabr import sabr_call_price, sabr_implied_vol
