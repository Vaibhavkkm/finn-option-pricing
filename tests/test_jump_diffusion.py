"""
Tests for the Merton (1976) jump-diffusion module.

The closed-form series is validated against three exact references:

* the Black-Scholes limit ``lambda -> 0`` (the series must collapse to a single
  term equal to :func:`src.analytical.black_scholes_call`);
* put-call parity, which holds for any arbitrage-free model with the same
  forward;
* a model-internal monotonicity argument (adding jump risk raises the option
  premium for the chosen parameters).

The :class:`MertonJumpFINN` is checked structurally (an untrained network only
needs to produce a finite residual of the right shape). All tests run on CPU,
are seeded, and complete in well under a second.
"""

import numpy as np
import pytest
import torch

from src.analytical import black_scholes_call, black_scholes_put
from src.jump_diffusion import (
    MertonJumpFINN,
    merton_jump_call,
    merton_jump_put,
)
from src.utils import set_seed

# Shared market / contract parameters.
S0, K, T, R, SIGMA = 100.0, 100.0, 1.0, 0.05, 0.2
# Negative-skew jumps: down moves more likely than up (mu_j < 0).
LAM, MU_J, SIGMA_J = 0.75, -0.1, 0.15


def test_zero_intensity_reduces_to_black_scholes_call():
    """With lambda = 0 the series equals the Black-Scholes call to ~1e-6."""
    spots = np.array([60.0, 80.0, 100.0, 120.0, 160.0])
    for S in spots:
        bs = float(black_scholes_call(S, K, T, R, SIGMA))
        jump = merton_jump_call(S, K, T, R, SIGMA, lam=0.0, mu_j=MU_J, sigma_j=SIGMA_J)
        assert abs(jump - bs) < 1e-6


def test_zero_intensity_reduces_to_black_scholes_put():
    """The put series likewise collapses to Black-Scholes when lambda = 0."""
    spots = np.array([60.0, 80.0, 100.0, 120.0, 160.0])
    for S in spots:
        bs = float(black_scholes_put(S, K, T, R, SIGMA))
        jump = merton_jump_put(S, K, T, R, SIGMA, lam=0.0, mu_j=MU_J, sigma_j=SIGMA_J)
        assert abs(jump - bs) < 1e-6


def test_put_call_parity():
    """C - P = S - K e^{-rT} must hold for the jump model at every spot."""
    spots = np.array([70.0, 90.0, 100.0, 110.0, 130.0])
    for S in spots:
        c = merton_jump_call(S, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
        p = merton_jump_put(S, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
        forward = S - K * np.exp(-R * T)
        assert abs((c - p) - forward) < 1e-8


def test_jump_premium_is_positive():
    """
    Jump risk raises the option premium above Black-Scholes.

    Adding an independent compound-Poisson jump component leaves the diffusive
    variance untouched while injecting extra (and fat-tailed) terminal
    dispersion. Because the European payoff is convex in the underlying, this
    strictly increases value, so both the call and the put trade above their
    Black-Scholes counterparts for these parameters.
    """
    spots = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    for S in spots:
        c_bs = float(black_scholes_call(S, K, T, R, SIGMA))
        p_bs = float(black_scholes_put(S, K, T, R, SIGMA))
        c_j = merton_jump_call(S, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
        p_j = merton_jump_put(S, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
        assert c_j > c_bs
        assert p_j > p_bs


def test_series_matches_monte_carlo():
    """The analytic series agrees with a direct Monte Carlo simulation."""
    rng = np.random.default_rng(2024)
    n = 200_000
    k = np.exp(MU_J + 0.5 * SIGMA_J**2) - 1.0

    n_jumps = rng.poisson(LAM * T, n)
    diff = rng.standard_normal(n)
    jump_total = n_jumps * MU_J + np.sqrt(n_jumps) * SIGMA_J * rng.standard_normal(n)
    ST = S0 * np.exp(
        (R - 0.5 * SIGMA**2 - LAM * k) * T + SIGMA * np.sqrt(T) * diff + jump_total
    )
    payoff = np.maximum(ST - K, 0.0)
    mc_price = np.exp(-R * T) * payoff.mean()
    mc_se = np.exp(-R * T) * payoff.std() / np.sqrt(n)

    analytic = merton_jump_call(S0, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
    # Within a generous 4-sigma band of the Monte Carlo estimate.
    assert abs(analytic - mc_price) < 4.0 * mc_se + 1e-3


def test_array_input_matches_scalar():
    """Vectorized evaluation matches scalar calls element-wise."""
    spots = np.array([85.0, 100.0, 115.0])
    vec = merton_jump_call(spots, K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == spots.shape
    for i, S in enumerate(spots):
        scalar = merton_jump_call(float(S), K, T, R, SIGMA, LAM, MU_J, SIGMA_J)
        assert abs(vec[i] - scalar) < 1e-10


def test_finn_pde_residual_shape_and_finite():
    """MertonJumpFINN.pde_residual returns a finite (N, 1) tensor."""
    set_seed(0)
    model = MertonJumpFINN(
        hidden_layers=3, neurons_per_layer=32,
        K=K, r=R, sigma=SIGMA, T=T, S_max=200.0,
        lam=LAM, mu_j=MU_J, sigma_j=SIGMA_J, seed=0,
    )
    n = 16
    S = torch.linspace(10.0, 190.0, n).reshape(-1, 1)
    t = torch.linspace(0.0, T, n).reshape(-1, 1)

    residual = model.pde_residual(S, t)
    assert residual.shape == (n, 1)
    assert torch.isfinite(residual).all()


def test_finn_forward_shape():
    """The forward map returns one value per (S, t) input row."""
    set_seed(1)
    model = MertonJumpFINN(K=K, r=R, sigma=SIGMA, T=T, seed=1)
    S = torch.tensor([[100.0], [120.0], [140.0]])
    t = torch.tensor([[0.1], [0.5], [0.9]])
    V = model(S, t)
    assert V.shape == (3, 1)
    assert torch.isfinite(V).all()


def test_jump_expectation_recovers_constant():
    """
    For a value function identically equal to a constant, the jump
    expectation E[V(S e^J)] must return that same constant, which checks the
    Gauss-Hermite normalization (the weights integrate the Gaussian to one).
    """
    set_seed(2)
    model = MertonJumpFINN(K=K, r=R, sigma=SIGMA, T=T, seed=2)

    const = 3.14159
    S = torch.tensor([[100.0], [150.0]])
    t = torch.tensor([[0.4], [0.4]])

    # Patch the forward map to a constant function of its inputs.
    original_forward = model.forward
    model.forward = lambda s, tt: torch.full((s.shape[0], 1), const)
    try:
        expectation = model._jump_expectation(S, t)
    finally:
        model.forward = original_forward

    assert torch.allclose(expectation, torch.full((2, 1), const), atol=1e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
