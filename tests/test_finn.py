"""Tests for the 1D Black-Scholes FINN model and collocation sampling."""

import numpy as np
import pytest
import torch

from src.finn import (
    BlackScholesFINN,
    count_parameters,
    generate_collocation_points,
)
from src.training import train_finn
from src.utils import get_device


def _xt(n=16):
    S = torch.linspace(1, 200, n).reshape(-1, 1)
    t = torch.full((n, 1), 0.5)
    return S, t


def test_forward_shape_and_finiteness():
    model = BlackScholesFINN(K=100, seed=0)
    S, t = _xt()
    V = model(S, t)
    assert V.shape == (16, 1)
    assert torch.isfinite(V).all()


def test_pde_residual_is_finite_and_differentiable():
    model = BlackScholesFINN(K=100, seed=0)
    S, t = _xt()
    res = model.pde_residual(S, t)
    assert res.shape == (16, 1)
    assert torch.isfinite(res).all()


def test_weight_init_is_seed_reproducible():
    a = BlackScholesFINN(K=100, seed=11)
    b = BlackScholesFINN(K=100, seed=11)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_strike_clustered_centers_on_actual_strike():
    # The sampler used to hard-code K=100; it must honour the requested strike.
    S, _ = generate_collocation_points(4000, (1, 400), (0, 1),
                                       method="strike_clustered", seed=3, K=250)
    # Clustered half is centered at 250, uniform half on (1,400) ~ mean 200.
    assert float(S.mean()) > 180.0


def test_collocation_methods_are_deterministic():
    for method in ("uniform", "lhs", "strike_clustered"):
        s1, t1 = generate_collocation_points(500, (1, 200), (0, 1), method, seed=5)
        s2, t2 = generate_collocation_points(500, (1, 200), (0, 1), method, seed=5)
        assert torch.equal(s1, s2) and torch.equal(t1, t2)


def test_count_parameters_positive():
    assert count_parameters(BlackScholesFINN()) > 0


@pytest.mark.slow
def test_short_training_reduces_loss():
    model = BlackScholesFINN(hidden_layers=3, neurons_per_layer=32, K=100, seed=0)
    result = train_finn(
        model, n_collocation=800, n_ic=200, n_bc=100,
        adam_epochs=400, lbfgs_epochs=0, device=get_device("cpu"),
        verbose=False, seed=0, log_interval=50,
    )
    losses = result["history"]["loss_total"]
    assert losses[-1] < losses[0]            # training actually descends
    assert np.isfinite(losses[-1])
