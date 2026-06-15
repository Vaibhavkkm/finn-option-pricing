"""Tests for autodiff Greeks against the closed-form Black-Scholes engine.

The autodiff path in :mod:`src.greeks_autodiff` is exercised through the pure
``torch`` Black-Scholes surrogate so that no network has to be trained: the
surrogate prices the exact formula, and its autodiff Greeks must reproduce
:func:`src.analytical.greeks` (which uses time-to-maturity ``tau = T - t`` and
reports gamma per unit spot). These are the same invariants the trained FINN
Greeks are scored against, so they must be exactly right.
"""

import torch

from src.analytical import greeks as analytical_greeks
from src.greeks_autodiff import BSPriceTorch, finn_greeks
from src.utils import set_seed

# Canonical Black-Scholes reference parameters.
K, R, SIGMA, T = 100.0, 0.05, 0.20, 1.0


def _grid():
    """A small spread of (S, t) points: ITM/ATM/OTM at two calendar times."""
    S = torch.tensor([[70.0], [100.0], [130.0], [85.0], [115.0]], dtype=torch.float64)
    t = torch.tensor([[0.0], [0.0], [0.0], [0.25], [0.5]], dtype=torch.float64)
    return S, t


def test_surrogate_matches_analytical_price():
    # Sanity check: the torch surrogate reproduces the closed-form call price.
    from src.analytical import black_scholes_call

    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S, t = _grid()
    V = pricer(S, t).detach().numpy().ravel()
    tau = (T - t).numpy().ravel()
    ref = black_scholes_call(S.numpy().ravel(), K, tau, R, SIGMA)
    assert abs(V - ref).max() < 1e-9


def test_autodiff_delta_matches_analytical_call():
    set_seed(0)
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S, t = _grid()
    g = finn_greeks(pricer, S, t)

    tau = (T - t).numpy().ravel()
    ref = analytical_greeks(S.numpy().ravel(), K, tau, R, SIGMA, "call")
    ad_delta = g["delta"].numpy().ravel()
    assert abs(ad_delta - ref["delta"]).max() < 1e-3


def test_autodiff_gamma_matches_analytical_call():
    # Analytical gamma is per unit S; finn_greeks returns d2V/dS2 directly, so
    # the two are directly comparable.
    set_seed(0)
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S, t = _grid()
    g = finn_greeks(pricer, S, t)

    tau = (T - t).numpy().ravel()
    ref = analytical_greeks(S.numpy().ravel(), K, tau, R, SIGMA, "call")
    ad_gamma = g["gamma"].numpy().ravel()
    assert abs(ad_gamma - ref["gamma"]).max() < 1e-3


def test_autodiff_delta_matches_analytical_put():
    set_seed(0)
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="put")
    S, t = _grid()
    g = finn_greeks(pricer, S, t)

    tau = (T - t).numpy().ravel()
    ref = analytical_greeks(S.numpy().ravel(), K, tau, R, SIGMA, "put")
    assert abs(g["delta"].numpy().ravel() - ref["delta"]).max() < 1e-3


def test_call_delta_in_unit_interval():
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S = torch.linspace(20.0, 200.0, 25, dtype=torch.float64).reshape(-1, 1)
    t = torch.full_like(S, 0.3)
    delta = finn_greeks(pricer, S, t)["delta"]
    assert torch.all(delta >= -1e-9)
    assert torch.all(delta <= 1.0 + 1e-9)


def test_gamma_is_nonnegative():
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S = torch.linspace(20.0, 200.0, 25, dtype=torch.float64).reshape(-1, 1)
    t = torch.full_like(S, 0.3)
    gamma = finn_greeks(pricer, S, t)["gamma"]
    # Convexity of a vanilla option in spot: gamma >= 0 everywhere.
    assert torch.all(gamma >= -1e-9)


def test_call_theta_is_negative_calendar_time():
    # A long vanilla call loses value as calendar time advances: dV/dt < 0.
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T, option_type="call")
    S = torch.tensor([[90.0], [100.0], [110.0]], dtype=torch.float64)
    t = torch.full_like(S, 0.5)
    theta = finn_greeks(pricer, S, t)["theta"]
    assert torch.all(theta < 0.0)


def test_output_shapes_and_keys():
    pricer = BSPriceTorch(K=K, r=R, sigma=SIGMA, T=T)
    S, t = _grid()
    g = finn_greeks(pricer, S, t)
    assert set(g.keys()) == {"delta", "gamma", "theta"}
    for v in g.values():
        assert v.shape == (S.shape[0], 1)
        assert torch.isfinite(v).all()


def test_works_on_trained_finn_interface():
    # finn_greeks must accept any (S, t) -> V module, including the real FINN,
    # and return finite, correctly shaped Greeks straight out of init (untrained
    # is fine -- we only check the autodiff plumbing, not pricing accuracy).
    from src.finn import BlackScholesFINN

    model = BlackScholesFINN(hidden_layers=2, neurons_per_layer=16, K=K,
                             r=R, sigma=SIGMA, T=T, S_max=200.0, seed=0)
    S = torch.linspace(10.0, 190.0, 8, dtype=torch.float32).reshape(-1, 1)
    t = torch.full_like(S, 0.4)
    g = finn_greeks(model.forward, S, t)
    for key in ("delta", "gamma", "theta"):
        assert g[key].shape == (8, 1)
        assert torch.isfinite(g[key]).all()
