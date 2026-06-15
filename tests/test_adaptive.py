"""
Tests for the adaptive FINN-training techniques in :mod:`src.adaptive`.

Each test pins a closed-form or structural property of the method rather than
merely asserting that it runs:

* the hard-constraint ansatz reproduces the call payoff at maturity to machine
  precision -- the entire point of an exact-constraint architecture;
* residual-adaptive refinement returns the requested number of points whose
  mean absolute residual beats a uniform sample of the same untrained network;
* gradient-norm balancing yields finite, strictly positive weights;
* causal weights stay in ``(0, 1]`` and never increase with time.

Everything runs on a tiny CPU network with fixed seeds so the file finishes in
well under a second.
"""

import numpy as np
import torch

from src.adaptive import (
    HardConstraintBS,
    SelfAdaptiveWeights,
    causal_weights,
    residual_adaptive_refinement,
)
from src.finn import BlackScholesFINN
from src.utils import set_seed

# Shared tiny-model configuration: 2 hidden layers, 16 neurons, seeded.
K, R, SIGMA, T, S_MAX = 100.0, 0.05, 0.2, 1.0, 200.0


def _tiny_model(seed: int = 0) -> BlackScholesFINN:
    return BlackScholesFINN(
        hidden_layers=2,
        neurons_per_layer=16,
        K=K,
        r=R,
        sigma=SIGMA,
        T=T,
        S_max=S_MAX,
        activation="tanh",
        seed=seed,
    )


def test_hard_constraint_exact_terminal_payoff():
    """V(S, T) must equal max(S - K, 0) to ~1e-5 for random S (the whole point)."""
    set_seed(0)
    model = HardConstraintBS(_tiny_model(seed=1))

    S = torch.rand(64, 1) * S_MAX  # random spots in [0, S_max]
    t = torch.full_like(S, T)      # exactly at maturity

    with torch.no_grad():
        V = model(S, t)

    payoff = torch.clamp(S - K, min=0.0)
    max_abs_err = (V - payoff).abs().max().item()
    assert max_abs_err < 1e-5, f"terminal payoff not exact: {max_abs_err:.2e}"

    # terminal_condition / distance helpers behave as advertised
    assert torch.allclose(model.terminal_condition(S), payoff)
    assert torch.allclose(model.distance(t), torch.zeros_like(t), atol=1e-7)


def test_hard_constraint_not_trivial_before_maturity():
    """Before maturity the network correction is active (D(t) > 0), so the
    surface is not just the payoff -- otherwise the ansatz would be useless."""
    set_seed(0)
    model = HardConstraintBS(_tiny_model(seed=2))

    S = torch.linspace(10.0, 190.0, 32).reshape(-1, 1)
    t = torch.full_like(S, 0.3)  # well before maturity
    with torch.no_grad():
        V = model(S, t)
    payoff = torch.clamp(S - K, min=0.0)
    assert (V - payoff).abs().max().item() > 1e-3


def test_rar_concentrates_on_high_residual_region():
    """RAR-selected points have larger mean |residual| than a uniform sample
    of the same untrained model (it finds the hard regions)."""
    set_seed(0)
    model = _tiny_model(seed=3)

    S_range, t_range = (0.0, S_MAX), (0.0, T)
    n_pool, n_keep = 4000, 200

    S_keep, t_keep = residual_adaptive_refinement(
        model, S_range, t_range, n_pool=n_pool, n_keep=n_keep, seed=7
    )
    assert S_keep.shape == (n_keep, 1)
    assert t_keep.shape == (n_keep, 1)

    mean_keep = model.pde_residual(S_keep, t_keep).detach().abs().mean().item()

    # Uniform reference sample of identical size, different seed.
    gen = torch.Generator().manual_seed(123)
    S_u = (torch.rand(n_keep, 1, generator=gen) * S_MAX).to(torch.float32)
    t_u = (torch.rand(n_keep, 1, generator=gen) * T).to(torch.float32)
    mean_uniform = model.pde_residual(S_u, t_u).detach().abs().mean().item()

    assert mean_keep > mean_uniform, (
        f"RAR did not concentrate: keep={mean_keep:.3e} uniform={mean_uniform:.3e}"
    )


def test_rar_keep_count_and_validation():
    """n_keep must be respected and over-requesting must raise."""
    model = _tiny_model(seed=4)
    S_keep, _ = residual_adaptive_refinement(model, (0.0, S_MAX), (0.0, T), 50, 10, seed=1)
    assert S_keep.shape[0] == 10
    try:
        residual_adaptive_refinement(model, (0.0, S_MAX), (0.0, T), 5, 10, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when n_keep > n_pool")


def test_self_adaptive_weights_finite_and_positive():
    """SelfAdaptiveWeights.update returns finite, positive weights for a
    3-term toy loss on a tiny net."""
    set_seed(0)
    model = _tiny_model(seed=5)

    S = torch.rand(16, 1) * S_MAX
    t = torch.rand(16, 1) * T

    # Three distinct, parameter-connected scalar losses.
    pde = (model.pde_residual(S, t) ** 2).mean()
    V = model(S, torch.full_like(S, T))
    ic = ((V - torch.clamp(S - K, min=0.0)) ** 2).mean()
    bc = (model(torch.zeros_like(S), t) ** 2).mean()

    saw = SelfAdaptiveWeights(alpha=0.9)
    weights = saw.update(model, {"pde": pde, "ic": ic, "bc": bc})

    assert set(weights) == {"pde", "ic", "bc"}
    for name, w in weights.items():
        assert np.isfinite(w), f"{name} weight not finite: {w}"
        assert w > 0.0, f"{name} weight not positive: {w}"

    # A second update keeps the EMA finite and positive.
    weights2 = saw.update(model, {"pde": pde, "ic": ic, "bc": bc})
    assert all(np.isfinite(w) and w > 0 for w in weights2.values())


def test_causal_weights_in_unit_interval_and_nonincreasing():
    """w_i in (0, 1], w_0 == 1, and weights are non-increasing in time order."""
    residuals = torch.tensor([0.5, 1.0, 0.2, 3.0, 0.1])
    w = causal_weights(residuals, eps=1.0)

    assert w.shape == residuals.shape
    assert torch.all(w > 0.0)
    assert torch.all(w <= 1.0 + 1e-7)
    assert abs(w[0].item() - 1.0) < 1e-7  # no prior residual at the first time

    diffs = w[1:] - w[:-1]
    assert torch.all(diffs <= 1e-7), "causal weights must be non-increasing"

    # Closed-form check against the definition w_i = exp(-eps * sum_{k<i} r_k).
    r = residuals.numpy()
    prior = np.cumsum(r) - r
    expected = np.exp(-1.0 * prior)
    assert np.allclose(w.numpy(), expected, atol=1e-6)


def test_causal_weights_validation():
    """Negative residuals and non-positive eps are rejected."""
    for bad in (torch.tensor([-1.0, 0.0]),):
        try:
            causal_weights(bad, eps=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for negative residuals")
    try:
        causal_weights(torch.tensor([1.0]), eps=0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-positive eps")
