# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026 Vaibhav Mangroliya and contributors.
# Part of FINN (https://github.com/Vaibhavkkm/finn-option-pricing); see LICENSE.

"""
Adaptive training techniques for Finance-Informed Neural Networks.

Vanilla FINNs minimise an unweighted sum of a PDE-residual loss and several
boundary/terminal-condition losses on uniformly sampled collocation points.
That recipe is fragile: the PDE and the data terms back-propagate gradients of
wildly different magnitudes, uniform sampling under-resolves the regions where
the residual is large (for a call this is the kink at the strike), and a
time-marched PDE can be "solved" backwards in time before its terminal data is
respected.  This module collects four well-established remedies, each tied to a
specific failure mode, so they can be dropped into the existing training loop.

Contents
--------
* :class:`SelfAdaptiveWeights` -- gradient-norm loss balancing.  The weight of
  each loss term is rescaled so that every term contributes a comparable
  back-propagated gradient magnitude to the shared trunk, with exponential
  smoothing for stability (Wang, Teng & Perdikaris 2021).
* :func:`residual_adaptive_refinement` -- residual-based adaptive refinement
  (RAR): draw a large candidate pool and keep the points with the largest PDE
  residual, concentrating collocation where the network is wrong (Lu, Meng,
  Mao & Karniadakis 2021).
* :func:`causal_weights` -- causal temporal weighting that prevents the network
  from minimising late-time residuals before early-time residuals are small
  (Wang, Sankaran & Perdikaris 2022).
* :class:`HardConstraintBS` -- an exact-constraint ansatz that makes the
  terminal payoff condition ``V(S, T) = payoff(S)`` hold identically, removing
  that term from the soft loss entirely (Lagaris, Likas & Fotiadis 1998;
  Lu, Pestourie, Yao, Wang, Verdugo & Johnson 2021).

References
----------
Wang, S., Teng, Y., & Perdikaris, P. (2021). "Understanding and Mitigating
    Gradient Pathologies in Physics-Informed Neural Networks." SIAM Journal on
    Scientific Computing, 43(5), A3055-A3081.
Lu, L., Meng, X., Mao, Z., & Karniadakis, G. E. (2021). "DeepXDE: A Deep
    Learning Library for Solving Differential Equations." SIAM Review, 63(1),
    208-228.
Wang, S., Sankaran, S., & Perdikaris, P. (2022). "Respecting Causality is All
    You Need for Training Physics-Informed Neural Networks." arXiv:2203.07404.
Lagaris, I. E., Likas, A., & Fotiadis, D. I. (1998). "Artificial Neural
    Networks for Solving Ordinary and Partial Differential Equations." IEEE
    Transactions on Neural Networks, 9(5), 987-1000.
Lu, L., Pestourie, R., Yao, W., Wang, Z., Verdugo, F., & Johnson, S. G. (2021).
    "Physics-Informed Neural Networks with Hard Constraints for Inverse
    Design." SIAM Journal on Scientific Computing, 43(6), B1105-B1132.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn


class SelfAdaptiveWeights:
    r"""Gradient-norm loss balancing for multi-term FINN objectives.

    The total objective is a weighted sum
    :math:`\mathcal{L} = \sum_k \lambda_k \mathcal{L}_k`.  When the terms have
    very different curvature -- e.g. a stiff PDE residual against a smooth
    terminal-data term -- the back-propagated gradient of one term dominates the
    shared trunk and the others are effectively ignored.

    Following Wang, Teng & Perdikaris (2021), this class rescales the weights so
    that every weighted term back-propagates a gradient of comparable norm.
    Writing :math:`g_k = \lVert \nabla_\theta \mathcal{L}_k \rVert` for the
    gradient norm of the *unweighted* term :math:`k`, the target weight that
    equalises the weighted gradient norms is

    .. math::
        \hat{\lambda}_k = \frac{\sum_j g_j}{g_k},

    and the stored weight is updated with an exponential moving average
    :math:`\lambda_k \leftarrow \alpha\,\lambda_k + (1-\alpha)\,\hat{\lambda}_k`
    for stability.  The reference term (largest gradient, smallest target
    weight) is thus pinned near unity while stiffer terms are up-weighted.

    Parameters
    ----------
    alpha : float, optional
        EMA decay in ``[0, 1)``.  ``alpha=0`` uses the instantaneous estimate;
        larger values smooth more.  Default ``0.9``.
    eps : float, optional
        Floor added to every gradient norm to avoid division by zero when a
        term is already perfectly satisfied.  Default ``1e-8``.

    Attributes
    ----------
    weights : dict[str, float] or None
        The current per-term weights, populated after the first
        :meth:`update`.

    Notes
    -----
    The update reads gradients via :func:`torch.autograd.grad` with
    ``retain_graph=True`` so the caller can still back-propagate the weighted
    total loss afterwards; it does not touch ``model.grad`` buffers.
    """

    def __init__(self, alpha: float = 0.9, eps: float = 1e-8) -> None:
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must lie in [0, 1)")
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.weights: Optional[Dict[str, float]] = None

    def _grad_norm(self, model: nn.Module, loss: torch.Tensor) -> float:
        """L2 norm of ``loss``'s gradient w.r.t. all trainable parameters."""
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
        sq = torch.zeros((), device=loss.device)
        for g in grads:
            if g is not None:
                sq = sq + g.pow(2).sum()
        return float(torch.sqrt(sq).item())

    def update(
        self, model: nn.Module, loss_terms: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        r"""Recompute and return the balanced loss weights.

        Parameters
        ----------
        model : torch.nn.Module
            The network whose parameters define the gradient norms.
        loss_terms : dict[str, torch.Tensor]
            Mapping from term name to a *scalar* loss tensor that is connected
            to ``model``'s parameters in the autograd graph.

        Returns
        -------
        dict[str, float]
            The updated, strictly positive weight for each term.  The mapping
            is also stored on :attr:`weights`.
        """
        if len(loss_terms) == 0:
            raise ValueError("loss_terms must contain at least one term")

        norms = {k: self._grad_norm(model, v) + self.eps for k, v in loss_terms.items()}
        total = sum(norms.values())

        # \hat{\lambda}_k = (sum_j g_j) / g_k  -- equalises weighted grad norms.
        targets = {k: total / g for k, g in norms.items()}

        if self.weights is None:
            self.weights = dict(targets)
        else:
            a = self.alpha
            self.weights = {
                k: a * self.weights.get(k, targets[k]) + (1.0 - a) * targets[k]
                for k in targets
            }
        return dict(self.weights)


def residual_adaptive_refinement(
    model: nn.Module,
    S_range: Tuple[float, float],
    t_range: Tuple[float, float],
    n_pool: int,
    n_keep: int,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Residual-based adaptive refinement (RAR) of collocation points.

    A large uniform candidate pool of :math:`n_{\text{pool}}` points is drawn
    over the :math:`(S, t)` domain, the absolute PDE residual
    :math:`|r(S, t)|` is evaluated for each, and the :math:`n_{\text{keep}}`
    points with the largest residual are returned.  Training on these points
    pours collocation density into the regions the network currently gets wrong
    -- for a vanilla call FINN, the gamma ridge near the strike and short
    maturities (Lu, Meng, Mao & Karniadakis 2021).

    Parameters
    ----------
    model : torch.nn.Module
        Object exposing ``pde_residual(S, t) -> Tensor`` of shape ``(N, 1)``,
        such as :class:`src.finn.BlackScholesFINN`.
    S_range : tuple[float, float]
        ``(S_min, S_max)`` sampling bounds for the stock price.
    t_range : tuple[float, float]
        ``(t_min, t_max)`` sampling bounds for time.
    n_pool : int
        Size of the candidate pool to score (``n_pool >= n_keep``).
    n_keep : int
        Number of high-residual points to return.
    seed : int, optional
        Seed for the candidate pool so the selection is reproducible.

    Returns
    -------
    S_keep, t_keep : torch.Tensor
        The selected points, each of shape ``(n_keep, 1)`` and dtype
        ``float32``, detached from any autograd graph.
    """
    if n_keep > n_pool:
        raise ValueError("n_keep must not exceed n_pool")
    if n_keep <= 0:
        raise ValueError("n_keep must be positive")

    gen = torch.Generator().manual_seed(int(seed))
    S = torch.rand(n_pool, 1, generator=gen) * (S_range[1] - S_range[0]) + S_range[0]
    t = torch.rand(n_pool, 1, generator=gen) * (t_range[1] - t_range[0]) + t_range[0]
    S = S.to(torch.float32)
    t = t.to(torch.float32)

    # pde_residual needs grad-enabled leaves; score outside the autograd tape.
    residual = model.pde_residual(S, t)
    score = residual.detach().abs().reshape(-1)

    # topk over |residual|; keep the hardest points.
    idx = torch.topk(score, k=n_keep, largest=True).indices
    return S.detach()[idx], t.detach()[idx]


def causal_weights(
    residuals_per_time: torch.Tensor, eps: float = 1.0
) -> torch.Tensor:
    r"""Causal temporal weights for time-ordered residual buckets.

    To respect causality, the residual at time :math:`t_i` should only be
    enforced once the residuals at all earlier times are already small.  Wang,
    Sankaran & Perdikaris (2022) implement this with the weight

    .. math::
        w_i = \exp\!\Big(-\epsilon \sum_{k<i} \mathcal{L}_r(t_k)\Big),

    a decreasing function of the *cumulative prior residual*.  The first bucket
    has no prior residual, so :math:`w_0 = 1`; weights then decay monotonically
    as the running residual sum grows, switching off late times until the
    front of small residuals advances.

    Parameters
    ----------
    residuals_per_time : torch.Tensor
        Non-negative, time-ordered per-bucket residuals (e.g. mean squared PDE
        residual within each time slice), shape ``(M,)`` with index ``0`` the
        earliest time.
    eps : float, optional
        Causality tolerance :math:`\epsilon > 0`.  Larger values make the
        causal switch sharper.  Default ``1.0``.

    Returns
    -------
    torch.Tensor
        Weights of shape ``(M,)`` lying in ``(0, 1]`` and non-increasing in
        time order.  Returned detached (the weights are treated as fixed
        coefficients during a backward pass, per the reference).
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    r = residuals_per_time.detach().reshape(-1).to(torch.float64)
    if torch.any(r < 0):
        raise ValueError("residuals_per_time must be non-negative")

    # Cumulative sum of strictly prior residuals: prior[i] = sum_{k<i} r[k].
    cumulative = torch.cumsum(r, dim=0)
    prior = cumulative - r  # exclude the current bucket -> w_0 = exp(0) = 1
    w = torch.exp(-eps * prior)
    return w.to(residuals_per_time.dtype)


class HardConstraintBS(nn.Module):
    r"""Exact terminal-condition ansatz wrapping a Black-Scholes FINN.

    Rather than penalising the terminal condition softly, this wrapper builds it
    into the architecture so that it is satisfied *identically* (Lagaris et al.
    1998; Lu et al. 2021).  The priced surface is written as

    .. math::
        V(S, t) = g(S) + D(t)\,K\,N(S, t),

    where :math:`g(S)` is the known terminal payoff, :math:`N` is the wrapped
    neural network, :math:`K` is the strike used as an output scale, and
    :math:`D(t) = (T - t)/T` is a *distance function* that vanishes at the
    terminal time :math:`t = T`.  Because :math:`D(T) = 0`,

    .. math::
        V(S, T) = g(S) = \max(S - K, 0)

    holds exactly for every :math:`S` regardless of the network weights, so the
    terminal-data loss term can be dropped and the FINN only has to satisfy the
    interior PDE and the spatial boundaries.

    Parameters
    ----------
    net : torch.nn.Module
        A :class:`src.finn.BlackScholesFINN`-like network with signature
        ``net(S, t) -> Tensor`` of shape ``(N, 1)`` and attributes ``K`` and
        ``T``.
    payoff : callable, optional
        Terminal payoff :math:`g(S)`.  Defaults to the European call payoff
        ``max(S - K, 0)`` using the network's strike ``net.K``.
    K : float, optional
        Strike used as the output scale and (with the default payoff) the
        moneyness reference.  Defaults to ``net.K``.
    T : float, optional
        Terminal time at which the constraint is enforced.  Defaults to
        ``net.T``.

    Notes
    -----
    The wrapper divides out the network's own ``K`` scaling so that
    :math:`N(S, t)` is :math:`O(1)`; the explicit ``K`` factor in the ansatz
    then restores a price-scale correction term.  This keeps the conditioning
    identical to the unwrapped model while guaranteeing the terminal payoff.
    """

    def __init__(
        self,
        net: nn.Module,
        payoff: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        K: Optional[float] = None,
        T: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.net = net
        self.K = float(K if K is not None else net.K)
        self.T = float(T if T is not None else net.T)
        if payoff is None:
            strike = self.K
            def payoff(S):
                return torch.clamp(S - strike, min=0.0)
        self.payoff = payoff

    def distance(self, t: torch.Tensor) -> torch.Tensor:
        r"""Distance function :math:`D(t) = (T - t)/T`, zero at ``t = T``."""
        return (self.T - t) / self.T

    def terminal_condition(self, S: torch.Tensor) -> torch.Tensor:
        """Return the enforced terminal payoff :math:`g(S) = V(S, T)`."""
        return self.payoff(S)

    def forward(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r"""Constrained price :math:`V(S, t) = g(S) + D(t)\,K\,N(S, t)`.

        Parameters
        ----------
        S, t : torch.Tensor
            Stock-price and time tensors of shape ``(N, 1)``.

        Returns
        -------
        torch.Tensor
            Option price of shape ``(N, 1)``.  At ``t = T`` this equals
            :func:`terminal_condition` exactly.
        """
        raw = self.net(S, t)
        # The wrapped net already multiplies its output by K (output scaling);
        # divide it back out so N(S, t) is an O(1) correction, then reintroduce
        # an explicit K so the ansatz term carries price units.
        n_scale = getattr(self.net, "K", None)
        if n_scale:
            raw = raw / n_scale
        return self.terminal_condition(S) + self.distance(t) * self.K * raw

    def pde_residual(self, S: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        r"""Black-Scholes PDE residual of the *constrained* surface.

        Uses the same sign convention as :class:`src.finn.BlackScholesFINN`,
        :math:`V_t + \tfrac12\sigma^2 S^2 V_{SS} + r S V_S - r V`, evaluated on
        the hard-constrained ansatz via automatic differentiation.

        Parameters
        ----------
        S, t : torch.Tensor
            Collocation tensors of shape ``(N, 1)``.

        Returns
        -------
        torch.Tensor
            Residual of shape ``(N, 1)``.
        """
        sigma = self.net.sigma
        r = self.net.r

        S = S.requires_grad_(True)
        t = t.requires_grad_(True)
        V = self.forward(S, t)

        V_S = torch.autograd.grad(
            V, S, grad_outputs=torch.ones_like(V), create_graph=True, retain_graph=True
        )[0]
        V_t = torch.autograd.grad(
            V, t, grad_outputs=torch.ones_like(V), create_graph=True, retain_graph=True
        )[0]
        V_SS = torch.autograd.grad(
            V_S, S, grad_outputs=torch.ones_like(V_S), create_graph=True, retain_graph=True
        )[0]

        return V_t + 0.5 * sigma**2 * S**2 * V_SS + r * S * V_S - r * V
