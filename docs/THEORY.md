# FINN — Mathematical & Methodological Background

This document gives the theory behind the code: the pricing PDEs, the
physics-informed solution method, the advanced models, and the numerical
techniques used to make the networks train and to benchmark them. It is meant to
be self-contained for a reader with a graduate background in stochastic calculus
and scientific machine learning.

## Contents

1. [No-arbitrage pricing and the Black-Scholes PDE](#1-no-arbitrage-pricing-and-the-black-scholes-pde)
2. [Physics-informed neural networks for pricing PDEs](#2-physics-informed-neural-networks-for-pricing-pdes)
3. [Why mesh-free: the curse of dimensionality](#3-why-mesh-free-the-curse-of-dimensionality)
4. [Stochastic volatility: the Heston model](#4-stochastic-volatility-the-heston-model)
5. [Jumps: the Merton PIDE](#5-jumps-the-merton-pide)
6. [Early exercise: American options as an LCP](#6-early-exercise-american-options-as-an-lcp)
7. [SABR and local volatility](#7-sabr-and-local-volatility)
8. [Transform methods: COS and Carr-Madan](#8-transform-methods-cos-and-carr-madan)
9. [Training PINNs well: gradient pathologies, self-adaptivity, causality](#9-training-pinns-well)
10. [Validation philosophy](#10-validation-philosophy)
11. [References](#11-references)

---

## 1. No-arbitrage pricing and the Black-Scholes PDE

Under the risk-neutral measure $\mathbb{Q}$, a non-dividend stock follows the
geometric Brownian motion

$$ dS_t = r S_t\,dt + \sigma S_t\,dW_t. $$

By the Feynman-Kac theorem, the value $V(S,t)$ of a European claim with payoff
$g(S_T)$ equals $V(S,t)=e^{-r(T-t)}\,\mathbb{E}^{\mathbb{Q}}[g(S_T)\mid S_t=S]$
and solves the **Black-Scholes PDE**

$$ \frac{\partial V}{\partial t} + \tfrac12\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0, $$

on $(S,t)\in(0,\infty)\times[0,T)$, with terminal condition $V(S,T)=g(S)$ and,
for a call, boundary behaviour $V(0,t)=0$ and $V(S,t)\sim S-Ke^{-r(T-t)}$ as
$S\to\infty$. This repo uses the **calendar-time** convention: the payoff is
imposed at $t=T$ and time-to-maturity is $\tau=T-t$, which is why the PDE carries
$+\partial_t V$ (not $-\partial_\tau V$). The closed-form call/put and Greeks live
in `src/analytical.py`; the Crank-Nicolson reference solver is in
`src/finite_difference.py`.

## 2. Physics-informed neural networks for pricing PDEs

A FINN represents the price by a neural network $V_\theta(S,t)$ and learns
$\theta$ by minimising the **residual of the governing equation itself**, rather
than by regressing on labelled prices (Raissi, Perdikaris & Karniadakis, 2019).
Define the differential operator

$$ \mathcal{R}[V](S,t) = \partial_t V + \tfrac12\sigma^2 S^2 \partial_{SS} V + rS\,\partial_S V - rV. $$

All derivatives are obtained by **automatic differentiation** of the network
(exact, not finite differences), so $\mathcal{R}[V_\theta]$ is itself a
differentiable function of $\theta$. Training minimises a weighted composite loss

$$ \mathcal{L}(\theta) = \lambda_{\text{pde}}\,\big\| \mathcal{R}[V_\theta]\big\|^2_{\Omega} + \lambda_{\text{ic}}\,\big\| V_\theta(\cdot,T)-g\big\|^2_{\Gamma_T} + \lambda_{\text{bc}}\,\big\| V_\theta - V_{\text{bc}}\big\|^2_{\partial\Omega}, $$

where the norms are Monte-Carlo estimates over collocation points sampled in the
interior, at maturity, and on the boundary (`generate_collocation_points`,
`generate_boundary_points`). Optimisation is two-phase — Adam for global
exploration followed by L-BFGS for high-precision local refinement — which is
standard practice for PINNs and is implemented in `src/training.py`.

Three modelling choices matter in practice and are used throughout:

- **Input normalisation** $(S/S_{\max}, t/T)\in[0,1]^2$ to condition the network.
- **Output scaling** by the strike $K$ so the target magnitude is $O(1)$.
- **Sampling**: Latin-Hypercube and strike-clustered samplers concentrate points
  where the solution is least smooth (near the strike, where $\Gamma$ peaks).

## 3. Why mesh-free: the curse of dimensionality

For a basket on $d$ assets the pricing PDE becomes $d$-dimensional. A grid method
with $N$ nodes per axis stores $N^d$ values — **exponential** in $d$. At $N=100$:

| Dimension $d$ | Grid nodes $N^d$ | Memory (float64) |
| ------------- | ---------------- | ---------------- |
| 2             | $10^4$           | 80 KB            |
| 5             | $10^{10}$        | ~74.5 GB         |
| 10            | $10^{20}$        | ~7.3 EB (impossible) |

A FINN instead stores a fixed parameter vector $\theta$ whose size is independent
of $d$ (only the input layer grows by $d$), so memory is effectively $O(1)$. The
trade-off is that accuracy now depends on optimisation and sampling rather than
mesh resolution. `src/finn_high_dim.py` and `src/finn_extreme_high_dim.py`
implement the $N$-dimensional residual

$$ \partial_t V + \sum_i rS_i\partial_{S_i}V + \tfrac12\sum_{i,j}\rho_{ij}\sigma_i\sigma_j S_i S_j \partial_{S_iS_j}V - rV = 0, $$

computing each Hessian row once and slicing it (so the cost is $O(d)$ backward
passes per step, not $O(d^2)$).

## 4. Stochastic volatility: the Heston model

Heston (1993) lets variance $v_t$ follow a CIR process correlated with the stock:

$$ dS_t = rS_t\,dt + \sqrt{v_t}\,S_t\,dW_t^S, \qquad dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \qquad d\langle W^S,W^v\rangle_t=\rho\,dt. $$

The value $V(S,v,t)$ solves a 2-spatial-dimensional PDE,

$$ \partial_t V + \tfrac12 v S^2 \partial_{SS}V + \rho\xi v S\,\partial_{Sv}V + \tfrac12\xi^2 v\,\partial_{vv}V + rS\,\partial_S V + \kappa(\theta-v)\partial_v V - rV = 0, $$

solved by `HestonFINN` (`src/finn_heston.py`) and benchmarked against the
characteristic-function semi-analytical price (`src/heston_analytical.py`) and the
COS method (`src/fourier_pricing.py`). The CIR variance requires a $v=0$ boundary
(where it reduces to Black-Scholes drift) and a deep-ITM $S=S_{\max}$ boundary.

## 5. Jumps: the Merton PIDE

Merton (1976) adds a compound-Poisson jump component, $dS_t/S_{t^-} = (r-\lambda
k)dt + \sigma dW_t + (e^{J}-1)dN_t$ with $J\sim\mathcal N(\mu_J,\sigma_J^2)$,
$k=\mathbb E[e^J-1]$, intensity $\lambda$. The price solves a **partial
integro-differential equation (PIDE)**

$$ \partial_t V + \tfrac12\sigma^2 S^2\partial_{SS}V + (r-\lambda k)S\,\partial_S V - (r+\lambda)V + \lambda\,\mathbb E_J\!\big[V(Se^{J},t)\big]=0. $$

There is a closed form: a Poisson-weighted sum of Black-Scholes prices with
jump-adjusted drift and variance. Both the closed form (`merton_jump_call/put`)
and a PIDE-residual network (`MertonJumpFINN`, with the jump expectation
evaluated by Gauss-Hermite quadrature) are in `src/jump_diffusion.py`. As
$\lambda\to0$ the series collapses to the single Black-Scholes term — the test
suite checks exactly this limit.

## 6. Early exercise: American options as an LCP

An American option may be exercised at any time, so its value satisfies a
**free-boundary** problem equivalent to the linear complementarity problem

$$ \mathcal{R}[V]\le 0,\qquad V-g\ge 0,\qquad \mathcal{R}[V]\,(V-g)=0. $$

The PDE holds with equality in the continuation region while $V$ is pinned to the
payoff $g$ in the exercise region. `src/american.py` discretises with
Crank-Nicolson and solves the discrete LCP at each time step by **Projected
Successive Over-Relaxation** (Cryer, 1971): a Gauss-Seidel sweep with each node
projected back onto $V_j\ge g_j$. Validation uses two exact facts — a
non-dividend American call equals the European call (Merton, 1973), and the
American put dominates the European put with a non-negative early-exercise
premium.

## 7. SABR and local volatility

**SABR** (Hagan, Kumar, Lesniewski & Woodward, 2002) models the forward and its
volatility as $dF=\alpha F^\beta dW_1$, $d\alpha=\nu\alpha dW_2$,
$d\langle W_1,W_2\rangle=\rho dt$, and supplies an asymptotic expansion for the
Black implied volatility $\sigma_{\text{imp}}(K,F)$ used to quote smiles
(`src/sabr.py`). The ATM ($F\to K$) limit is handled by a dedicated branch to
avoid the removable singularity.

**Dupire** (1994) local volatility inverts a full call surface $C(K,T)$ into the
unique deterministic $\sigma_{\text{loc}}(K,T)$ consistent with it:

$$ \sigma_{\text{loc}}^2(K,T) = \frac{\partial_T C + rK\,\partial_K C}{\tfrac12 K^2\,\partial_{KK}C}. $$

`src/local_volatility.py` computes this by finite differences with guards against
the ill-conditioned wings, and round-trips a constant-vol surface back to a flat
local vol as a correctness check.

## 8. Transform methods: COS and Carr-Madan

When the characteristic function $\varphi(u)$ of $\log S_T$ is known (Black-Scholes,
Heston), Fourier methods price extremely fast and accurately:

- **COS** (Fang & Oosterlee, 2008) expands the (truncated) density in a cosine
  series and prices in $O(N)$ terms with spectral convergence.
- **Carr-Madan** (1999) writes the call price as the inverse Fourier transform of
  a damped, integrable function and evaluates it with the FFT.

These live in `src/fourier_pricing.py` and serve as high-accuracy benchmarks for
the neural solvers (COS-Heston cross-checks `heston_analytical`).

## 9. Training PINNs well

Naive PINNs can converge slowly or to the wrong balance between residual and
boundary terms. `src/adaptive.py` collects three remedies from the literature:

- **Gradient-pathology / self-adaptive weighting** (Wang, Teng & Perdikaris,
  2021): rescale the loss weights $\lambda$ so the back-propagated gradient
  magnitudes of the PDE, IC, and BC terms are balanced, preventing one term from
  dominating.
- **Residual-based adaptive refinement** (RAR; Lu, Meng, Mao & Karniadakis,
  2021): periodically add collocation points where $|\mathcal R[V_\theta]|$ is
  largest, focusing capacity on the hard regions.
- **Causal training** (Wang, Sankaran & Perdikaris, 2022): weight time slices so
  the network learns earlier times before later ones, respecting the temporal
  causality of the PDE.

A complementary idea is **hard constraints**: choose an ansatz that satisfies the
terminal/boundary conditions *exactly* by construction, e.g.

$$ V_\theta(S,t) = g(S) + \frac{T-t}{T}\,K\,N_\theta(S,t), $$

so the IC loss is identically zero. `HardConstraintBS` implements this; the tests
confirm $V_\theta(S,T)=g(S)$ to machine precision.

## 10. Validation philosophy

Every claim in this repository is checked against an independent reference, and
the test suite encodes those checks:

- **Analytical** closed forms (Black-Scholes, Merton series, COS) where they exist.
- **Semi-analytical** characteristic-function integration (Heston).
- **Monte-Carlo** with reported standard errors (basket, Heston, Merton).
- **Finite difference** (Crank-Nicolson, PSOR for the LCP).
- **Closed-form limits** ($\lambda\to0$ Merton $\to$ BS; no-dividend American call
  $\to$ European call; flat surface $\to$ flat Dupire vol; $\nu\to0$ SABR $\to$
  lognormal).

Tolerances are chosen tight enough to reject a wrong implementation. Slow checks
(network training, large simulations) are marked `slow` and excluded from the
default fast suite.

## 11. References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities.* JPE 81(3).
- Merton, R. C. (1973). *Theory of Rational Option Pricing.* Bell J. Econ. 4(1).
- Merton, R. C. (1976). *Option Pricing when Underlying Stock Returns are Discontinuous.* J. Fin. Econ. 3.
- Cryer, C. W. (1971). *The Solution of a Quadratic Programming Problem Using Systematic Overrelaxation.* SIAM J. Control 9(3).
- Dupire, B. (1994). *Pricing with a Smile.* Risk 7(1).
- Heston, S. (1993). *A Closed-Form Solution for Options with Stochastic Volatility.* Rev. Fin. Stud. 6(2).
- Carr, P. & Madan, D. (1999). *Option Valuation Using the Fast Fourier Transform.* J. Comp. Fin. 2(4).
- Hagan, P., Kumar, D., Lesniewski, A. & Woodward, D. (2002). *Managing Smile Risk.* Wilmott Magazine.
- Fang, F. & Oosterlee, C. W. (2008). *A Novel Pricing Method Based on Fourier-Cosine Series Expansions.* SIAM J. Sci. Comput. 31(2).
- E, W., Han, J. & Jentzen, A. (2017). *Deep Learning-Based Numerical Methods for High-Dimensional Parabolic PDEs and BSDEs.* Comm. Math. Stat. 5.
- Raissi, M., Perdikaris, P. & Karniadakis, G. (2019). *Physics-Informed Neural Networks.* J. Comp. Phys. 378.
- Tancik, M. et al. (2020). *Fourier Features Let Networks Learn High-Frequency Functions.* NeurIPS.
- Wang, S., Teng, Y. & Perdikaris, P. (2021). *Understanding and Mitigating Gradient Pathologies in PINNs.* SIAM J. Sci. Comput. 43(5).
- Lu, L., Meng, X., Mao, Z. & Karniadakis, G. (2021). *DeepXDE.* SIAM Review 63(1).
- Wang, S., Sankaran, S. & Perdikaris, P. (2022). *Respecting Causality for Training Physics-Informed Neural Networks.* CMAME 421.
