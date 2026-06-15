# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

_Nothing yet._

## [1.1.0]

This release hardens the existing solvers, makes every result reproducible, and
adds a suite of research-grade pricing methods. It also establishes the project
as a contribution-friendly public repository (license, governance, tests, CI).

### Added

- **`src/utils.py`** — shared `get_device()` and `set_seed()` (seeds Python,
  NumPy, and torch) plus `count_parameters()`, replacing logic that was
  copy-pasted across modules.
- **`src/jump_diffusion.py`** — Merton (1976) jump-diffusion: closed-form
  Poisson-weighted Black-Scholes series (`merton_jump_call`/`merton_jump_put`)
  and a `MertonJumpFINN` solving the Black-Scholes **PIDE** with the jump
  expectation evaluated by Gauss-Hermite quadrature.
- **`src/american.py`** — American options via the linear-complementarity
  formulation: Crank-Nicolson + Projected SOR (`american_put_psor`,
  `american_call_psor`, `early_exercise_boundary`).
- **`src/fourier_pricing.py`** — transform-based benchmark engines: the COS
  method (Fang & Oosterlee, 2008) for Black-Scholes and Heston, and the
  Carr-Madan (1999) FFT pricer.
- **`src/sabr.py`** — SABR model with the Hagan et al. (2002) implied-vol
  expansion and Black-76 pricing.
- **`src/local_volatility.py`** — Dupire (1994) local volatility from a call
  surface, with a round-trip validation helper.
- **`src/greeks_autodiff.py`** — Greeks of any FINN via automatic
  differentiation, validated against a closed-form torch Black-Scholes surrogate.
- **`src/adaptive.py`** — advanced PINN training: self-adaptive loss weighting
  (Wang et al., 2021), residual-based adaptive refinement (Lu et al., 2021),
  causal training weights (Wang et al., 2022), and an exact terminal-constraint
  architecture (`HardConstraintBS`).
- **`tests/`** — a deterministic, CPU-only `pytest` suite (100+ tests) validating
  every module against closed-form limits, finite-difference, and Monte-Carlo
  references. Slow/training tests are gated behind the `slow` marker.
- Packaging and tooling: `pyproject.toml` (PEP 621), `requirements-dev.txt`,
  `Makefile`, `.pre-commit-config.yaml`, GitHub Actions CI, and Dependabot.
- Community & governance: AGPL-3.0 `LICENSE`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CITATION.cff`, `AUTHORS.md`, `NOTICE`,
  issue/PR templates, and `docs/THEORY.md`.

### Fixed

- **`finn.py`** — the `strike_clustered` sampler hard-coded `K=100` and ignored
  the option's actual strike; it now takes a `K` argument (threaded through from
  `train_finn`). `BlackScholesFINN` accepts a `seed` so weight initialization is
  reproducible.
- **`finn_2d.py`** — the `S₁=0` / `S₂=0` boundary conditions were hard-coded to
  zero; a basket call there is a live 1D call on the surviving leg and is now
  priced exactly. The 2D collocation generator is now seedable (scipy QMC
  samplers do not consult NumPy's global RNG).
- **`finn_heston.py`** — added the missing deep-ITM (`S=S_max`) boundary, where
  a call is dominated by its linear asymptote.
- **`heston_analytical.py`** — the vectorized pricer now uses real broadcasting
  (raising on incompatible shapes instead of crashing); the Monte-Carlo
  simulator uses a local RNG and no longer mutates NumPy's global state.
- **`finn_high_dim.py`** — the Hessian row in the PDE residual was recomputed
  `O(n²)` times; it is now computed once per asset and sliced (`O(n)`), with
  identical values.
- **`finn_extreme_high_dim.py`** — added the previously-missing N-dimensional
  PDE residual (the class was a FINN in name only); fixed the ATM importance
  sampler (centered on `K/n`, deeply OTM → now centered on `K`); corrected the
  antithetic Monte-Carlo standard error (was understated by √2).
- **`finite_difference.py`** — the explicit scheme's default `n_t` violated its
  own von Neumann stability bound and diverged; it now auto-corrects with a
  warning.
- **`monte_carlo.py`** — `basket_option_mc_grid` silently priced a call
  regardless of `option_type`; it now honours the requested type.
- **`market_data.py`** — `implied_volatility_newton` returned a misleading number
  on failure; it now reports non-convergence with `nan` (and an optional flag).
- **`deep_bsde.py`** — training is now seeded (Brownian increments and weights
  were nondeterministic).
- **`inverse_calibration.py`** — the runnable demo crashed with a `TypeError`
  (passed a nonexistent `t_market`, omitted required `K_market`/`T_market`); the
  call and the module import are fixed.
- **`analytical.py`** — `_d1` clamps `S` away from zero, eliminating spurious
  `log(0)` warnings at the `S=0` boundary.

### Changed

- License changed from MIT to **AGPL-3.0-or-later** to require that
  modifications — including hosted/network use — remain open source with
  attribution preserved.
- `train_finn`, `train_finn_2d`, and `train_with_resampling` now use the shared
  `get_device()`/`set_seed()` helpers.

## [1.0.0]

### Added

- Initial FINN framework: 1D Black-Scholes FINN, 2D basket option, Heston
  stochastic volatility, Fourier-feature and high-dimensional architectures,
  Deep BSDE baseline, inverse volatility calibration.
- Analytical Black-Scholes pricing/Greeks, Crank-Nicolson finite-difference and
  Monte-Carlo references.
- 11 experiment notebooks and generated figures.

[Unreleased]: https://github.com/Vaibhavkkm/finn-option-pricing/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/Vaibhavkkm/finn-option-pricing/releases/tag/v1.1.0
[1.0.0]: https://github.com/Vaibhavkkm/finn-option-pricing/releases/tag/v1.0.0
