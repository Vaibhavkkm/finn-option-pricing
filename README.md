# FINN — Finance-Informed Neural Networks for Option Pricing

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/Vaibhavkkm/finn-option-pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/Vaibhavkkm/finn-option-pricing/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-100%2B-brightgreen.svg)](tests/)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://github.com/astral-sh/ruff)

A mesh-free deep-learning framework for solving Black-Scholes-type PDEs, with
applications to European **and American** options, stochastic volatility
(Heston), **jump diffusion (Merton PIDE)**, high-dimensional basket options,
inverse volatility calibration, and transform-based (**COS / Carr-Madan**) and
**SABR** benchmarks.

> **Open & contribution-first.** FINN is licensed under **AGPL-3.0**. You are
> encouraged to **fork it and contribute improvements back here** — please don't
> just clone it and present the work as your own. See
> [CONTRIBUTING.md](CONTRIBUTING.md).

## Overview

Traditional grid methods for option pricing (finite difference, finite elements)
suffer from the **curse of dimensionality**: memory and computation scale
exponentially with the number of underlying assets. A physics-informed neural
network embeds the governing PDE directly into the training loss and is solved by
automatic differentiation, achieving effectively **O(1) memory** regardless of
dimension.

The mathematics — derivations, models, and the numerical methods — is documented
in **[docs/THEORY.md](docs/THEORY.md)**.

**Illustrative results** (vs. analytical / Monte-Carlo / finite-difference
references; reproduced by the notebooks):

| Problem | Accuracy | Reference |
|---|---|---|
| 1D European | ~0.2% relative L2 | analytical Black-Scholes |
| 2D basket | ~0.1 MAE | Monte-Carlo |
| Inverse calibration | recovers σ within ~0.05% | known σ |
| Heston | ~0.08% | characteristic-function / COS |
| 5D basket | FD needs ~74.5 GB → FINN ~0.3 MB | memory scaling |
| 10D+ basket | FD infeasible → FINN runs | memory scaling |

## What's inside

**Core solvers & references**
- `analytical.py` — closed-form Black-Scholes prices and Greeks
- `finn.py` — 1D Black-Scholes FINN
- `finn_2d.py` — 2D correlated basket option
- `finn_high_dim.py`, `finn_extreme_high_dim.py` — N-dimensional baskets (5D–100D)
- `finite_difference.py` — Crank-Nicolson & explicit FD baselines
- `monte_carlo.py` — European/basket Monte-Carlo references
- `training.py`, `evaluation.py`, `visualization.py`, `utils.py`

**Stochastic volatility, jumps, smiles**
- `finn_heston.py`, `heston_analytical.py` — Heston model (PINN + semi-analytical)
- `jump_diffusion.py` — Merton jumps: closed-form series **and** a PIDE network
- `sabr.py` — SABR (Hagan implied-vol expansion + Black-76)
- `local_volatility.py` — Dupire local volatility from a call surface

**Methods & tooling**
- `fourier_pricing.py` — COS (Fang-Oosterlee) and Carr-Madan FFT pricers
- `american.py` — American options via Crank-Nicolson + Projected SOR (LCP)
- `deep_bsde.py` — Deep BSDE baseline (E, Han, Jentzen 2017)
- `greeks_autodiff.py` — Greeks of any FINN via automatic differentiation
- `adaptive.py` — self-adaptive loss weights, residual-adaptive refinement,
  causal training, and exact-constraint architectures
- `inverse_calibration.py`, `market_data.py` — implied-vol calibration utilities

## Installation

Requires **Python 3.10–3.12**.

```bash
git clone https://github.com/Vaibhavkkm/finn-option-pricing.git
cd finn-option-pricing

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Editable install (add the dev extras for tests/lint, notebooks for Jupyter)
pip install -e ".[dev,notebooks]"
```

GPU/accelerator selection is automatic (CUDA → Apple-Silicon MPS → CPU) via
`src.utils.get_device`.

## Quick start

```python
import torch
from src.finn import BlackScholesFINN
from src.training import train_finn
from src.utils import get_device, set_seed

set_seed(0)
model = BlackScholesFINN(K=100, r=0.05, sigma=0.2, T=1.0, S_max=200, seed=0)
train_finn(model, n_collocation=5000, adam_epochs=5000, device=get_device())

price = model(torch.tensor([[100.0]]), torch.tensor([[0.0]]))
print(f"Option price: {price.item():.4f}")
```

```python
# Closed-form references and advanced models
from src.analytical import black_scholes_call
from src.jump_diffusion import merton_jump_call
from src.american import american_put_psor
from src.fourier_pricing import cos_heston_call

black_scholes_call(100, 100, 1.0, 0.05, 0.2)                         # 10.4506
merton_jump_call(100, 100, 1.0, 0.05, 0.2, lam=0.5, mu_j=-0.1, sigma_j=0.15)
S, V0 = american_put_psor(300, 100, 1.0, 0.05, 0.2, n_S=300, n_t=200)
cos_heston_call(100, 100, 1.0, 0.05, 0.04, kappa=2, theta=0.04, sigma=0.3, rho=-0.7)
```

## Notebooks

Eleven numbered notebooks under `notebooks/` reproduce every experiment and
figure, in order (`01_analytical_solution` → `11_extreme_high_dimensional`). Run
`jupyter notebook` and execute them top to bottom.

## Testing

A deterministic, CPU-only test suite validates every module against closed-form
limits, finite-difference, and Monte-Carlo references.

```bash
make test           # full suite
make test-fast      # skip the slow training / large-simulation tests
make lint           # ruff
```

## Contributing

Contributions are very welcome — bug reports (especially numerical-correctness
issues), new models, tests, and documentation. The short version:

1. **Fork**, branch, and make focused changes.
2. Add or update **tests** that pin any numerical change to a reference.
3. Run `make all`, update `CHANGELOG.md`, and open a PR **against this repo**.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). All copies and derivatives must keep the
existing copyright/attribution under the AGPL.

## Citation

If you use FINN in your research, please cite it (see [CITATION.cff](CITATION.cff)):

```bibtex
@software{finn_option_pricing,
  title  = {FINN: Finance-Informed Neural Networks for Option Pricing},
  author = {Mangroliya, Vaibhav},
  year   = {2026},
  url    = {https://github.com/Vaibhavkkm/finn-option-pricing},
  note   = {Version 1.1.0}
}
```

## License

Distributed under the **GNU Affero General Public License v3.0 or later**. See
[LICENSE](LICENSE) and [NOTICE](NOTICE). In short: you may use, study, modify,
and share this software, but any distributed **or network-hosted** derivative
must remain open source under the AGPL and must preserve attribution to the
original author.

## Acknowledgments

Inspired by the physics-informed neural network framework of Raissi, Perdikaris &
Karniadakis (2019) and the broader scientific-machine-learning and quantitative-
finance literature cited in [docs/THEORY.md](docs/THEORY.md).
