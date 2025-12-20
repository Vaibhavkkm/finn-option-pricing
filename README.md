# Black-Scholes PINN

Solving the Black-Scholes equation using Physics-Informed Neural Networks — a mesh-free approach to option pricing.

## What's This About?

This project explores whether neural networks can learn to price financial options by understanding the underlying physics (the Black-Scholes PDE) rather than just memorizing data.

The Black-Scholes equation describes how option prices evolve:

$$\frac{\partial V}{\partial t} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + rS\frac{\partial V}{\partial S} - rV = 0$$

Instead of solving this on a grid (like traditional methods), we train a neural network that satisfies this equation everywhere in the domain. Pretty neat, right?

## Getting Started

```bash
cd black_scholes_pinn

# Set up environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Project Structure

```
black_scholes_pinn/
├── src/                   # Core implementation
│   ├── analytical.py      # Black-Scholes formula
│   ├── pinn.py            # Neural network model
│   ├── finite_difference.py  # Crank-Nicolson solver
│   ├── training.py        # Training loop
│   ├── evaluation.py      # Error metrics
│   └── visualization.py   # Plotting
├── notebooks/             # Step-by-step demos
├── figures/               # Generated plots
└── results/               # Saved models & data
```

## Running the Notebooks

Here's what each notebook does and roughly how long it takes:

| Notebook | What it does | Runtime |
|----------|--------------|---------|
| `01_analytical_solution` | Validates Black-Scholes formula, plots option surfaces | ~10 sec |
| `02_pinn_training` | Trains the PINN from scratch | ~3-4 min |
| `03_convergence_analysis` | Tests different architectures & collocation points | ~15-20 min |
| `04_method_comparison` | Compares PINN vs Finite Difference vs Analytical | ~4-5 min |
| `05_results_visualization` | Generates all the pretty figures | ~1-2 min |

**Total time to run everything**: About 25-30 minutes.

> **Tip**: If you just want to see results quickly, run notebooks 1, 4, and 5. They use pre-trained models.

## Key Results

### How accurate is the PINN?

| Method | L2 Error | Time |
|--------|----------|------|
| Analytical (exact) | 0 | instant |
| Finite Difference (200×200) | 0.003% | 0.03s |
| PINN (5000 collocation pts) | 0.21% | ~3 min |

For simple 1D European options, finite differences win hands down. But PINNs get interesting when you move to exotic options, higher dimensions, or inverse problems where you're calibrating parameters from market data.

### Does more training data help?

| Collocation Points | Error | Training Time |
|-------------------|-------|---------------|
| 500 | 0.38% | ~25s |
| 1000 | 0.23% | ~55s |
| 2000 | 0.26% | ~65s |
| 5000 | 0.25% | ~100s |
| 10000 | 0.24% | ~150s |

After about 2000 points, you hit diminishing returns. The network architecture matters more at that point.

## Parameters Used

- Strike: K = 100
- Volatility: σ = 20%
- Risk-free rate: r = 5%
- Maturity: T = 1 year
- Stock range: S ∈ [0, 200]

## Requirements

- Python 3.10+
- PyTorch 2.0+
- NumPy, SciPy, Matplotlib, Seaborn
- Jupyter

## References

Built from scratch based on:

1. Raissi et al. (2019) - *Physics-informed neural networks* - the original PINN paper
2. Black & Scholes (1973) - *The Pricing of Options* - the classic
3. Crank & Nicolson (1947) - the finite difference scheme we compare against

---

*Developed for the Advanced Discretization Methods course.*
